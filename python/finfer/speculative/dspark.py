"""DSpark speculative runner helpers and decode-step acceptance logic."""

from __future__ import annotations

from dataclasses import dataclass
import bisect
import inspect
import json
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Callable, Sequence

import flashinfer
import torch

from finfer.kernels.adallm import (
    DSparkMappedRing,
    DSparkPersistentGraph,
    dspark_greedy_accept_truncate,
)
from finfer.models.dspark import logits_to_probs

if TYPE_CHECKING:
    from finfer.runtime.plan_ring import PlanView


_REJECT_RNG_SALT = 0x3C6EF372FE94F82B
_BONUS_RNG_SALT = 0x9E3779B97F4A7C15


@dataclass(frozen=True)
class SpsCostTable:
    """Calibrated steps-per-second curve indexed by verified batch token count."""

    sample_batch_tokens: tuple[int, ...]
    sample_steps_per_sec: tuple[float, ...]
    max_batch_tokens: int

    def __post_init__(self) -> None:
        tokens = tuple(int(x) for x in self.sample_batch_tokens)
        sps = tuple(float(y) for y in self.sample_steps_per_sec)
        if not tokens:
            raise ValueError("SpsCostTable requires at least one probe")
        if tokens != tuple(sorted(set(tokens))):
            raise ValueError(
                f"sample_batch_tokens must be strictly increasing, got {tokens}"
            )
        if len(tokens) != len(sps):
            raise ValueError(
                f"sample_batch_tokens length {len(tokens)} != sample_steps_per_sec {len(sps)}"
            )
        if any(y <= 0.0 for y in sps):
            raise ValueError("sample_steps_per_sec entries must be > 0")
        max_bt = int(self.max_batch_tokens)
        if max_bt < tokens[-1]:
            raise ValueError(
                f"max_batch_tokens {max_bt} < largest probe {tokens[-1]}"
            )
        object.__setattr__(self, "sample_batch_tokens", tokens)
        object.__setattr__(self, "sample_steps_per_sec", sps)
        object.__setattr__(self, "max_batch_tokens", max_bt)

    @property
    def is_flat(self) -> bool:
        return len(self.sample_batch_tokens) <= 1 or len(set(self.sample_steps_per_sec)) <= 1

    def lookup(self, batch_tokens: int) -> float:
        x = int(batch_tokens)
        xs = self.sample_batch_tokens
        ys = self.sample_steps_per_sec
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        hi = bisect.bisect_right(xs, x)
        lo = hi - 1
        frac = (x - xs[lo]) / (xs[hi] - xs[lo])
        return ys[lo] + frac * (ys[hi] - ys[lo])

    def to_json(self, path: str | Path | None = None) -> str:
        payload = json.dumps(
            {
                "sample_batch_tokens": list(self.sample_batch_tokens),
                "sample_steps_per_sec": list(self.sample_steps_per_sec),
                "max_batch_tokens": int(self.max_batch_tokens),
            },
            indent=2,
        )
        if path is not None:
            Path(path).write_text(payload + "\n", encoding="utf-8")
        return payload

    @classmethod
    def from_json(cls, source: str | Path) -> SpsCostTable:
        path = Path(source)
        text = path.read_text(encoding="utf-8") if path.is_file() else str(source)
        raw = json.loads(text)
        return cls(
            sample_batch_tokens=tuple(int(x) for x in raw["sample_batch_tokens"]),
            sample_steps_per_sec=tuple(float(y) for y in raw["sample_steps_per_sec"]),
            max_batch_tokens=int(raw["max_batch_tokens"]),
        )


class DSparkBudgetPlanner:
    """CPU batch budget planner from per-request historical confidence."""

    def __init__(
        self,
        *,
        gamma: int,
        width: int | None = None,
        cost_table: Sequence[float] | None = None,
        default_verify_len: int | None = None,
        sps_table: SpsCostTable | None = None,
        tiers: Sequence[int] | None = None,
        survival_eps: float = 1e-6,
    ) -> None:
        gamma = int(gamma)
        if gamma < 1:
            raise ValueError(f"gamma must be >= 1, got {gamma}")
        if width is None:
            width = gamma + 1
        width = int(width)
        if width != gamma + 1:
            raise ValueError(
                f"width must equal gamma+1 ({gamma + 1}), got {width}"
            )
        if cost_table is not None:
            cost_table = tuple(float(c) for c in cost_table)
            if len(cost_table) != gamma:
                raise ValueError(
                    f"cost_table length {len(cost_table)} != gamma {gamma}"
                )
        if default_verify_len is not None:
            default_verify_len = int(default_verify_len)
            if not 1 <= default_verify_len <= width:
                raise ValueError(
                    f"default_verify_len {default_verify_len} out of range 1..{width}"
                )
        self.gamma = gamma
        self.width = width
        self.cost_table = cost_table
        self.default_verify_len = default_verify_len
        self.sps_table = sps_table
        self.tiers = tuple(sorted({int(t) for t in tiers if int(t) >= 1})) if tiers is not None else None
        self.survival_eps = float(survival_eps)

    @property
    def _flat(self) -> bool:
        if self.sps_table is not None:
            return self.sps_table.is_flat
        table = self.cost_table
        return table is None or all(c == table[0] for c in table)

    def plan_batch_budget(
        self, histories: Sequence[Sequence[float] | None]
    ) -> int:
        batch = len(histories)
        if batch == 0:
            return 0
        if self._flat:
            return batch * self.width
        low = max(1, batch)
        high = batch * self.width
        if self.sps_table is not None:
            survivals: list[float] = []
            for history in histories:
                if history is None:
                    survivals.extend([1.0] * self.gamma)
                    continue
                if len(history) != self.gamma:
                    raise ValueError(
                        f"history length {len(history)} != gamma {self.gamma}"
                    )
                s = 1.0
                for p in history:
                    s *= max(0.0, min(1.0, float(p)))
                    if s >= self.survival_eps:
                        survivals.append(s)
            survivals.sort(reverse=True)
            best_k = 0
            best_theta = float(batch) * self.sps_table.lookup(batch)
            acc = float(batch)
            for k, s in enumerate(survivals, start=1):
                acc += s
                theta = acc * self.sps_table.lookup(batch + k)
                if theta > best_theta:
                    best_theta = theta
                    best_k = k
            budget = max(low, min(high, batch + best_k))
            if self.tiers:
                for t in self.tiers:
                    if low <= t <= high and t >= budget:
                        return t
                return high
            return budget
        table = self.cost_table
        assert table is not None
        total = 0
        for history in histories:
            if history is None:
                total += (
                    self.default_verify_len
                    if self.default_verify_len is not None
                    else self.width
                )
                continue
            if len(history) != self.gamma:
                raise ValueError(
                    f"history length {len(history)} != gamma {self.gamma}"
                )
            prefix = 0
            for i in range(self.gamma):
                if float(history[i]) > table[i]:
                    prefix += 1
                else:
                    break
            total += 1 + min(prefix, self.gamma)
        return max(low, min(high, total))


def allocate_verify_lens(
    confidence: torch.Tensor,
    total_budget: int,
    *,
    width: int | None = None,
) -> torch.Tensor:
    """Allocates per-request verify_len greedily from confidence on device."""
    if confidence.ndim != 2:
        raise ValueError(
            f"confidence must be 2D [bs, gamma], got {tuple(confidence.shape)}"
        )
    batch = int(confidence.shape[0])
    gamma = int(confidence.shape[1])
    if gamma < 1:
        raise ValueError(f"confidence requires gamma >= 1, got {gamma}")
    if width is None:
        width = gamma + 1
    width = int(width)
    if width != gamma + 1:
        raise ValueError(
            f"width must equal gamma+1 ({gamma + 1}), got {width}"
        )
    if batch == 0:
        return torch.zeros(0, dtype=torch.int32, device=confidence.device)
    budget = int(total_budget)
    budget = min(max(budget, batch), batch * width)
    remaining = budget - batch
    if remaining == 0 or budget == batch * width:
        return torch.full((batch,), budget // batch, dtype=torch.int32, device=confidence.device)
    # Position j can only be accepted if the whole prefix through j survives.
    # Stable ordering also makes tied prefixes prefer earlier requests and positions.
    survival = confidence.float().clamp(0, 1).cumprod(dim=1)
    order = survival.flatten().argsort(descending=True, stable=True)[:remaining]
    owners = order // gamma
    lens = torch.ones(batch, dtype=torch.int32, device=confidence.device)
    return lens.scatter_add_(0, owners, torch.ones_like(owners, dtype=torch.int32))


def verify_logit_margins(logits: torch.Tensor) -> torch.Tensor:
    """Returns per-row top-1 minus top-2 logit margins (float32) on device."""
    if logits.ndim != 2:
        raise ValueError(
            f"logits must be 2D [rows, vocab], got {tuple(logits.shape)}"
        )
    rows = int(logits.shape[0])
    if rows == 0:
        return torch.zeros(0, dtype=torch.float32, device=logits.device)
    if int(logits.shape[1]) < 2:
        return torch.zeros(rows, dtype=torch.float32, device=logits.device)
    top2 = torch.topk(logits, k=2, dim=-1).values
    # Margin telemetry explains rare argmax flips from verify-row-dependent
    # Q-block quantization without adding a host sync to the launch path.
    return top2[:, 0].float() - top2[:, 1].float()


@dataclass
class TokenBlock:
    tokens: list[int]
    stop: bool


@dataclass
class DeviceStepHandle:
    """Handle to one asynchronously launched device decode step."""

    step_id: int
    req_slots: list[int]
    req_gens: list[int]
    req_ids: list[int]
    buf_idx: int
    tokens: torch.Tensor
    counts: torch.Tensor
    confidence: torch.Tensor | None = None
    verify_lens: torch.Tensor | None = None
    verify_rows: int | None = None
    margins: torch.Tensor | None = None
    aux_hidden: torch.Tensor | None = None
    qo_indptr: torch.Tensor | None = None

    @property
    def num_requests(self) -> int:
        return int(self.tokens.shape[0])


@dataclass
class DSparkDeviceState:
    """Per-slot device state and double-buffered decode outputs for overlap."""

    context_len: torch.Tensor
    anchor: torch.Tensor
    out_tokens: tuple[torch.Tensor, torch.Tensor]
    out_counts: tuple[torch.Tensor, torch.Tensor]
    out_confidence: tuple[torch.Tensor, torch.Tensor]
    out_verify_lens: tuple[torch.Tensor, torch.Tensor]
    out_margins: tuple[torch.Tensor, torch.Tensor]
    req_slots_buf: torch.Tensor
    tmp_seq: torch.Tensor
    tmp_tokens: torch.Tensor
    max_committed_len: torch.Tensor
    ignore_eos: torch.Tensor
    stopped: torch.Tensor
    effective_counts: torch.Tensor
    temperatures: torch.Tensor
    top_ks: torch.Tensor
    top_ps: torch.Tensor
    seeds: torch.Tensor


def _cpu_int_list(values: Any) -> list[int]:
    if values is None:
        return []
    if isinstance(values, torch.Tensor):
        return [int(v) for v in values.reshape(-1)]
    return [int(v) for v in values]


def _truncate_emitted(
    emitted: list[int],
    remaining: int,
    eos_token_ids: frozenset[int],
    ignore_eos: bool,
) -> TokenBlock:
    stop = False
    if len(emitted) > remaining:
        emitted = emitted[:remaining]
        stop = True
    if not ignore_eos:
        for j, tok in enumerate(emitted):
            if tok in eos_token_ids:
                emitted = emitted[: j + 1]
                stop = True
                break
    return TokenBlock(tokens=emitted, stop=stop)


def greedy_accept(
    draft_tokens: torch.Tensor, target_logits: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns consecutive matching draft prefix counts and per-row bonus tokens."""
    if draft_tokens.ndim != 2:
        raise ValueError(
            f"draft_tokens must be 2D [bs, gamma], got {tuple(draft_tokens.shape)}"
        )
    if target_logits.ndim != 3:
        raise ValueError(
            f"target_logits must be 3D [bs, gamma+1, vocab], got {tuple(target_logits.shape)}"
        )
    bs, gamma = draft_tokens.shape
    if target_logits.shape[0] != bs or target_logits.shape[1] != gamma + 1:
        raise ValueError(
            "target_logits shape must be [bs, gamma+1, vocab], got "
            f"{tuple(target_logits.shape)} for bs={bs}, gamma={gamma}"
        )

    device = target_logits.device
    draft = draft_tokens.to(device=device, dtype=torch.long)
    target_argmax = target_logits.argmax(dim=-1)
    if gamma == 0:
        accepted = torch.zeros(bs, dtype=torch.long, device=device)
        bonus = target_argmax[:, 0]
        return accepted, bonus

    matches = (draft == target_argmax[:, :gamma]).to(torch.long)
    accepted = matches.cumprod(dim=1).sum(dim=1)
    bonus = target_argmax[torch.arange(bs, device=device), accepted]
    return accepted, bonus


def greedy_accept_tokens_gpu(
    draft_tokens: torch.Tensor, target_logits: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed-shape greedy verification returning padded token rows and counts."""
    if draft_tokens.ndim != 2:
        raise ValueError(
            f"draft_tokens must be 2D [bs, gamma], got {tuple(draft_tokens.shape)}"
        )
    if target_logits.ndim != 3:
        raise ValueError(
            f"target_logits must be 3D [bs, gamma+1, vocab], got {tuple(target_logits.shape)}"
        )
    bs = int(draft_tokens.shape[0])
    gamma = int(draft_tokens.shape[1])
    if int(target_logits.shape[0]) != bs or int(target_logits.shape[1]) != gamma + 1:
        raise ValueError(
            "target_logits shape must be [bs, gamma+1, vocab], got "
            f"{tuple(target_logits.shape)} for bs={bs}, gamma={gamma}"
        )
    device = target_logits.device
    draft = draft_tokens.to(device=device, dtype=torch.long)
    target_argmax = target_logits.argmax(dim=-1)
    if gamma == 0:
        accepted = torch.zeros(bs, dtype=torch.long, device=device)
    else:
        matches = (draft == target_argmax[:, :gamma]).to(torch.long)
        accepted = matches.cumprod(dim=1).sum(dim=1)
    counts = (accepted + 1).to(torch.int32)
    bonus = target_argmax[torch.arange(bs, device=device), accepted]
    width = gamma + 1
    tokens = torch.zeros((bs, width), dtype=torch.long, device=device)
    if gamma > 0:
        cols = torch.arange(gamma, device=device)
        draft_mask = cols[None, :] < accepted[:, None]
        tokens[:, :gamma] = torch.where(
            draft_mask, draft, torch.zeros_like(draft)
        )
    tokens.scatter_(1, accepted[:, None], bonus[:, None])
    return tokens, counts


def greedy_accept_tokens_capped_gpu(
    draft_tokens: torch.Tensor,
    target_logits: torch.Tensor,
    verify_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed-shape greedy verification over full verify rows with per-request length cap."""
    if draft_tokens.ndim != 2:
        raise ValueError(
            f"draft_tokens must be 2D [bs, gamma], got {tuple(draft_tokens.shape)}"
        )
    if target_logits.ndim != 3:
        raise ValueError(
            f"target_logits must be 3D [bs, width, vocab], got {tuple(target_logits.shape)}"
        )
    bs = int(draft_tokens.shape[0])
    gamma = int(draft_tokens.shape[1])
    width = gamma + 1
    if int(target_logits.shape[0]) != bs or int(target_logits.shape[1]) != width:
        raise ValueError(
            f"target_logits shape must be [{bs}, {width}, vocab], got "
            f"{tuple(target_logits.shape)}"
        )
    if verify_lens.ndim != 1 or int(verify_lens.shape[0]) != bs:
        raise ValueError(
            f"verify_lens must have shape [{bs}], got {tuple(verify_lens.shape)}"
        )
    device = target_logits.device
    draft = draft_tokens.to(device=device, dtype=torch.long)
    vl = verify_lens.to(device=device, dtype=torch.long)
    target_argmax = target_logits.argmax(dim=-1)
    if gamma == 0:
        accepted = torch.zeros(bs, dtype=torch.long, device=device)
    else:
        limit = (vl - 1).clamp(min=0, max=gamma)
        cols = torch.arange(gamma, device=device)
        matches = (
            (draft == target_argmax[:, :gamma])
            & (cols[None, :] < limit[:, None])
        ).to(torch.long)
        accepted = matches.cumprod(dim=1).sum(dim=1)
    counts = (accepted + 1).to(torch.int32)
    bonus = target_argmax.gather(1, accepted[:, None]).squeeze(1)
    tokens = torch.zeros((bs, width), dtype=torch.long, device=device)
    if gamma > 0:
        cols = torch.arange(gamma, device=device)
        draft_mask = cols[None, :] < accepted[:, None]
        tokens[:, :gamma] = torch.where(
            draft_mask, draft, torch.zeros_like(draft)
        )
    tokens.scatter_(1, accepted[:, None], bonus[:, None])
    return tokens, counts


def greedy_accept_tokens_packed_gpu(
    draft_tokens: torch.Tensor,
    target_logits_packed: torch.Tensor,
    qo_indptr: torch.Tensor,
    verify_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed-shape greedy verification over compact packed verify rows."""
    if draft_tokens.ndim != 2:
        raise ValueError(
            f"draft_tokens must be 2D [bs, gamma], got {tuple(draft_tokens.shape)}"
        )
    if target_logits_packed.ndim != 2:
        raise ValueError(
            f"target_logits_packed must be 2D [total_rows, vocab], got "
            f"{tuple(target_logits_packed.shape)}"
        )
    if qo_indptr.ndim != 1:
        raise ValueError(
            f"qo_indptr must be 1D [bs+1], got {tuple(qo_indptr.shape)}"
        )
    bs = int(draft_tokens.shape[0])
    gamma = int(draft_tokens.shape[1])
    width = gamma + 1
    if int(qo_indptr.shape[0]) != bs + 1:
        raise ValueError(
            f"qo_indptr length must be {bs + 1}, got {int(qo_indptr.shape[0])}"
        )
    if verify_lens.ndim != 1 or int(verify_lens.shape[0]) != bs:
        raise ValueError(
            f"verify_lens must have shape [{bs}], got {tuple(verify_lens.shape)}"
        )
    total_rows = int(target_logits_packed.shape[0])
    if bs > 0 and total_rows < 1:
        raise ValueError("target_logits_packed must have at least one row")
    device = target_logits_packed.device
    draft = draft_tokens.to(device=device, dtype=torch.long)
    vl = verify_lens.to(device=device, dtype=torch.long)
    qo = qo_indptr.to(device=device, dtype=torch.long)
    target_argmax = target_logits_packed.argmax(dim=-1)
    if gamma == 0:
        accepted = torch.zeros(bs, dtype=torch.long, device=device)
    else:
        limit = (vl - 1).clamp(min=0, max=gamma)
        cols = torch.arange(gamma, device=device)
        valid = cols[None, :] < limit[:, None]
        raw_idx = qo[:bs, None] + cols[None, :]
        safe_idx = torch.where(valid, raw_idx, torch.zeros_like(raw_idx))
        argmax_rows = target_argmax.index_select(
            0, safe_idx.reshape(-1)
        ).view(bs, gamma)
        matches = ((draft == argmax_rows) & valid).to(torch.long)
        accepted = matches.cumprod(dim=1).sum(dim=1)
    counts = (accepted + 1).to(torch.int32)
    bonus_idx = qo[:bs] + accepted
    bonus = target_argmax.index_select(0, bonus_idx)
    tokens = torch.zeros((bs, width), dtype=torch.long, device=device)
    if gamma > 0:
        cols = torch.arange(gamma, device=device)
        draft_mask = cols[None, :] < accepted[:, None]
        tokens[:, :gamma] = torch.where(
            draft_mask, draft, torch.zeros_like(draft)
        )
    tokens.scatter_(1, accepted[:, None], bonus[:, None])
    return tokens, counts


def _apply_gpu_truncation_torch(
    tokens: torch.Tensor,
    counts: torch.Tensor,
    req_dev: torch.Tensor,
    state: DSparkDeviceState,
    eos_ids_tensor: torch.Tensor,
    *,
    update_state: bool,
) -> torch.Tensor:
    """Applies GPU max-length & EOS truncation without host sync, returning effective_counts."""
    batch, width = int(tokens.shape[0]), int(tokens.shape[1])
    device = tokens.device
    ctx_before = state.context_len.index_select(0, req_dev)
    stopped_req = state.stopped.index_select(0, req_dev) != 0
    max_cl = state.max_committed_len.index_select(0, req_dev)
    ig_eos = state.ignore_eos.index_select(0, req_dev) != 0
    rem64 = (max_cl - ctx_before).clamp(min=0)
    raw = counts.to(device=device, dtype=torch.int64)
    eff = torch.minimum(raw, rem64)
    hit_stop = raw >= rem64
    if int(eos_ids_tensor.numel()) > 0:
        cols = torch.arange(width, dtype=torch.int64, device=device)[None, :]
        in_range = (cols < eff[:, None]) & (~ig_eos[:, None])
        eos_match = (tokens[:, :, None] == eos_ids_tensor[None, None, :]).any(dim=-1) & in_range
        has_eos = eos_match.any(dim=-1)
        pos_or_big = torch.where(eos_match, cols, torch.full_like(cols, width))
        first_eos = pos_or_big.min(dim=-1).values
        eff = torch.where(has_eos, first_eos + 1, eff)
        hit_stop = hit_stop | has_eos
    eff = torch.where(stopped_req, torch.zeros_like(eff), eff)
    if update_state:
        state.context_len.index_add_(0, req_dev, eff)
        safe_last = (eff - 1).clamp(min=0)
        new_anchors = tokens.gather(1, safe_last[:, None]).squeeze(1)
        old_anchors = state.anchor.index_select(0, req_dev)
        state.anchor.index_copy_(0, req_dev, torch.where(eff > 0, new_anchors, old_anchors))
        new_stopped = (stopped_req | hit_stop).to(torch.uint8)
        state.stopped.index_copy_(0, req_dev, new_stopped)
    return eff.to(torch.int32)


def stochastic_accept_tokens_gpu(
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_logits: torch.Tensor,
    *,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    verify_lens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rejection sampling over `[bs, width, vocab]` target logits using FlashInfer on CUDA."""
    bs, gamma = int(draft_tokens.shape[0]), int(draft_tokens.shape[1])
    width = gamma + 1
    vocab = int(target_logits.shape[-1])
    device = target_logits.device
    if bs == 0:
        return (
            torch.zeros((0, width), dtype=torch.long, device=device),
            torch.zeros(0, dtype=torch.int32, device=device),
        )
    temps = temperatures.reshape(-1).to(device=device, dtype=torch.float32)
    tks = top_ks.reshape(-1).to(device=device, dtype=torch.int32)
    tps = top_ps.reshape(-1).to(device=device, dtype=torch.float32)
    row_temps = temps[:, None].expand(bs, width).reshape(-1)
    row_tks = tks[:, None].expand(bs, width).reshape(-1)
    row_tps = tps[:, None].expand(bs, width).reshape(-1)
    target_probs = logits_to_probs(
        target_logits.reshape(bs * width, vocab), row_temps, row_tks, row_tps
    ).view(bs, width, vocab)
    q_probs = draft_probs.to(device=device, dtype=torch.float32)
    seeds_i64 = seeds.reshape(-1).to(device=device, dtype=torch.int64)
    off_i64 = offsets.reshape(-1).to(device=device, dtype=torch.int64)

    if target_logits.is_cuda and gamma > 0:
        out_i32, _acc_num, emitted_draft = flashinfer.sampling.chain_speculative_sampling(
            q_probs,
            draft_tokens.to(device=device, dtype=torch.int32),
            target_probs,
            deterministic=True,
            seed=seeds_i64 ^ _REJECT_RNG_SALT,
            offset=off_i64,
        )
        accepted = emitted_draft.to(torch.long)
        tokens = torch.where(out_i32 >= 0, out_i32.to(torch.long), torch.zeros_like(out_i32, dtype=torch.long))
        if verify_lens is not None:
            vl = verify_lens.reshape(-1).to(device=device, dtype=torch.long)
            limit = (vl - 1).clamp(min=0, max=gamma)
            capped = accepted >= limit
            accepted = torch.where(capped, limit, accepted)
            bonus_orig = tokens.gather(1, accepted[:, None]).squeeze(1)
            row_idx = torch.arange(bs, device=device)
            bonus_probs = target_probs[row_idx, limit]
            bonus_cap = flashinfer.sampling.sampling_from_probs(
                bonus_probs,
                deterministic=True,
                seed=seeds_i64 ^ _BONUS_RNG_SALT,
                offset=off_i64 + limit,
            ).to(torch.long)
            cols = torch.arange(width, device=device)[None, :]
            keep_mask = cols < accepted[:, None]
            tokens = torch.where(keep_mask, tokens, torch.zeros_like(tokens))
            bonus_tok = torch.where(capped, bonus_cap, bonus_orig)
            tokens.scatter_(1, accepted[:, None], bonus_tok[:, None])
        return tokens, (accepted + 1).to(torch.int32)

    tokens = torch.zeros((bs, width), dtype=torch.long, device=device)
    counts = torch.ones(bs, dtype=torch.int32, device=device)
    for b in range(bs):
        vl_b = int(verify_lens[b].item()) if verify_lens is not None else width
        limit = max(0, min(vl_b - 1, gamma))
        gen = torch.Generator(device="cpu")
        gen.manual_seed(
            (int(seeds_i64[b].item()) ^ _REJECT_RNG_SALT ^ int(off_i64[b].item()))
            & 0x7FFFFFFFFFFFFFFF
        )
        acc = 0
        bonus: int | None = None
        for j in range(limit):
            d = int(draft_tokens[b, j].item())
            p_j = target_probs[b, j].cpu()
            q_j = q_probs[b, j].cpu()
            u = float(torch.rand((), generator=gen).item())
            qd = float(q_j[d].item())
            pd = float(p_j[d].item())
            if qd > 0.0 and u <= min(1.0, pd / qd):
                tokens[b, acc] = d
                acc += 1
            else:
                diff = (p_j - q_j).clamp(min=0.0)
                s = float(diff.sum().item())
                dist = (diff / s) if s > 0.0 else p_j
                bonus = int(torch.multinomial(dist, 1, generator=gen)[0].item())
                break
        if bonus is None:
            p_last = target_probs[b, acc].cpu()
            bonus = int(torch.multinomial(p_last, 1, generator=gen)[0].item())
        tokens[b, acc] = bonus
        counts[b] = acc + 1
    return tokens, counts


def stochastic_accept_tokens_packed_gpu(
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_logits_packed: torch.Tensor,
    qo_indptr: torch.Tensor,
    verify_lens: torch.Tensor,
    *,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rejection sampling over compact packed `[total_rows, vocab]` target logits."""
    bs, gamma = int(draft_tokens.shape[0]), int(draft_tokens.shape[1])
    width = gamma + 1
    vocab = int(target_logits_packed.shape[-1])
    device = target_logits_packed.device
    if bs == 0:
        return (
            torch.zeros((0, width), dtype=torch.long, device=device),
            torch.zeros(0, dtype=torch.int32, device=device),
        )
    qo = qo_indptr.reshape(-1).to(device=device, dtype=torch.long)
    vl = verify_lens.reshape(-1).to(device=device, dtype=torch.long)
    cols = torch.arange(width, dtype=torch.long, device=device)[None, :]
    valid = cols < vl[:, None]
    src_idx = torch.where(valid, qo[:bs, None] + cols, torch.zeros_like(cols))
    dense_logits = target_logits_packed.index_select(0, src_idx.reshape(-1)).view(
        bs, width, vocab
    )
    return stochastic_accept_tokens_gpu(
        draft_tokens,
        draft_probs,
        dense_logits,
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        seeds=seeds,
        offsets=offsets,
        verify_lens=vl,
    )


def finalize_tokens(
    draft_tokens: list[list[int]],
    accepted_counts: list[int],
    bonus: list[int],
    remaining_new_tokens: list[int],
    eos_token_ids: frozenset[int],
    ignore_eos: list[bool] | None = None,
) -> list[TokenBlock]:
    """Builds emitted token blocks, truncating at EOS inclusive or remaining length."""
    count = len(draft_tokens)
    if not (
        len(accepted_counts) == len(bonus) == len(remaining_new_tokens) == count
    ):
        raise ValueError("draft_tokens, accepted_counts, bonus, and remaining lengths differ")
    if ignore_eos is None:
        ignore_flags = [False] * count
    else:
        if len(ignore_eos) != count:
            raise ValueError("ignore_eos length must match draft_tokens")
        ignore_flags = [bool(flag) for flag in ignore_eos]

    blocks: list[TokenBlock] = []
    for i in range(count):
        accepted = int(accepted_counts[i])
        draft_i = draft_tokens[i]
        if accepted < 0 or accepted > len(draft_i):
            raise ValueError(
                f"accepted_counts[{i}]={accepted} out of range 0..{len(draft_i)}"
            )
        remaining = int(remaining_new_tokens[i])
        if remaining <= 0:
            raise ValueError(f"remaining_new_tokens[{i}] must be > 0, got {remaining}")

        emitted = [int(tok) for tok in draft_i[:accepted]] + [int(bonus[i])]
        blocks.append(
            _truncate_emitted(emitted, remaining, eos_token_ids, ignore_flags[i])
        )
    return blocks


def finalize_emitted_tokens(
    tokens_rows: list[list[int]],
    counts: list[int],
    remaining: list[int],
    eos_token_ids: frozenset[int],
    ignore_eos: list[bool] | None = None,
) -> list[TokenBlock]:
    """Builds emitted token blocks from padded token rows and acceptance counts."""
    count = len(tokens_rows)
    if len(counts) != count or len(remaining) != count:
        raise ValueError("tokens_rows, counts, and remaining lengths differ")
    if ignore_eos is None:
        ignore_flags = [False] * count
    else:
        if len(ignore_eos) != count:
            raise ValueError("ignore_eos length must match tokens_rows")
        ignore_flags = [bool(flag) for flag in ignore_eos]
    blocks: list[TokenBlock] = []
    for i in range(count):
        row = tokens_rows[i]
        n = int(counts[i])
        if n < 1 or n > len(row):
            raise ValueError(
                f"counts[{i}]={n} out of range 1..{len(row)}"
            )
        remaining_i = int(remaining[i])
        if remaining_i <= 0:
            raise ValueError(
                f"remaining_new_tokens[{i}] must be > 0, got {remaining_i}"
            )
        emitted = [int(tok) for tok in row[:n]]
        blocks.append(
            _truncate_emitted(emitted, remaining_i, eos_token_ids, ignore_flags[i])
        )
    return blocks


class DSparkRunner:
    """Phase 1 eager DSpark runner bridging draft speculation and target verify."""

    def __init__(
        self,
        *,
        target_model: Any,
        draft_model: Any,
        target_kv_pool: Any,
        draft_kv_pool: Any,
        target_attention: Any,
        target_kv_store: Any,
        eos_token_ids: frozenset[int],
        budget_planner: Any | None = None,
        verify_mode: str = "compact",
        draft_kv_update: str = "all",
        single_graph: bool = False,
    ) -> None:
        if verify_mode not in {"cap-accept", "compact"}:
            raise ValueError(
                f"verify_mode must be 'cap-accept' or 'compact', got {verify_mode!r}"
            )
        if draft_kv_update not in {"all", "last"}:
            raise ValueError(
                f"draft_kv_update must be 'all' or 'last', got {draft_kv_update!r}"
            )
        if budget_planner is not None and not callable(
            getattr(budget_planner, "plan_batch_budget", None)
        ):
            raise ValueError(
                "budget_planner must provide a callable plan_batch_budget"
            )
        self.target_model = target_model
        self.draft_model = draft_model
        self.target_kv_pool = target_kv_pool
        self.draft_kv_pool = draft_kv_pool
        self.target_attention = target_attention
        self.target_kv_store = target_kv_store
        self.eos_token_ids = frozenset(int(t) for t in eos_token_ids)
        self.verify_mode = verify_mode
        self.draft_kv_update = draft_kv_update
        gamma = getattr(getattr(draft_model, "config", None), "gamma", None)
        if gamma is None:
            gamma = self.verify_width - 1
        self._gamma = int(gamma)
        if budget_planner is None:
            budget_planner = DSparkBudgetPlanner(
                gamma=self._gamma, width=self.verify_width
            )
        self.budget_planner = budget_planner
        self._confidence_history: dict[tuple[int, int], tuple[float, ...]] = {}
        self.last_verify_lens: list[int] = []
        self.last_total_verify_rows = 0
        self.last_verify_margins: list[float] = []
        self.last_verify_margin_min: float | None = None
        self.last_counts: list[int] = []

        width = self.verify_width
        max_batch = max(
            1,
            int(
                getattr(
                    target_kv_pool,
                    "max_batch",
                    getattr(draft_kv_pool, "max_batch", 1),
                )
            ),
        )
        device = torch.device(
            getattr(target_kv_pool, "device", getattr(draft_kv_pool, "device", torch.device("cpu")))
        )
        self.device_state = DSparkDeviceState(
            context_len=torch.zeros(max_batch, dtype=torch.int64, device=device),
            anchor=torch.zeros(max_batch, dtype=torch.int64, device=device),
            out_tokens=(
                torch.zeros((max_batch, width), dtype=torch.int64, device=device),
                torch.zeros((max_batch, width), dtype=torch.int64, device=device),
            ),
            out_counts=(
                torch.zeros(max_batch, dtype=torch.int32, device=device),
                torch.zeros(max_batch, dtype=torch.int32, device=device),
            ),
            out_confidence=(
                torch.zeros((max_batch, self._gamma), dtype=torch.float32, device=device),
                torch.zeros((max_batch, self._gamma), dtype=torch.float32, device=device),
            ),
            out_verify_lens=(
                torch.zeros(max_batch, dtype=torch.int32, device=device),
                torch.zeros(max_batch, dtype=torch.int32, device=device),
            ),
            out_margins=(
                torch.zeros(max_batch * width, dtype=torch.float32, device=device),
                torch.zeros(max_batch * width, dtype=torch.float32, device=device),
            ),
            req_slots_buf=torch.zeros(max_batch, dtype=torch.int64, device=device),
            tmp_seq=torch.zeros(max_batch, dtype=torch.int64, device=device),
            tmp_tokens=torch.zeros(max_batch * width, dtype=torch.int64, device=device),
            max_committed_len=torch.full(
                (max_batch,), 1 << 60, dtype=torch.int64, device=device
            ),
            ignore_eos=torch.ones(max_batch, dtype=torch.uint8, device=device),
            stopped=torch.zeros(max_batch, dtype=torch.uint8, device=device),
            effective_counts=torch.zeros(max_batch, dtype=torch.int32, device=device),
            temperatures=torch.zeros(max_batch, dtype=torch.float32, device=device),
            top_ks=torch.full((max_batch,), -1, dtype=torch.int32, device=device),
            top_ps=torch.ones(max_batch, dtype=torch.float32, device=device),
            seeds=torch.zeros(max_batch, dtype=torch.int64, device=device),
        )
        eos_sorted = sorted(self.eos_token_ids)
        self._num_eos = len(eos_sorted)
        self._eos_ids_gpu = torch.tensor(
            eos_sorted, dtype=torch.int64, device=device
        )
        self._slot_sampling_cfg: dict[int, tuple[float, int, float]] = {}
        self._kv_store_supports_device_args = hasattr(
            target_kv_store, "_verify_req_slots_i64"
        )
        fbh = getattr(draft_model, "forward_block_hidden_device", None)
        self._draft_supports_stopped = (
            callable(fbh) and "stopped" in inspect.signature(fbh).parameters
        )
        self._graph_pool: Any | None = None
        self._single_graph = single_graph
        self._greedy_graphs: dict[tuple[int, int, str], torch.cuda.CUDAGraph] = {}
        self._draft_backbone_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._draft_greedy_tail_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._verify_forward_graphs: dict[tuple[int, int, str], torch.cuda.CUDAGraph] = {}
        self._verify_greedy_epilogue_graphs: dict[
            tuple[int, int, str], torch.cuda.CUDAGraph
        ] = {}
        self._graph_buffers: dict[str, torch.Tensor] = {}
        self._max_graph_batch = 0
        self._top2_ws: (
            tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None
        self._persistent_graphs: dict[int, DSparkPersistentGraph] = {}
        self._persistent_child_graphs: list[torch.cuda.CUDAGraph] = []
        self._persistent_ctrl: dict[int, dict[str, torch.Tensor]] = {}
        self._mapped_ring: DSparkMappedRing | None = None
        self.last_burst_step_infos: list[dict[str, Any]] = []
        pin = device.type == "cuda"
        self._pinned_tokens = tuple(
            torch.zeros(
                (max_batch, width), dtype=torch.int64, pin_memory=pin
            )
            for _ in range(2)
        )
        self._pinned_counts = tuple(
            torch.zeros(max_batch, dtype=torch.int32, pin_memory=pin)
            for _ in range(2)
        )
        self._pinned_confidence = tuple(
            torch.zeros(
                (max_batch, self._gamma), dtype=torch.float32, pin_memory=pin
            )
            for _ in range(2)
        )
        self._pinned_verify_lens = tuple(
            torch.zeros(max_batch, dtype=torch.int32, pin_memory=pin)
            for _ in range(2)
        )
        self._pinned_margins = tuple(
            torch.zeros(max_batch * width, dtype=torch.float32, pin_memory=pin)
            for _ in range(2)
        )
        self._copy_stream: torch.cuda.Stream | None = None
        self._copy_done_events: tuple[torch.cuda.Event, ...] = ()
        if pin:
            with torch.cuda.device(device):
                # Side stream so D2H readback of N depends only on N's event, not on
                # N+1 kernels already queued on the main stream.
                self._copy_stream = torch.cuda.Stream(device=device)
                self._copy_done_events = tuple(torch.cuda.Event() for _ in range(2))

    @property
    def verify_width(self) -> int:
        return int(self.draft_model.verify_width)

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return tuple(self.draft_model.target_layer_ids)

    def configure_slot_limits(
        self,
        req_slots: Sequence[int],
        max_committed_lens: Sequence[int],
        ignore_eos_flags: Sequence[bool],
        *,
        reset_stopped: bool = True,
    ) -> None:
        """Sets per-slot GPU truncation limits for EOS & remaining-length checks."""
        if not req_slots:
            return
        state = self.device_state
        device = state.context_len.device
        idx = torch.tensor([int(s) for s in req_slots], dtype=torch.int64, device=device)
        mcl = torch.tensor(
            [int(x) for x in max_committed_lens], dtype=torch.int64, device=device
        )
        ig = torch.tensor(
            [1 if f else 0 for f in ignore_eos_flags], dtype=torch.uint8, device=device
        )
        state.max_committed_len.index_copy_(0, idx, mcl)
        state.ignore_eos.index_copy_(0, idx, ig)
        if reset_stopped:
            state.stopped.index_fill_(0, idx, 0)

    def configure_slot_sampling(
        self,
        req_slots: Sequence[int],
        temperatures: Sequence[float],
        top_ks: Sequence[int],
        top_ps: Sequence[float],
        seeds: Sequence[int],
    ) -> None:
        """Sets per-slot sampling parameters on device without host sync."""
        if not req_slots:
            return
        state = self.device_state
        device = state.context_len.device
        slots = [int(s) for s in req_slots]
        temps = [float(t) for t in temperatures]
        tks = [int(k) for k in top_ks]
        tps = [float(p) for p in top_ps]
        sds = [int(s) for s in seeds]
        for s, t, k, p in zip(slots, temps, tks, tps):
            self._slot_sampling_cfg[s] = (t, k, p)
        idx = torch.tensor(slots, dtype=torch.int64, device=device)
        state.temperatures.index_copy_(
            0, idx, torch.tensor(temps, dtype=torch.float32, device=device)
        )
        state.top_ks.index_copy_(
            0, idx, torch.tensor(tks, dtype=torch.int32, device=device)
        )
        state.top_ps.index_copy_(
            0, idx, torch.tensor(tps, dtype=torch.float32, device=device)
        )
        state.seeds.index_copy_(
            0, idx, torch.tensor(sds, dtype=torch.int64, device=device)
        )

    def _is_batch_greedy(self, req_slots: Sequence[int]) -> bool:
        for slot in req_slots:
            t, k, _ = self._slot_sampling_cfg.get(int(slot), (0.0, -1, 1.0))
            if t > 0.0 and k != 1:
                return False
        return True

    def close_graphs(self) -> None:
        """Releases captured DSpark CUDA graphs and static graph buffers."""
        for pgraph in self._persistent_graphs.values():
            pgraph.close()
        self._persistent_graphs.clear()
        self._persistent_child_graphs.clear()
        self._persistent_ctrl.clear()
        if self._mapped_ring is not None:
            self._mapped_ring.close()
            self._mapped_ring = None
        self._greedy_graphs.clear()
        self._draft_backbone_graphs.clear()
        self._draft_greedy_tail_graphs.clear()
        self._verify_forward_graphs.clear()
        self._verify_greedy_epilogue_graphs.clear()
        self._graph_buffers.clear()
        self._graph_pool = None
        self._max_graph_batch = 0
        self._top2_ws = None

    @torch.no_grad()
    def capture_graphs(
        self,
        buckets: Sequence[int],
        *,
        max_burst_steps: int = 8,
    ) -> list[int]:
        """Captures draft backbone, greedy tail, verify forward, and epilogue CUDA graphs."""
        device = self.draft_kv_pool.device
        if device.type != "cuda":
            return []
        dcfg = getattr(self.draft_model, "config", None)
        tcfg = getattr(self.target_model, "config", None)
        if (
            dcfg is None
            or tcfg is None
            or int(getattr(dcfg, "head_dim", 0)) != 128
            or self.draft_kv_pool.kv_cache.dtype != torch.bfloat16
            or not bool(getattr(self.target_model, "_weights_loaded", False))
            or not callable(getattr(self.target_model, "forward_step_verify_graph", None))
            or not self._kv_store_supports_device_args
            or not callable(getattr(self.target_attention, "prepare_verify_device", None))
        ):
            return []

        max_pool_batch = int(getattr(self.target_kv_pool, "max_batch", 1))
        valid_buckets = sorted({int(b) for b in buckets if 1 <= int(b) <= max_pool_batch})
        if not valid_buckets:
            return []
        max_bs = max(valid_buckets)
        width = self.verify_width
        gamma = self._gamma
        hidden_size = int(dcfg.hidden_size)
        vocab_size = int(tcfg.vocab_size)
        draft_vocab_size = int(getattr(self.draft_model, "draft_vocab_size", vocab_size))
        aux_dim = len(self.target_layer_ids) * hidden_size
        max_rows = max_bs * width

        self.close_graphs()
        if hasattr(self.target_model, "allocate_scratch"):
            self.target_model.allocate_scratch(max_rows)
        page_table = self.target_kv_pool.page_table_gpu
        max_pages_per_req = int(page_table.shape[1])
        self.target_kv_store.metadata.ensure_capacity(
            max_bs, max_bs * max_pages_per_req + 1, max_rows + 1, device
        )

        bufs = {
            "ctx": torch.zeros(max_bs, dtype=torch.int64, device=device),
            "anchor": torch.zeros(max_bs, dtype=torch.int64, device=device),
            "draft_hidden": torch.zeros(
                (max_bs, gamma, hidden_size), dtype=torch.bfloat16, device=device
            ),
            "base_logits": torch.zeros(
                (max_bs, gamma, draft_vocab_size), dtype=torch.bfloat16, device=device
            ),
            "draft_tokens": torch.zeros((max_bs, gamma), dtype=torch.int64, device=device),
            "conf": torch.zeros((max_bs, gamma), dtype=torch.float32, device=device),
            "verify_ids": torch.zeros(max_rows, dtype=torch.int64, device=device),
            "verify_vl": torch.zeros(max_bs, dtype=torch.int32, device=device),
            "verify_logits": torch.zeros(
                (max_rows, vocab_size), dtype=torch.bfloat16, device=device
            ),
            "verify_aux": torch.zeros(
                (max_rows, aux_dim), dtype=torch.bfloat16, device=device
            ),
            "out_tokens": torch.zeros((max_bs, width), dtype=torch.int64, device=device),
            "out_counts": torch.zeros(max_bs, dtype=torch.int32, device=device),
            "eff_counts": torch.zeros(max_bs, dtype=torch.int32, device=device),
            "out_margins": torch.zeros(max_rows, dtype=torch.float32, device=device),
            "top2_v1": torch.zeros((max_rows, 64), dtype=torch.float32, device=device),
            "top2_i1": torch.zeros((max_rows, 64), dtype=torch.int32, device=device),
            "top2_v2": torch.zeros((max_rows, 64), dtype=torch.float32, device=device),
            "argmax": torch.zeros(max_rows, dtype=torch.int64, device=device),
        }
        self._graph_buffers = bufs
        self._max_graph_batch = max_bs

        state = self.device_state
        state.req_slots_buf[:max_bs].copy_(
            torch.arange(max_bs, dtype=torch.int64, device=device)
        )
        state.context_len.zero_()
        state.anchor.zero_()
        state.stopped.fill_(1)

        mode = self.verify_mode
        is_flat = bool(getattr(self.budget_planner, "_flat", False))
        planner_tiers = getattr(self.budget_planner, "tiers", None)
        sps_tbl = getattr(self.budget_planner, "sps_table", None)
        enable_persistent = mode == "compact" and max_bs <= 8 and width <= 8
        if enable_persistent:
            self._mapped_ring = DSparkMappedRing(
                max_steps=max(1, int(max_burst_steps)),
                max_bs=max_bs,
                width=width,
            )

        with torch.cuda.device(device):
            self._graph_pool = torch.cuda.graph_pool_handle()
            cap_stream = torch.cuda.Stream(device=device)
            cap_stream.wait_stream(torch.cuda.current_stream(device=device))
            try:
                # Capture descending so shared scratch workspaces (e.g. Markov) stay sized for max_bs.
                for bs in sorted(valid_buckets, reverse=True):
                    req_dev = state.req_slots_buf[:bs]

                    def _run_backbone() -> None:
                        bufs["ctx"][:bs].copy_(state.context_len.index_select(0, req_dev))
                        bufs["anchor"][:bs].copy_(state.anchor.index_select(0, req_dev))
                        h = self.draft_model.forward_block_hidden_device(
                            bufs["anchor"][:bs],
                            bufs["ctx"][:bs],
                            req_dev,
                            page_table,
                            self.draft_kv_pool,
                            stopped=state.stopped,
                        )
                        bufs["draft_hidden"][:bs].copy_(h)
                        bufs["base_logits"][:bs].copy_(
                            self.draft_model.compute_base_logits(h)
                        )

                    def _run_greedy_tail() -> None:
                        self.draft_model.sample_markov_greedy(
                            bufs["anchor"][:bs],
                            bufs["base_logits"][:bs],
                            out=bufs["draft_tokens"][:bs],
                        )
                        bufs["conf"][:bs].copy_(
                            self.draft_model.compute_confidence(
                                bufs["draft_hidden"][:bs],
                                bufs["anchor"][:bs],
                                bufs["draft_tokens"][:bs],
                            )
                        )

                    with torch.cuda.stream(cap_stream):
                        for _ in range(2):
                            _run_backbone()
                            _run_greedy_tail()
                    cap_stream.synchronize()

                    g_bb = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_bb, pool=self._graph_pool, stream=cap_stream):
                        _run_backbone()
                    cap_stream.synchronize()
                    self._draft_backbone_graphs[bs] = g_bb

                    g_gt = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_gt, pool=self._graph_pool, stream=cap_stream):
                        _run_greedy_tail()
                    cap_stream.synchronize()
                    self._draft_greedy_tail_graphs[bs] = g_gt

                    if mode == "cap-accept" or is_flat:
                        tiers = (bs * width,)
                    elif bs == 1 and width == 8:
                        tiers = (1, 2, 4, 6, 8)
                    else:
                        tiers = tuple(
                            sorted({bs, max(bs, (bs * width) // 2), bs * width})
                        )
                    if planner_tiers:
                        extra = [
                            int(t) for t in planner_tiers if bs <= int(t) <= bs * width
                        ]
                        tiers = tuple(sorted(set(tiers) | set(extra)))

                    if enable_persistent:
                        g_p_draft = torch.cuda.CUDAGraph(keep_graph=True)
                        with torch.cuda.graph(
                            g_p_draft, pool=self._graph_pool, stream=cap_stream
                        ):
                            _run_backbone()
                            _run_greedy_tail()
                        cap_stream.synchronize()
                        self._persistent_child_graphs.append(g_p_draft)
                        if sps_tbl is not None and not sps_tbl.is_flat:
                            p_tiers = tiers
                            p_sps = tuple(float(sps_tbl.lookup(t)) for t in p_tiers)
                            force_idx = -1
                        else:
                            p_tiers = (bs * width,)
                            p_sps = (1.0,)
                            force_idx = 0
                        p_tier_set = set(p_tiers)
                        branch_by_tier: dict[int, torch.cuda.CUDAGraph] = {}
                    else:
                        g_p_draft = None
                        p_tiers = ()
                        p_sps = ()
                        force_idx = 0
                        p_tier_set = set()
                        branch_by_tier = {}

                    for total_rows in tiers:
                        is_compact_sub = mode == "compact" and total_rows < bs * width
                        use_vl = is_compact_sub or mode == "cap-accept"

                        def _run_verify_fwd() -> None:
                            if is_compact_sub:
                                bufs["verify_vl"][:bs].copy_(
                                    allocate_verify_lens(
                                        bufs["conf"][:bs], total_rows, width=width
                                    )
                                )
                            else:
                                bufs["verify_vl"][:bs].fill_(width)
                            if is_compact_sub:
                                self.target_kv_store.prepare_verify_device_packed(
                                    None,
                                    self.target_kv_pool,
                                    bufs["ctx"][:bs],
                                    bufs["verify_vl"][:bs],
                                    total_rows,
                                    width=width,
                                    req_slots_gpu=req_dev,
                                    stopped_gpu=state.stopped,
                                    anchors_gpu=bufs["anchor"][:bs],
                                    draft_tokens_gpu=bufs["draft_tokens"][:bs],
                                    verify_ids_out=bufs["verify_ids"][:total_rows],
                                )
                            else:
                                self.target_kv_store.prepare_verify_device(
                                    None,
                                    self.target_kv_pool,
                                    bufs["ctx"][:bs],
                                    q_len=width,
                                    req_slots_gpu=req_dev,
                                    stopped_gpu=state.stopped,
                                    anchors_gpu=bufs["anchor"][:bs],
                                    draft_tokens_gpu=bufs["draft_tokens"][:bs],
                                    verify_ids_out=bufs["verify_ids"][: bs * width],
                                )
                            self.target_attention.prepare_verify_device(
                                bs, max_q_len=width
                            )
                            self.target_model.forward_step_verify_graph(
                                bs,
                                total_rows,
                                bufs["verify_ids"],
                                bufs["verify_logits"],
                                bufs["verify_aux"],
                                self.target_kv_pool,
                                self.target_attention,
                                self.target_kv_store,
                                self.target_layer_ids,
                            )

                        def _run_verify_epi() -> None:
                            qo_ptr = (
                                self.target_kv_store.metadata.qo_indptr_gpu[: bs + 1]
                                if mode == "compact"
                                else None
                            )
                            vl_ptr = bufs["verify_vl"][:bs] if use_vl else None
                            dspark_greedy_accept_truncate(
                                bufs["verify_logits"][:total_rows],
                                bufs["draft_tokens"][:bs],
                                req_dev,
                                state.context_len,
                                state.anchor,
                                bufs["out_tokens"][:bs],
                                bufs["out_counts"][:bs],
                                bufs["eff_counts"][:bs],
                                bufs["out_margins"][:total_rows],
                                bufs["top2_v1"][:total_rows],
                                bufs["top2_i1"][:total_rows],
                                bufs["top2_v2"][:total_rows],
                                bufs["argmax"][:total_rows],
                                qo_indptr=qo_ptr,
                                verify_lens=vl_ptr,
                                max_committed_len=state.max_committed_len,
                                ignore_eos=state.ignore_eos,
                                eos_ids=self._eos_ids_gpu,
                                num_eos=self._num_eos,
                                stopped=state.stopped,
                                update_state=True,
                            )
                            last_kw = (
                                {"last_only": True}
                                if self.draft_kv_update == "last"
                                else {}
                            )
                            if mode == "compact":
                                self.draft_model.write_context_kv_device_packed(
                                    bufs["verify_aux"][:total_rows],
                                    self.target_kv_store.metadata.qo_indptr_gpu[
                                        : bs + 1
                                    ],
                                    bufs["ctx"][:bs],
                                    bufs["eff_counts"][:bs],
                                    req_dev,
                                    page_table,
                                    self.draft_kv_pool,
                                    width=width,
                                    **last_kw,
                                )
                            else:
                                self.draft_model.write_context_kv_device(
                                    bufs["verify_aux"][:total_rows],
                                    bufs["ctx"][:bs],
                                    bufs["eff_counts"][:bs],
                                    req_dev,
                                    page_table,
                                    self.draft_kv_pool,
                                    **last_kw,
                                )

                        with torch.cuda.stream(cap_stream):
                            for _ in range(2):
                                _run_verify_fwd()
                                _run_verify_epi()
                        cap_stream.synchronize()

                        g_vf = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(
                            g_vf, pool=self._graph_pool, stream=cap_stream
                        ):
                            _run_verify_fwd()
                        cap_stream.synchronize()
                        self._verify_forward_graphs[(bs, total_rows, mode)] = g_vf

                        g_ve = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(
                            g_ve, pool=self._graph_pool, stream=cap_stream
                        ):
                            _run_verify_epi()
                        cap_stream.synchronize()
                        self._verify_greedy_epilogue_graphs[(bs, total_rows, mode)] = (
                            g_ve
                        )
                        if self._single_graph and mode == "compact":
                            # A straight-line GPU step, without the WHILE controller or ring.
                            whole = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(whole, pool=self._graph_pool, stream=cap_stream):
                                _run_backbone()
                                _run_greedy_tail()
                                _run_verify_fwd()
                                _run_verify_epi()
                            cap_stream.synchronize()
                            self._greedy_graphs[(bs, total_rows, mode)] = whole
                        if enable_persistent and total_rows in p_tier_set:
                            g_p_branch = torch.cuda.CUDAGraph(keep_graph=True)
                            with torch.cuda.graph(
                                g_p_branch, pool=self._graph_pool, stream=cap_stream
                            ):
                                _run_verify_fwd()
                                _run_verify_epi()
                            cap_stream.synchronize()
                            self._persistent_child_graphs.append(g_p_branch)
                            branch_by_tier[total_rows] = g_p_branch

                    if enable_persistent and g_p_draft is not None:
                        assert self._mapped_ring is not None
                        ctrl = {
                            "tiers": torch.tensor(p_tiers, dtype=torch.int32, device=device),
                            "tier_sps": torch.tensor(p_sps, dtype=torch.float32, device=device),
                            "force_tier": torch.tensor([force_idx], dtype=torch.int32, device=device),
                            "sel_tier": torch.zeros(1, dtype=torch.int32, device=device),
                            "alloc_tokens": torch.zeros(bs, dtype=torch.int64, device=device),
                            "step_idx": torch.zeros(1, dtype=torch.int32, device=device),
                            "max_steps": torch.zeros(1, dtype=torch.int32, device=device),
                        }
                        self._persistent_ctrl[bs] = ctrl
                        self._persistent_graphs[bs] = DSparkPersistentGraph(
                            g_draft_raw=g_p_draft.raw_cuda_graph(),
                            g_branch_raws=[
                                branch_by_tier[t].raw_cuda_graph() for t in p_tiers
                            ],
                            conf=bufs["conf"][:bs],
                            req_slots=state.req_slots_buf,
                            stopped=state.stopped,
                            tiers=ctrl["tiers"],
                            tier_sps=ctrl["tier_sps"],
                            force_tier_idx=ctrl["force_tier"],
                            selected_tier_out=ctrl["sel_tier"],
                            out_tokens=bufs["out_tokens"][:bs],
                            raw_counts=bufs["out_counts"][:bs],
                            eff_counts=bufs["eff_counts"][:bs],
                            verify_lens=bufs["verify_vl"][:bs],
                            out_margins=bufs["out_margins"],
                            context_len=state.context_len,
                            alloc_tokens=ctrl["alloc_tokens"],
                            step_idx_dev=ctrl["step_idx"],
                            max_steps_dev=ctrl["max_steps"],
                            ring_dev_ptr=self._mapped_ring.dev_ptr,
                            bs=bs,
                            gamma=gamma,
                            width=width,
                            stream=cap_stream,
                        )
            finally:
                torch.cuda.current_stream(device=device).wait_stream(cap_stream)
                state.stopped.zero_()
                state.context_len.zero_()
                state.anchor.zero_()
                state.req_slots_buf.zero_()
                if hasattr(self.target_kv_store, "_prepared_key"):
                    self.target_kv_store._prepared_key = None
        return valid_buckets

    def plan_budget(self, plan_view: PlanView) -> int:
        """Returns the CPU total verify-row budget from stored history."""
        req_slots = _cpu_int_list(getattr(plan_view, "req_slots", None))
        batch = len(req_slots)
        num_requests = int(getattr(plan_view, "num_requests", batch))
        if num_requests != batch:
            raise ValueError(
                f"req_slots length {batch} != num_requests {num_requests}"
            )
        if batch == 0:
            return 0
        req_gens = _cpu_int_list(getattr(plan_view, "req_generations", None))
        if len(req_gens) != batch:
            raise ValueError(
                f"req_generations length {len(req_gens)} != num_requests {batch}"
            )
        histories = [
            self._confidence_history.get((slot, gen))
            for slot, gen in zip(req_slots, req_gens)
        ]
        width = self.verify_width
        budget = int(self.budget_planner.plan_batch_budget(histories))
        return max(batch, min(batch * width, budget))

    def update_history(
        self,
        req_slots: Any,
        req_gens: Any,
        confidence_rows: Sequence[Sequence[float]],
    ) -> None:
        """Stores host-read confidence rows keyed by (slot, generation)."""
        slots = _cpu_int_list(req_slots)
        gens = _cpu_int_list(req_gens)
        rows = list(confidence_rows)
        if not (len(slots) == len(gens) == len(rows)):
            raise ValueError(
                "req_slots, req_gens, and confidence_rows lengths differ"
            )
        for slot, gen, row in zip(slots, gens, rows):
            values = tuple(float(v) for v in row)
            if len(values) != self._gamma:
                raise ValueError(
                    f"confidence history length {len(values)} != gamma {self._gamma}"
                )
            self._confidence_history[(int(slot), int(gen))] = values

    def reset_history(self, plan_view: PlanView) -> None:
        """Drops stale confidence history for slots starting a new prefill."""
        slots = set(_cpu_int_list(getattr(plan_view, "req_slots", None)))
        if not slots:
            return
        for key in tuple(self._confidence_history.keys()):
            if key[0] in slots:
                del self._confidence_history[key]

    @torch.no_grad()
    def inject_prefill_device(self, aux_hidden: torch.Tensor, batch: int) -> None:
        """Consume existing packed prefill metadata, including width-one mixed rows."""
        meta = self.target_kv_store.metadata
        rows = aux_hidden.shape[0]
        valid = torch.arange(rows, device=aux_hidden.device) < meta.qo_indptr_gpu[batch]
        pos = meta.tok_pos_gpu[:rows].masked_fill(~valid, 0)
        batches = meta.tok_batch_idx_gpu[:rows].masked_fill(~valid, 0)
        slots = meta.req_slots_gpu.index_select(0, batches)
        pool = self.draft_kv_pool
        pages = self.target_kv_pool.page_table_gpu[slots, pos // pool.page_size]
        # The fused verify writer rounds K slightly differently from FlashInfer.
        # Keep prefill KV identical even when the next proposal is a close tie.
        self.draft_model.write_prefill_kv(
            aux_hidden, pos, pages.masked_fill_(~valid, pool.scratch_page_id), pool
        )

    @torch.no_grad()
    def inject_prefill(self, plan_view: PlanView, aux_hidden: torch.Tensor) -> None:
        """Projects target aux hidden rows of a prefill chunk into draft context KV."""
        self.reset_history(plan_view)
        if aux_hidden.is_cuda and self._kv_store_supports_device_args and hasattr(self.draft_model, "write_prefill_kv"):
            if aux_hidden.shape[0] != plan_view.num_tokens:
                raise ValueError("aux_hidden rows must match prefill tokens")
            self.inject_prefill_device(aux_hidden, plan_view.num_requests)
            return
        q_lens = plan_view.q_lens.to(torch.long)
        num_tokens = int(q_lens.sum().item())
        if int(aux_hidden.shape[0]) != num_tokens:
            raise ValueError(
                f"aux_hidden rows {int(aux_hidden.shape[0])} != prefill tokens {num_tokens}"
            )
        if num_tokens == 0:
            return

        seq_lens = plan_view.seq_lens.to(torch.long)
        starts = seq_lens - q_lens
        row_bases = torch.cumsum(q_lens, dim=0) - q_lens
        offsets = torch.arange(num_tokens, dtype=torch.long) - torch.repeat_interleave(
            row_bases, q_lens
        )
        positions = torch.repeat_interleave(starts, q_lens) + offsets
        req_slots = torch.repeat_interleave(
            plan_view.req_slots.to(torch.long), q_lens
        )
        device = aux_hidden.device
        self.draft_model.write_context_kv(
            aux_hidden,
            positions.to(device=device),
            req_slots.to(device=device),
            self.target_kv_pool.page_table_gpu,
            self.draft_kv_pool,
        )

    def _ensure_top2_ws(
        self, rows: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ws = self._top2_ws
        if ws is None or ws[0] < rows or ws[1].device != device:
            ws = (
                rows,
                torch.empty((rows, 64), dtype=torch.float32, device=device),
                torch.empty((rows, 64), dtype=torch.int32, device=device),
                torch.empty((rows, 64), dtype=torch.float32, device=device),
                torch.empty((rows,), dtype=torch.int64, device=device),
            )
            self._top2_ws = ws
        return ws[1][:rows], ws[2][:rows], ws[3][:rows], ws[4][:rows]

    def _sampling_params(
        self, req_slots: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        st = self.device_state
        return (
            st.temperatures.index_select(0, req_slots),
            st.top_ks.index_select(0, req_slots),
            st.top_ps.index_select(0, req_slots),
            st.seeds.index_select(0, req_slots),
        )

    def _eager_verify_forward(
        self,
        plan_view: PlanView,
        anchors_dev: torch.Tensor,
        draft_tokens: torch.Tensor,
        req_dev: torch.Tensor,
        ctx_dev: torch.Tensor,
        vl_buf: torch.Tensor | None,
        *,
        mode: str,
        is_compact_sub: bool,
        batch: int,
        width: int,
        total_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        device = draft_tokens.device
        attn_prepare = getattr(self.target_attention, "prepare_verify_device", None)
        if attn_prepare is None:
            raise ValueError(
                "DSpark overlap requires attention adapter with device metadata support"
            )
        qo_indptr: torch.Tensor | None = None
        if is_compact_sub:
            assert vl_buf is not None
            qo_indptr = torch.zeros(batch + 1, dtype=torch.int32, device=device)
            qo_indptr[1:].copy_(torch.cumsum(vl_buf, dim=0, dtype=torch.int32))
            draft_long = draft_tokens.to(device=device, dtype=torch.long)
            anchors_long = anchors_dev.to(device=device, dtype=torch.long)
            verify_ids_grid = torch.cat([anchors_long[:, None], draft_long], dim=1)
            cols = torch.arange(width, dtype=torch.long, device=device)[None, :]
            valid = cols < vl_buf.to(torch.long)[:, None]
            dest_grid = qo_indptr[:batch].to(torch.long)[:, None] + cols
            packed_tokens = torch.zeros(total_rows + 1, dtype=torch.long, device=device)
            dest = torch.where(valid, dest_grid, torch.full_like(dest_grid, total_rows))
            packed_tokens.index_copy_(0, dest.reshape(-1), verify_ids_grid.reshape(-1))
            kv_prepare_packed = getattr(
                self.target_kv_store, "prepare_verify_device_packed", None
            )
            if kv_prepare_packed is None:
                raise ValueError(
                    "target_kv_store does not support prepare_verify_device_packed"
                )
            if self._kv_store_supports_device_args:
                kv_prepare_packed(
                    plan_view,
                    self.target_kv_pool,
                    ctx_dev,
                    vl_buf,
                    total_rows,
                    req_slots_gpu=req_dev,
                    stopped_gpu=self.device_state.stopped,
                )
            else:
                kv_prepare_packed(
                    plan_view, self.target_kv_pool, ctx_dev, vl_buf, total_rows
                )
            verify_input = packed_tokens[:total_rows]
        else:
            verify_input = torch.cat(
                [anchors_dev[:, None], draft_tokens.to(device=device, dtype=torch.long)],
                dim=1,
            ).reshape(-1)
            kv_prepare = getattr(self.target_kv_store, "prepare_verify_device", None)
            if kv_prepare is None:
                raise ValueError(
                    "target_kv_store does not support prepare_verify_device"
                )
            if self._kv_store_supports_device_args:
                kv_prepare(
                    plan_view,
                    self.target_kv_pool,
                    ctx_dev,
                    q_len=width,
                    req_slots_gpu=req_dev,
                    stopped_gpu=self.device_state.stopped,
                )
            else:
                kv_prepare(plan_view, self.target_kv_pool, ctx_dev, q_len=width)
        attn_prepare(batch, max_q_len=width)
        logits, aux_hidden = self.target_model.forward_step_with_hidden(
            plan_view,
            self.target_kv_pool,
            self.target_attention,
            self.target_kv_store,
            self.target_layer_ids,
            input_ids=verify_input,
            return_all_logits=True,
        )
        if int(logits.shape[0]) != total_rows or int(aux_hidden.shape[0]) != total_rows:
            raise ValueError(
                f"target outputs rows ({int(logits.shape[0])}, {int(aux_hidden.shape[0])}) "
                f"!= expected {total_rows}"
            )
        return logits, aux_hidden, qo_indptr

    def _finish_verify_eager(
        self,
        *,
        all_greedy: bool,
        draft_tokens: torch.Tensor,
        draft_probs: torch.Tensor | None,
        logits: torch.Tensor,
        aux_hidden: torch.Tensor,
        qo_indptr: torch.Tensor | None,
        vl_buf: torch.Tensor | None,
        is_compact_sub: bool,
        has_budget: bool,
        mode: str,
        req_dev: torch.Tensor,
        ctx_dev: torch.Tensor,
        out_tokens: torch.Tensor,
        out_counts: torch.Tensor,
        margin_buf: torch.Tensor,
        defer_injection: bool,
        batch: int,
        width: int,
    ) -> None:
        state = self.device_state
        total_rows = int(logits.shape[0])
        if (
            all_greedy
            and logits.is_cuda
            and logits.dtype == torch.bfloat16
            and batch <= 128
        ):
            v1, i1, v2, argmax_ws = self._ensure_top2_ws(total_rows, logits.device)
            vl_arg = (
                vl_buf
                if (has_budget and (is_compact_sub or mode == "cap-accept"))
                else None
            )
            dspark_greedy_accept_truncate(
                logits,
                draft_tokens.to(device=logits.device, dtype=torch.long),
                req_dev,
                state.context_len,
                state.anchor,
                out_tokens,
                out_counts,
                state.effective_counts[:batch],
                margin_buf,
                v1,
                i1,
                v2,
                argmax_ws,
                qo_indptr=qo_indptr,
                verify_lens=vl_arg,
                max_committed_len=state.max_committed_len,
                ignore_eos=state.ignore_eos,
                eos_ids=self._eos_ids_gpu,
                num_eos=self._num_eos,
                stopped=state.stopped,
                update_state=not defer_injection,
            )
            eff_counts = state.effective_counts[:batch]
        else:
            if all_greedy:
                if is_compact_sub:
                    assert qo_indptr is not None and vl_buf is not None
                    tokens, counts = greedy_accept_tokens_packed_gpu(
                        draft_tokens, logits, qo_indptr, vl_buf
                    )
                elif has_budget and mode == "cap-accept":
                    assert vl_buf is not None
                    tokens, counts = greedy_accept_tokens_capped_gpu(
                        draft_tokens, logits.reshape(batch, width, -1), vl_buf
                    )
                else:
                    tokens, counts = greedy_accept_tokens_gpu(
                        draft_tokens, logits.reshape(batch, width, -1)
                    )
            else:
                assert draft_probs is not None
                temps, tks, tps, sds = self._sampling_params(req_dev)
                if is_compact_sub:
                    assert qo_indptr is not None and vl_buf is not None
                    tokens, counts = stochastic_accept_tokens_packed_gpu(
                        draft_tokens,
                        draft_probs,
                        logits,
                        qo_indptr,
                        vl_buf,
                        temperatures=temps,
                        top_ks=tks,
                        top_ps=tps,
                        seeds=sds,
                        offsets=ctx_dev,
                    )
                else:
                    vl_arg = (
                        vl_buf
                        if (has_budget and mode == "cap-accept")
                        else None
                    )
                    tokens, counts = stochastic_accept_tokens_gpu(
                        draft_tokens,
                        draft_probs,
                        logits.reshape(batch, width, -1),
                        temperatures=temps,
                        top_ks=tks,
                        top_ps=tps,
                        seeds=sds,
                        offsets=ctx_dev,
                        verify_lens=vl_arg,
                    )
            out_tokens.copy_(tokens)
            out_counts.copy_(counts)
            margin_buf.copy_(verify_logit_margins(logits))
            if defer_injection:
                return
            eff_counts = _apply_gpu_truncation_torch(
                out_tokens,
                out_counts,
                req_dev,
                state,
                self._eos_ids_gpu,
                update_state=True,
            )

        if not defer_injection:
            page_table = self.target_kv_pool.page_table_gpu
            last_kw = {"last_only": True} if self.draft_kv_update == "last" else {}
            if is_compact_sub:
                assert qo_indptr is not None
                self.draft_model.write_context_kv_device_packed(
                    aux_hidden,
                    qo_indptr,
                    ctx_dev,
                    eff_counts,
                    req_dev,
                    page_table,
                    self.draft_kv_pool,
                    width=width,
                    **last_kw,
                )
            else:
                self.draft_model.write_context_kv_device(
                    aux_hidden,
                    ctx_dev,
                    eff_counts,
                    req_dev,
                    page_table,
                    self.draft_kv_pool,
                    **last_kw,
                )

    @torch.no_grad()
    def decode_step(
        self,
        plan_view: PlanView,
        remaining_new_tokens: list[int],
        ignore_eos: list[bool] | None = None,
    ) -> list[TokenBlock]:
        """Drafts a block, verifies against target KV, and commits context KV rows."""
        batch = int(plan_view.num_requests)
        if batch == 0:
            return []
        if ignore_eos is not None and len(ignore_eos) != batch:
            raise ValueError(
                f"ignore_eos length {len(ignore_eos)} != num_requests {batch}"
            )
        width = self.verify_width
        gamma = width - 1
        device = self.draft_kv_pool.device

        if int(plan_view.token_ids.shape[0]) != batch * width:
            raise ValueError(
                f"token_ids length {int(plan_view.token_ids.shape[0])} != "
                f"num_requests*verify_width {batch * width}"
            )
        anchors = (
            plan_view.token_ids.view(batch, width)[:, 0]
            .to(device=device, dtype=torch.long)
        )
        context_lens_cpu = plan_view.seq_lens.to(torch.long) - width
        context_lens = context_lens_cpu.to(device=device)
        req_slots_list = _cpu_int_list(plan_view.req_slots)
        req_slots = plan_view.req_slots.to(device=device, dtype=torch.long)
        page_table = self.target_kv_pool.page_table_gpu
        all_greedy = self._is_batch_greedy(req_slots_list)

        hidden = self.draft_model.forward_block_hidden(
            anchors,
            context_lens,
            req_slots,
            page_table,
            self.draft_kv_pool,
        )
        base_logits = self.draft_model.compute_base_logits(hidden)
        draft_probs: torch.Tensor | None = None
        if all_greedy:
            draft_tokens = self.draft_model.sample_markov_greedy(anchors, base_logits)
        else:
            temps, tks, tps, sds = self._sampling_params(req_slots)
            draft_tokens, draft_probs = self.draft_model.sample_markov_stochastic(
                anchors,
                base_logits,
                temperatures=temps,
                top_ks=tks,
                top_ps=tps,
                seeds=sds,
                offsets=context_lens,
            )
        if int(draft_tokens.shape[0]) != batch or int(draft_tokens.shape[1]) != gamma:
            raise ValueError(
                f"draft_tokens must have shape [{batch}, {gamma}], got "
                f"{tuple(draft_tokens.shape)}"
            )

        verify_ids = torch.cat(
            [anchors[:, None], draft_tokens.to(device=device, dtype=torch.long)],
            dim=1,
        )
        logits, aux_hidden = self.target_model.forward_step_with_hidden(
            plan_view,
            self.target_kv_pool,
            self.target_attention,
            self.target_kv_store,
            self.target_layer_ids,
            input_ids=verify_ids.reshape(-1),
            return_all_logits=True,
        )
        if int(logits.shape[0]) != batch * width:
            raise ValueError(
                f"target logits rows {int(logits.shape[0])} != "
                f"num_requests*verify_width {batch * width}"
            )
        target_logits = logits.reshape(batch, width, -1)
        if all_greedy:
            counts, bonus = greedy_accept(draft_tokens, target_logits)
            blocks = finalize_tokens(
                draft_tokens.tolist(),
                counts.tolist(),
                bonus.tolist(),
                remaining_new_tokens,
                self.eos_token_ids,
                ignore_eos=ignore_eos,
            )
        else:
            assert draft_probs is not None
            temps, tks, tps, sds = self._sampling_params(req_slots)
            tokens, counts = stochastic_accept_tokens_gpu(
                draft_tokens,
                draft_probs,
                target_logits,
                temperatures=temps,
                top_ks=tks,
                top_ps=tps,
                seeds=sds,
                offsets=context_lens,
            )
            blocks = finalize_emitted_tokens(
                tokens.tolist(),
                counts.tolist(),
                remaining_new_tokens,
                self.eos_token_ids,
                ignore_eos=ignore_eos,
            )

        # ponytail: eager host readback and row gather in Phase 1; overlap/device path
        # keeps acceptance and committed KV injection on GPU buffers.
        row_indices: list[int] = []
        positions: list[int] = []
        inject_slots: list[int] = []
        context_lens_list = context_lens_cpu.tolist()
        # Inject every committed target row, including stopped requests, so prefix-cache
        # reuse never observes stale draft context KV.
        for i, block in enumerate(blocks):
            n = len(block.tokens)
            if n == 0:
                continue
            row_base = i * width
            start = int(context_lens_list[i])
            if self.draft_kv_update == "last":
                row_indices.append(row_base + n - 1)
                positions.append(start + n - 1)
                inject_slots.append(int(req_slots_list[i]))
            else:
                row_indices.extend(range(row_base, row_base + n))
                positions.extend(range(start, start + n))
                inject_slots.extend([int(req_slots_list[i])] * n)
        if row_indices:
            gather = torch.tensor(
                row_indices, dtype=torch.long, device=aux_hidden.device
            )
            self.draft_model.write_context_kv(
                aux_hidden.index_select(0, gather),
                torch.tensor(positions, dtype=torch.long, device=device),
                torch.tensor(inject_slots, dtype=torch.long, device=device),
                page_table,
                self.draft_kv_pool,
            )
        return blocks

    @torch.no_grad()
    def launch_decode_device(
        self,
        plan_view: PlanView,
        *,
        initial_state: bool,
        buf_idx: int,
        total_budget: int | None = None,
        verify_mode: str | None = None,
        defer_injection: bool = False,
    ) -> DeviceStepHandle:
        """Launches draft + verify + KV injection on the current stream without host sync."""
        if buf_idx not in (0, 1):
            raise ValueError(f"buf_idx must be 0 or 1, got {buf_idx}")
        if verify_mode is not None and verify_mode not in {"cap-accept", "compact"}:
            raise ValueError(
                f"verify_mode must be 'cap-accept' or 'compact', got {verify_mode!r}"
            )
        width = self.verify_width
        gamma = width - 1
        batch = int(plan_view.num_requests)
        if int(plan_view.num_tokens) != batch * width:
            raise ValueError(
                f"plan_view.num_tokens {int(plan_view.num_tokens)} != "
                f"num_requests*verify_width {batch * width}"
            )
        req_slots_cpu = plan_view.req_slots.reshape(-1)
        if int(req_slots_cpu.shape[0]) != batch:
            raise ValueError(
                f"req_slots length {int(req_slots_cpu.shape[0])} != num_requests {batch}"
            )
        req_gens = _cpu_int_list(getattr(plan_view, "req_generations", None))
        if len(req_gens) != batch:
            raise ValueError(
                f"req_generations length {len(req_gens)} != num_requests {batch}"
            )
        req_ids = _cpu_int_list(getattr(plan_view, "req_ids", None))
        state = self.device_state
        out_tokens = state.out_tokens[buf_idx][:batch]
        out_counts = state.out_counts[buf_idx][:batch]
        if batch == 0:
            if total_budget is None:
                return DeviceStepHandle(
                    step_id=int(plan_view.step_id),
                    req_slots=[],
                    req_gens=req_gens,
                    req_ids=req_ids,
                    buf_idx=buf_idx,
                    tokens=out_tokens,
                    counts=out_counts,
                )
            return DeviceStepHandle(
                step_id=int(plan_view.step_id),
                req_slots=[],
                req_gens=req_gens,
                req_ids=req_ids,
                buf_idx=buf_idx,
                tokens=out_tokens,
                counts=out_counts,
                confidence=state.out_confidence[buf_idx][:0],
                verify_lens=state.out_verify_lens[buf_idx][:0],
                verify_rows=0,
            )

        req_dev = state.req_slots_buf[:batch]
        req_dev.copy_(req_slots_cpu, non_blocking=True)
        req_slots_list = _cpu_int_list(req_slots_cpu)
        all_greedy = self._is_batch_greedy(req_slots_list)

        if initial_state:
            seq_lens_cpu = plan_view.seq_lens.reshape(-1)
            if int(seq_lens_cpu.shape[0]) != batch:
                raise ValueError(
                    f"seq_lens length {int(seq_lens_cpu.shape[0])} != num_requests {batch}"
                )
            token_ids_cpu = plan_view.token_ids.reshape(-1)
            if int(token_ids_cpu.shape[0]) != batch * width:
                raise ValueError(
                    f"token_ids length {int(token_ids_cpu.shape[0])} != "
                    f"num_requests*verify_width {batch * width}"
                )
            state.tmp_seq[:batch].copy_(seq_lens_cpu, non_blocking=True)
            state.tmp_seq[:batch].sub_(width)
            state.tmp_tokens[: batch * width].copy_(token_ids_cpu, non_blocking=True)
            ctx_dev = state.tmp_seq[:batch]
            anchors_dev = state.tmp_tokens[: batch * width].view(batch, width)[:, 0]
            state.context_len.index_copy_(0, req_dev, ctx_dev)
            state.anchor.index_copy_(0, req_dev, anchors_dev)
            state.stopped.index_fill_(0, req_dev, 0)
        elif batch not in self._draft_backbone_graphs:
            ctx_dev = state.context_len.index_select(0, req_dev)
            anchors_dev = state.anchor.index_select(0, req_dev)

        mode = self.verify_mode if verify_mode is None else verify_mode
        has_budget = total_budget is not None
        bounded_budget = (
            batch * width
            if not has_budget
            else min(max(int(total_budget), batch), batch * width)
        )
        is_compact_sub = has_budget and mode == "compact" and bounded_budget < batch * width
        target_rows = bounded_budget if (has_budget and mode == "compact") else (batch * width)
        margin_buf = state.out_margins[buf_idx][:target_rows]
        conf_buf = state.out_confidence[buf_idx][:batch] if has_budget else None
        vl_buf = state.out_verify_lens[buf_idx][:batch] if has_budget else None

        bufs = self._graph_buffers
        if batch in self._draft_backbone_graphs:
            ctx_dev = bufs["ctx"][:batch]
            anchors_dev = bufs["anchor"][:batch]
            hidden = bufs["draft_hidden"][:batch]
            graph_mode = mode if has_budget else self.verify_mode
            vkey = (batch, target_rows, graph_mode)
            draft_probs: torch.Tensor | None = None

            whole = self._greedy_graphs.get(vkey) if all_greedy and not defer_injection else None
            if whole is None:
                self._draft_backbone_graphs[batch].replay()
            else:
                whole.replay()

            if all_greedy:
                if whole is None:
                    self._draft_greedy_tail_graphs[batch].replay()
                draft_tokens = bufs["draft_tokens"][:batch]
                if conf_buf is not None:
                    conf_buf.copy_(bufs["conf"][:batch])
                if vkey in self._verify_forward_graphs:
                    if whole is None:
                        self._verify_forward_graphs[vkey].replay()
                    if graph_mode == "cap-accept":
                        if has_budget and bounded_budget < batch * width:
                            bufs["verify_vl"][:batch].copy_(
                                allocate_verify_lens(
                                    bufs["conf"][:batch], bounded_budget, width=width
                                )
                            )
                        else:
                            bufs["verify_vl"][:batch].fill_(width)
                    if vl_buf is not None:
                        vl_buf.copy_(bufs["verify_vl"][:batch])

                    if not defer_injection:
                        if whole is None:
                            self._verify_greedy_epilogue_graphs[vkey].replay()
                        out_tokens.copy_(bufs["out_tokens"][:batch])
                        out_counts.copy_(bufs["out_counts"][:batch])
                        margin_buf.copy_(bufs["out_margins"][:target_rows])
                        return DeviceStepHandle(
                            step_id=int(plan_view.step_id),
                            req_slots=req_slots_list,
                            req_gens=req_gens,
                            req_ids=req_ids,
                            buf_idx=buf_idx,
                            tokens=out_tokens,
                            counts=out_counts,
                            confidence=conf_buf,
                            verify_lens=vl_buf,
                            verify_rows=(target_rows if has_budget else None),
                            margins=margin_buf,
                        )

                    logits = bufs["verify_logits"][:target_rows]
                    aux_hidden = bufs["verify_aux"][:target_rows]
                    qo_ptr = (
                        self.target_kv_store.metadata.qo_indptr_gpu[: batch + 1]
                        if graph_mode == "compact"
                        else None
                    )
                    self._finish_verify_eager(
                        all_greedy=True,
                        draft_tokens=draft_tokens,
                        draft_probs=None,
                        logits=logits,
                        aux_hidden=aux_hidden,
                        qo_indptr=qo_ptr,
                        vl_buf=bufs["verify_vl"][:batch],
                        is_compact_sub=(graph_mode == "compact" and target_rows < batch * width),
                        has_budget=has_budget,
                        mode=graph_mode,
                        req_dev=req_dev,
                        ctx_dev=ctx_dev,
                        out_tokens=out_tokens,
                        out_counts=out_counts,
                        margin_buf=margin_buf,
                        defer_injection=True,
                        batch=batch,
                        width=width,
                    )
                    return DeviceStepHandle(
                        step_id=int(plan_view.step_id),
                        req_slots=req_slots_list,
                        req_gens=req_gens,
                        req_ids=req_ids,
                        buf_idx=buf_idx,
                        tokens=out_tokens,
                        counts=out_counts,
                        confidence=conf_buf,
                        verify_lens=vl_buf,
                        verify_rows=(target_rows if has_budget else None),
                        margins=margin_buf,
                        aux_hidden=aux_hidden,
                        qo_indptr=(qo_ptr if has_budget and graph_mode == "compact" else None),
                    )
            else:
                temps, tks, tps, sds = self._sampling_params(req_dev)
                draft_tokens, draft_probs = self.draft_model.sample_markov_stochastic(
                    anchors_dev,
                    bufs["base_logits"][:batch],
                    temperatures=temps,
                    top_ks=tks,
                    top_ps=tps,
                    seeds=sds,
                    offsets=ctx_dev,
                )
                bufs["draft_tokens"][:batch].copy_(draft_tokens)
                if has_budget:
                    bufs["conf"][:batch].copy_(
                        self.draft_model.compute_confidence(
                            hidden, anchors_dev, bufs["draft_tokens"][:batch]
                        )
                    )
                    assert conf_buf is not None
                    conf_buf.copy_(bufs["conf"][:batch])

                if vkey in self._verify_forward_graphs:
                    self._verify_forward_graphs[vkey].replay()
                    if graph_mode == "cap-accept":
                        if has_budget and bounded_budget < batch * width:
                            bufs["verify_vl"][:batch].copy_(
                                allocate_verify_lens(
                                    bufs["conf"][:batch], bounded_budget, width=width
                                )
                            )
                        else:
                            bufs["verify_vl"][:batch].fill_(width)
                    if vl_buf is not None:
                        vl_buf.copy_(bufs["verify_vl"][:batch])
                    logits = bufs["verify_logits"][:target_rows]
                    aux_hidden = bufs["verify_aux"][:target_rows]
                    qo_ptr = (
                        self.target_kv_store.metadata.qo_indptr_gpu[: batch + 1]
                        if graph_mode == "compact" and target_rows < batch * width
                        else None
                    )
                    self._finish_verify_eager(
                        all_greedy=False,
                        draft_tokens=bufs["draft_tokens"][:batch],
                        draft_probs=draft_probs,
                        logits=logits,
                        aux_hidden=aux_hidden,
                        qo_indptr=qo_ptr,
                        vl_buf=bufs["verify_vl"][:batch],
                        is_compact_sub=(graph_mode == "compact" and target_rows < batch * width),
                        has_budget=has_budget,
                        mode=graph_mode,
                        req_dev=req_dev,
                        ctx_dev=ctx_dev,
                        out_tokens=out_tokens,
                        out_counts=out_counts,
                        margin_buf=margin_buf,
                        defer_injection=defer_injection,
                        batch=batch,
                        width=width,
                    )
                    return DeviceStepHandle(
                        step_id=int(plan_view.step_id),
                        req_slots=req_slots_list,
                        req_gens=req_gens,
                        req_ids=req_ids,
                        buf_idx=buf_idx,
                        tokens=out_tokens,
                        counts=out_counts,
                        confidence=conf_buf,
                        verify_lens=vl_buf,
                        verify_rows=(target_rows if has_budget else None),
                        margins=margin_buf,
                        aux_hidden=aux_hidden if defer_injection else None,
                        qo_indptr=(
                            qo_ptr if defer_injection and has_budget and graph_mode == "compact" else None
                        ),
                    )

            # Un-captured verify shape (e.g. non-tier FixedBudgetPlanner): fall through to eager verify.
            if vl_buf is not None:
                if bounded_budget < batch * width or mode == "cap-accept":
                    vl_buf.copy_(
                        allocate_verify_lens(
                            bufs["conf"][:batch], bounded_budget, width=width
                        )
                    )
                else:
                    vl_buf.fill_(width)
            if has_budget and mode == "compact" and not is_compact_sub:
                pass
            logits, aux_hidden, qo_indptr = self._eager_verify_forward(
                plan_view,
                anchors_dev,
                bufs["draft_tokens"][:batch],
                req_dev,
                ctx_dev,
                vl_buf,
                mode=mode,
                is_compact_sub=(has_budget and mode == "compact"),
                batch=batch,
                width=width,
                total_rows=target_rows,
            )
            self._finish_verify_eager(
                all_greedy=all_greedy,
                draft_tokens=bufs["draft_tokens"][:batch],
                draft_probs=draft_probs,
                logits=logits,
                aux_hidden=aux_hidden,
                qo_indptr=qo_indptr,
                vl_buf=vl_buf,
                is_compact_sub=(has_budget and mode == "compact"),
                has_budget=has_budget,
                mode=mode,
                req_dev=req_dev,
                ctx_dev=ctx_dev,
                out_tokens=out_tokens,
                out_counts=out_counts,
                margin_buf=margin_buf,
                defer_injection=defer_injection,
                batch=batch,
                width=width,
            )
            return DeviceStepHandle(
                step_id=int(plan_view.step_id),
                req_slots=req_slots_list,
                req_gens=req_gens,
                req_ids=req_ids,
                buf_idx=buf_idx,
                tokens=out_tokens,
                counts=out_counts,
                confidence=conf_buf,
                verify_lens=vl_buf,
                verify_rows=(target_rows if has_budget else None),
                margins=margin_buf,
                aux_hidden=aux_hidden if defer_injection else None,
                qo_indptr=(qo_indptr if defer_injection and has_budget and mode == "compact" else None),
            )

        page_table = self.target_kv_pool.page_table_gpu
        if self._draft_supports_stopped:
            hidden = self.draft_model.forward_block_hidden_device(
                anchors_dev,
                ctx_dev,
                req_dev,
                page_table,
                self.draft_kv_pool,
                stopped=state.stopped,
            )
        else:
            hidden = self.draft_model.forward_block_hidden_device(
                anchors_dev,
                ctx_dev,
                req_dev,
                page_table,
                self.draft_kv_pool,
            )
        base_logits = self.draft_model.compute_base_logits(hidden)
        draft_probs_eager: torch.Tensor | None = None
        if all_greedy:
            draft_tokens = self.draft_model.sample_markov_greedy(anchors_dev, base_logits)
        else:
            temps, tks, tps, sds = self._sampling_params(req_dev)
            draft_tokens, draft_probs_eager = self.draft_model.sample_markov_stochastic(
                anchors_dev,
                base_logits,
                temperatures=temps,
                top_ks=tks,
                top_ps=tps,
                seeds=sds,
                offsets=ctx_dev,
            )
        if int(draft_tokens.shape[0]) != batch or int(draft_tokens.shape[1]) != gamma:
            raise ValueError(
                f"draft_tokens must have shape [{batch}, {gamma}], got "
                f"{tuple(draft_tokens.shape)}"
            )

        if has_budget:
            assert conf_buf is not None and vl_buf is not None
            conf_buf.copy_(
                self.draft_model.compute_confidence(hidden, anchors_dev, draft_tokens)
            )
            vl_buf.copy_(allocate_verify_lens(conf_buf, bounded_budget, width=width))

        eager_compact = has_budget and mode == "compact"
        logits, aux_hidden, qo_indptr = self._eager_verify_forward(
            plan_view,
            anchors_dev,
            draft_tokens,
            req_dev,
            ctx_dev,
            vl_buf,
            mode=mode,
            is_compact_sub=eager_compact,
            batch=batch,
            width=width,
            total_rows=target_rows,
        )
        self._finish_verify_eager(
            all_greedy=all_greedy,
            draft_tokens=draft_tokens,
            draft_probs=draft_probs_eager,
            logits=logits,
            aux_hidden=aux_hidden,
            qo_indptr=qo_indptr,
            vl_buf=vl_buf,
            is_compact_sub=eager_compact,
            has_budget=has_budget,
            mode=mode,
            req_dev=req_dev,
            ctx_dev=ctx_dev,
            out_tokens=out_tokens,
            out_counts=out_counts,
            margin_buf=margin_buf,
            defer_injection=defer_injection,
            batch=batch,
            width=width,
        )
        return DeviceStepHandle(
            step_id=int(plan_view.step_id),
            req_slots=req_slots_list,
            req_gens=req_gens,
            req_ids=req_ids,
            buf_idx=buf_idx,
            tokens=out_tokens,
            counts=out_counts,
            confidence=conf_buf,
            verify_lens=vl_buf,
            verify_rows=(target_rows if has_budget else None),
            margins=margin_buf,
            aux_hidden=aux_hidden if defer_injection else None,
            qo_indptr=(qo_indptr if defer_injection and eager_compact else None),
        )

    @torch.no_grad()
    def decode_step_device_sync(
        self,
        plan_view: PlanView,
        remaining_new_tokens: list[int],
        ignore_eos: list[bool] | None = None,
    ) -> list[TokenBlock]:
        """Runs one dynamic-budget verify step synchronously on device buffers."""
        batch = int(plan_view.num_requests)
        if batch == 0:
            return []
        if ignore_eos is not None and len(ignore_eos) != batch:
            raise ValueError(
                f"ignore_eos length {len(ignore_eos)} != num_requests {batch}"
            )
        width = self.verify_width
        if int(plan_view.token_ids.shape[0]) != batch * width:
            raise ValueError(
                f"token_ids length {int(plan_view.token_ids.shape[0])} != "
                f"num_requests*verify_width {batch * width}"
            )
        seq_lens = plan_view.seq_lens.reshape(-1)
        if int(seq_lens.shape[0]) != batch:
            raise ValueError(
                f"seq_lens length {int(seq_lens.shape[0])} != num_requests {batch}"
            )
        budget = self.plan_budget(plan_view)
        handle = self.launch_decode_device(
            plan_view,
            initial_state=True,
            buf_idx=0,
            total_budget=budget,
            defer_injection=True,
        )
        event = None
        if handle.tokens.is_cuda:
            event = torch.cuda.Event()
            event.record()
        rows, counts = self.read_device_tokens(handle, after_event=event)
        blocks = finalize_emitted_tokens(
            rows,
            counts,
            remaining_new_tokens,
            self.eos_token_ids,
            ignore_eos=ignore_eos,
        )
        # Inject draft context KV only for CPU-finalized committed rows; EOS or
        # remaining-length truncation must not leave extra draft-KV rows visible.
        device = self.draft_kv_pool.device
        committed_counts = torch.tensor(
            [len(block.tokens) for block in blocks],
            dtype=torch.int64,
            device=device,
        )
        ctx_dev = (plan_view.seq_lens.to(torch.long) - width).to(device=device)
        req_dev = plan_view.req_slots[:batch].to(device=device, dtype=torch.long)
        assert handle.aux_hidden is not None
        last_kw = {"last_only": True} if self.draft_kv_update == "last" else {}
        if handle.qo_indptr is not None:
            self.draft_model.write_context_kv_device_packed(
                handle.aux_hidden,
                handle.qo_indptr,
                ctx_dev,
                committed_counts,
                req_dev,
                self.target_kv_pool.page_table_gpu,
                self.draft_kv_pool,
                width=width,
                **last_kw,
            )
        else:
            self.draft_model.write_context_kv_device(
                handle.aux_hidden,
                ctx_dev,
                committed_counts,
                req_dev,
                self.target_kv_pool.page_table_gpu,
                self.draft_kv_pool,
                **last_kw,
            )
        return blocks

    def read_device_tokens(
        self,
        handle: DeviceStepHandle,
        *,
        after_event: torch.cuda.Event | None = None,
    ) -> tuple[list[list[int]], list[int]]:
        """Copies a launched step's output buffers to pinned host and returns lists.

        ``after_event`` orders the copy only behind that event on a side stream, so
        later kernels already queued on the main stream do not block host readback.
        """
        batch = int(handle.tokens.shape[0])
        buf_idx = int(handle.buf_idx)
        tokens_pin = self._pinned_tokens[buf_idx][:batch]
        counts_pin = self._pinned_counts[buf_idx][:batch]
        has_dynamic = handle.confidence is not None and handle.verify_lens is not None
        has_margins = handle.margins is not None
        if has_dynamic:
            confidence_pin = self._pinned_confidence[buf_idx][:batch]
            verify_lens_pin = self._pinned_verify_lens[buf_idx][:batch]
        else:
            confidence_pin = None
            verify_lens_pin = None
        if has_margins:
            margin_count = int(handle.margins.numel())
            margins_pin = self._pinned_margins[buf_idx][:margin_count]
        else:
            margins_pin = None
        if self._copy_stream is not None:
            copy_stream = self._copy_stream
            if after_event is not None:
                copy_stream.wait_event(after_event)
            else:
                copy_stream.wait_stream(
                    torch.cuda.current_stream(handle.tokens.device)
                )
            with torch.cuda.stream(copy_stream):
                tokens_pin.copy_(handle.tokens, non_blocking=True)
                counts_pin.copy_(handle.counts, non_blocking=True)
                if confidence_pin is not None and verify_lens_pin is not None:
                    confidence_pin.copy_(handle.confidence, non_blocking=True)
                    verify_lens_pin.copy_(handle.verify_lens, non_blocking=True)
                if margins_pin is not None and handle.margins is not None:
                    margins_pin.copy_(handle.margins, non_blocking=True)
            done = self._copy_done_events[buf_idx]
            done.record(copy_stream)
            done.synchronize()
        else:
            tokens_pin.copy_(handle.tokens)
            counts_pin.copy_(handle.counts)
            if confidence_pin is not None and verify_lens_pin is not None:
                confidence_pin.copy_(handle.confidence)
                verify_lens_pin.copy_(handle.verify_lens)
            if margins_pin is not None and handle.margins is not None:
                margins_pin.copy_(handle.margins)
        rows = [[int(t) for t in row] for row in tokens_pin.tolist()]
        counts = [int(c) for c in counts_pin.tolist()]
        self.last_counts = counts
        if has_margins:
            assert margins_pin is not None
            margins_host = [float(v) for v in margins_pin.tolist()]
            self.last_verify_margins = margins_host
            self.last_verify_margin_min = (
                min(margins_host) if margins_host else None
            )
        else:
            self.last_verify_margins = []
            self.last_verify_margin_min = None
        if has_dynamic:
            assert confidence_pin is not None
            assert verify_lens_pin is not None
            confidence_rows = [
                [float(v) for v in row] for row in confidence_pin.tolist()
            ]
            verify_lens_host = [int(v) for v in verify_lens_pin.tolist()]
            self.update_history(
                handle.req_slots, handle.req_gens, confidence_rows
            )
            self.last_verify_lens = verify_lens_host
            if handle.verify_rows is not None:
                self.last_total_verify_rows = int(handle.verify_rows)
            else:
                self.last_total_verify_rows = sum(verify_lens_host)
        elif batch > 0:
            self.last_verify_lens = [self.verify_width] * batch
            self.last_total_verify_rows = batch * self.verify_width
        else:
            self.last_verify_lens = []
            self.last_total_verify_rows = 0
        return rows, counts

    def can_run_persistent_burst(self, plan_view: PlanView) -> bool:
        """Returns True if the persistent WHILE+SWITCH graph can execute this Decode batch."""
        batch = int(plan_view.num_requests)
        if (
            batch <= 0
            or batch not in self._persistent_graphs
            or self._mapped_ring is None
        ):
            return False
        req_slots_list = _cpu_int_list(plan_view.req_slots.reshape(-1))
        return self._is_batch_greedy(req_slots_list)

    @torch.no_grad()
    def launch_persistent_burst(
        self,
        plan_view: PlanView,
        reserved_lens: Sequence[int],
        *,
        max_steps: int,
        on_step_tokens: Callable[[int, dict[str, Any]], None] | None = None,
    ) -> tuple[list[list[int]], list[int], list[dict[str, Any]]]:
        """Executes up to ``max_steps`` DSpark decode iterations via one WHILE+SWITCH graph."""
        batch = int(plan_view.num_requests)
        if batch <= 0 or batch not in self._persistent_graphs or self._mapped_ring is None:
            raise ValueError(f"Persistent graph unavailable for batch={batch}")
        width = self.verify_width
        if int(plan_view.num_tokens) != batch * width:
            raise ValueError(
                f"plan_view.num_tokens {int(plan_view.num_tokens)} != batch*width {batch * width}"
            )
        if len(reserved_lens) != batch:
            raise ValueError(
                f"reserved_lens length {len(reserved_lens)} != batch {batch}"
            )
        req_slots_cpu = plan_view.req_slots.reshape(-1)
        req_slots_list = _cpu_int_list(req_slots_cpu)
        if not self._is_batch_greedy(req_slots_list):
            raise RuntimeError("Persistent burst currently supports greedy decoding only")

        state = self.device_state
        req_dev = state.req_slots_buf[:batch]
        req_dev.copy_(req_slots_cpu, non_blocking=True)
        state.tmp_seq[:batch].copy_(plan_view.seq_lens.reshape(-1), non_blocking=True)
        state.tmp_seq[:batch].sub_(width)
        state.tmp_tokens[: batch * width].copy_(
            plan_view.token_ids.reshape(-1), non_blocking=True
        )
        ctx_dev = state.tmp_seq[:batch]
        anchors_dev = state.tmp_tokens[: batch * width].view(batch, width)[:, 0]
        state.context_len.index_copy_(0, req_dev, ctx_dev)
        state.anchor.index_copy_(0, req_dev, anchors_dev)
        state.stopped.index_fill_(0, req_dev, 0)

        ring = self._mapped_ring
        ring.reset()
        run_steps = min(max(1, int(max_steps)), int(ring.max_steps))
        ctrl = self._persistent_ctrl[batch]
        ctrl["step_idx"].zero_()
        ctrl["max_steps"].fill_(run_steps)
        ctrl["alloc_tokens"].copy_(
            torch.tensor([int(x) for x in reserved_lens], dtype=torch.int64)
        )

        pgraph = self._persistent_graphs[batch]
        stream = torch.cuda.current_stream(device=self.draft_kv_pool.device)
        pgraph.launch(stream=stream)
        done_event = torch.cuda.Event()
        done_event.record(stream)

        accum_tokens: list[list[int]] = [[] for _ in range(batch)]
        step_infos: list[dict[str, Any]] = []
        consumed = 0
        while True:
            done_n = min(ring.gpu_done_step, run_steps)
            while consumed < done_n:
                info = ring.read_step(consumed, batch)
                rows_s = info["tokens_by_req"]
                for b in range(batch):
                    accum_tokens[b].extend(rows_s[b])
                step_infos.append(info)
                if on_step_tokens is not None:
                    on_step_tokens(consumed, info)
                consumed += 1
            if done_event.query():
                break
            time.sleep(0.0002)
        done_event.synchronize()

        done_n = min(ring.gpu_done_step, run_steps)
        while consumed < done_n:
            info = ring.read_step(consumed, batch)
            rows_s = info["tokens_by_req"]
            for b in range(batch):
                accum_tokens[b].extend(rows_s[b])
            step_infos.append(info)
            if on_step_tokens is not None:
                on_step_tokens(consumed, info)
            consumed += 1

        self.last_burst_step_infos = step_infos
        counts = [len(toks) for toks in accum_tokens]
        self.last_counts = counts
        self.last_verify_lens = (
            list(step_infos[-1]["verify_lens"]) if step_infos else []
        )
        self.last_total_verify_rows = sum(int(info["verify_rows"]) for info in step_infos)
        margins = [float(info["min_margin"]) for info in step_infos]
        self.last_verify_margins = margins
        self.last_verify_margin_min = min(margins) if margins else None
        return accum_tokens, counts, step_infos
