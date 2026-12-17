"""DSpark speculative runner helpers and decode-step acceptance logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import torch

if TYPE_CHECKING:
    from finfer.runtime.plan_ring import PlanView


class DSparkBudgetPlanner:
    """CPU batch budget planner from per-request historical confidence."""

    def __init__(
        self,
        *,
        gamma: int,
        width: int | None = None,
        cost_table: Sequence[float] | None = None,
        default_verify_len: int | None = None,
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

    @property
    def _flat(self) -> bool:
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
        low = max(1, batch)
        high = batch * self.width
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
    device = confidence.device
    conf = confidence.float()
    k = torch.zeros(batch, dtype=torch.long, device=device)
    for _ in range(remaining):
        idx = k.clamp(max=gamma - 1).unsqueeze(1)
        next_conf = conf.gather(1, idx).squeeze(1)
        next_conf = next_conf.masked_fill(k >= gamma, float("-inf"))
        best = torch.argmax(next_conf)
        k = k + torch.nn.functional.one_hot(best, num_classes=batch).to(k.dtype)
    return (k + 1).to(torch.int32)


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
    ) -> None:
        if verify_mode not in {"cap-accept", "compact"}:
            raise ValueError(
                f"verify_mode must be 'cap-accept' or 'compact', got {verify_mode!r}"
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
        )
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
    def inject_prefill(self, plan_view: PlanView, aux_hidden: torch.Tensor) -> None:
        """Projects target aux hidden rows of a prefill chunk into draft context KV."""
        self.reset_history(plan_view)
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
        req_slots = plan_view.req_slots.to(device=device, dtype=torch.long)
        page_table = self.target_kv_pool.page_table_gpu

        hidden = self.draft_model.forward_block_hidden(
            anchors,
            context_lens,
            req_slots,
            page_table,
            self.draft_kv_pool,
        )
        base_logits = self.draft_model.compute_base_logits(hidden)
        draft_tokens = self.draft_model.sample_markov_greedy(anchors, base_logits)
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
        counts, bonus = greedy_accept(draft_tokens, target_logits)
        blocks = finalize_tokens(
            draft_tokens.tolist(),
            counts.tolist(),
            bonus.tolist(),
            remaining_new_tokens,
            self.eos_token_ids,
            ignore_eos=ignore_eos,
        )

        # ponytail: eager host readback and row gather in Phase 1; Phase 2 keeps
        # acceptance and committed KV injection on GPU buffers.
        row_indices: list[int] = []
        positions: list[int] = []
        inject_slots: list[int] = []
        context_lens_list = context_lens_cpu.tolist()
        req_slots_list = plan_view.req_slots.tolist()
        # Inject every committed target row, including stopped requests, so prefix-cache
        # reuse never observes stale draft context KV.
        for i, block in enumerate(blocks):
            n = len(block.tokens)
            if n == 0:
                continue
            row_base = i * width
            row_indices.extend(range(row_base, row_base + n))
            start = int(context_lens_list[i])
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
        """Launches draft + verify + KV injection on the current stream without host sync.

        ``defer_injection`` skips draft-KV injection and device-state advance so the
        synchronous path can inject only CPU-finalized committed rows (the next
        sync launch reinitializes device state from the plan).
        """
        # ponytail: eager device launch; Phase 4 graph buckets can wrap this once metadata is
        # graph-safe (Phase 3 dynamic verify_lens stays GPU-generated).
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
        else:
            ctx_dev = state.context_len.index_select(0, req_dev)
            anchors_dev = state.anchor.index_select(0, req_dev)

        page_table = self.target_kv_pool.page_table_gpu
        hidden = self.draft_model.forward_block_hidden_device(
            anchors_dev,
            ctx_dev,
            req_dev,
            page_table,
            self.draft_kv_pool,
        )
        base_logits = self.draft_model.compute_base_logits(hidden)
        draft_tokens = self.draft_model.sample_markov_greedy(anchors_dev, base_logits)
        if int(draft_tokens.shape[0]) != batch or int(draft_tokens.shape[1]) != gamma:
            raise ValueError(
                f"draft_tokens must have shape [{batch}, {gamma}], got "
                f"{tuple(draft_tokens.shape)}"
            )

        if total_budget is None:
            verify_ids = torch.cat(
                [anchors_dev[:, None], draft_tokens.to(device=hidden.device, dtype=torch.long)],
                dim=1,
            ).reshape(-1)
            kv_prepare = getattr(self.target_kv_store, "prepare_verify_device", None)
            if kv_prepare is None:
                raise ValueError(
                    "target_kv_store does not support prepare_verify_device"
                )
            kv_prepare(plan_view, self.target_kv_pool, ctx_dev, q_len=width)
            attn_prepare = getattr(self.target_attention, "prepare_verify_device", None)
            if attn_prepare is None:
                raise ValueError(
                    "DSpark overlap requires attention adapter with device metadata support"
                )
            attn_prepare(batch, max_q_len=width)
            logits, aux_hidden = self.target_model.forward_step_with_hidden(
                plan_view,
                self.target_kv_pool,
                self.target_attention,
                self.target_kv_store,
                self.target_layer_ids,
                input_ids=verify_ids,
                return_all_logits=True,
            )
            if int(logits.shape[0]) != batch * width:
                raise ValueError(
                    f"target logits rows {int(logits.shape[0])} != "
                    f"num_requests*verify_width {batch * width}"
                )
            target_logits = logits.reshape(batch, width, -1)
            tokens, counts = greedy_accept_tokens_gpu(draft_tokens, target_logits)
            out_tokens.copy_(tokens)
            out_counts.copy_(counts)
            margins = verify_logit_margins(logits)
            margin_buf = state.out_margins[buf_idx][: int(margins.shape[0])]
            margin_buf.copy_(margins)
            if not defer_injection:
                self.draft_model.write_context_kv_device(
                    aux_hidden,
                    ctx_dev,
                    counts,
                    req_dev,
                    page_table,
                    self.draft_kv_pool,
                )
                counts_long = counts.to(torch.int64)
                state.context_len.index_add_(0, req_dev, counts_long)
                row_idx = torch.arange(batch, device=state.context_len.device)
                new_anchors = tokens[row_idx, counts_long - 1]
                state.anchor.index_copy_(0, req_dev, new_anchors)

            return DeviceStepHandle(
                step_id=int(plan_view.step_id),
                req_slots=_cpu_int_list(req_slots_cpu),
                req_gens=req_gens,
                req_ids=req_ids,
                buf_idx=buf_idx,
                tokens=out_tokens,
                counts=out_counts,
                margins=margin_buf,
                aux_hidden=aux_hidden if defer_injection else None,
            )

        mode = self.verify_mode if verify_mode is None else verify_mode
        budget = int(total_budget)
        bounded_budget = min(max(budget, batch), batch * width)
        confidence_gpu = self.draft_model.compute_confidence(
            hidden, anchors_dev, draft_tokens
        )
        verify_lens = allocate_verify_lens(
            confidence_gpu, bounded_budget, width=width
        )
        conf_buf = state.out_confidence[buf_idx][:batch]
        vl_buf = state.out_verify_lens[buf_idx][:batch]
        conf_buf.copy_(confidence_gpu)
        vl_buf.copy_(verify_lens)
        device = hidden.device
        attn_prepare = getattr(self.target_attention, "prepare_verify_device", None)
        if attn_prepare is None:
            raise ValueError(
                "DSpark overlap requires attention adapter with device metadata support"
            )
        if mode == "compact":
            total_rows = bounded_budget
            qo_indptr = torch.zeros(batch + 1, dtype=torch.int32, device=device)
            qo_indptr[1:].copy_(torch.cumsum(vl_buf, dim=0, dtype=torch.int32))
            draft_long = draft_tokens.to(device=device, dtype=torch.long)
            anchors_long = anchors_dev.to(device=device, dtype=torch.long)
            verify_ids_grid = torch.cat(
                [anchors_long[:, None], draft_long], dim=1
            )
            cols = torch.arange(
                width, dtype=torch.long, device=device
            )[None, :]
            valid = cols < vl_buf.to(torch.long)[:, None]
            dest_grid = qo_indptr[:batch].to(torch.long)[:, None] + cols
            packed_tokens = torch.zeros(
                total_rows + 1, dtype=torch.long, device=device
            )
            dest = torch.where(
                valid,
                dest_grid,
                torch.full_like(dest_grid, total_rows),
            )
            packed_tokens.index_copy_(
                0, dest.reshape(-1), verify_ids_grid.reshape(-1)
            )
            kv_prepare_packed = getattr(
                self.target_kv_store, "prepare_verify_device_packed", None
            )
            if kv_prepare_packed is None:
                raise ValueError(
                    "target_kv_store does not support prepare_verify_device_packed"
                )
            kv_prepare_packed(
                plan_view, self.target_kv_pool, ctx_dev, vl_buf, total_rows
            )
            attn_prepare(batch, max_q_len=width)
            logits, aux_hidden = self.target_model.forward_step_with_hidden(
                plan_view,
                self.target_kv_pool,
                self.target_attention,
                self.target_kv_store,
                self.target_layer_ids,
                input_ids=packed_tokens[:total_rows],
                return_all_logits=True,
            )
            if int(logits.shape[0]) != total_rows:
                raise ValueError(
                    f"target logits rows {int(logits.shape[0])} != "
                    f"compact total_rows {total_rows}"
                )
            if int(aux_hidden.shape[0]) != total_rows:
                raise ValueError(
                    f"target aux rows {int(aux_hidden.shape[0])} != "
                    f"compact total_rows {total_rows}"
                )
            tokens, counts = greedy_accept_tokens_packed_gpu(
                draft_tokens, logits, qo_indptr, vl_buf
            )
            out_tokens.copy_(tokens)
            out_counts.copy_(counts)
            margins = verify_logit_margins(logits)
            margin_buf = state.out_margins[buf_idx][: int(margins.shape[0])]
            margin_buf.copy_(margins)
            if not defer_injection:
                self.draft_model.write_context_kv_device_packed(
                    aux_hidden,
                    qo_indptr,
                    ctx_dev,
                    counts,
                    req_dev,
                    page_table,
                    self.draft_kv_pool,
                    width=width,
                )
            verify_rows = total_rows
        else:
            verify_ids = torch.cat(
                [
                    anchors_dev[:, None],
                    draft_tokens.to(device=device, dtype=torch.long),
                ],
                dim=1,
            ).reshape(-1)
            kv_prepare = getattr(self.target_kv_store, "prepare_verify_device", None)
            if kv_prepare is None:
                raise ValueError(
                    "target_kv_store does not support prepare_verify_device"
                )
            kv_prepare(plan_view, self.target_kv_pool, ctx_dev, q_len=width)
            attn_prepare(batch, max_q_len=width)
            logits, aux_hidden = self.target_model.forward_step_with_hidden(
                plan_view,
                self.target_kv_pool,
                self.target_attention,
                self.target_kv_store,
                self.target_layer_ids,
                input_ids=verify_ids,
                return_all_logits=True,
            )
            if int(logits.shape[0]) != batch * width:
                raise ValueError(
                    f"target logits rows {int(logits.shape[0])} != "
                    f"num_requests*verify_width {batch * width}"
                )
            if int(aux_hidden.shape[0]) != batch * width:
                raise ValueError(
                    f"target aux rows {int(aux_hidden.shape[0])} != "
                    f"num_requests*verify_width {batch * width}"
                )
            target_logits = logits.reshape(batch, width, -1)
            tokens, counts = greedy_accept_tokens_capped_gpu(
                draft_tokens, target_logits, vl_buf
            )
            out_tokens.copy_(tokens)
            out_counts.copy_(counts)
            margins = verify_logit_margins(logits)
            margin_buf = state.out_margins[buf_idx][: int(margins.shape[0])]
            margin_buf.copy_(margins)
            if not defer_injection:
                self.draft_model.write_context_kv_device(
                    aux_hidden,
                    ctx_dev,
                    counts,
                    req_dev,
                    page_table,
                    self.draft_kv_pool,
                )
            verify_rows = batch * width

        if not defer_injection:
            counts_long = counts.to(torch.int64)
            state.context_len.index_add_(0, req_dev, counts_long)
            row_idx = torch.arange(batch, device=state.context_len.device)
            new_anchors = tokens[row_idx, counts_long - 1]
            state.anchor.index_copy_(0, req_dev, new_anchors)
        return DeviceStepHandle(
            step_id=int(plan_view.step_id),
            req_slots=_cpu_int_list(req_slots_cpu),
            req_gens=req_gens,
            req_ids=req_ids,
            buf_idx=buf_idx,
            tokens=out_tokens,
            counts=out_counts,
            confidence=conf_buf,
            verify_lens=vl_buf,
            verify_rows=verify_rows,
            margins=margin_buf,
            aux_hidden=aux_hidden if defer_injection else None,
            qo_indptr=(
                qo_indptr if defer_injection and mode == "compact" else None
            ),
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
            )
        else:
            self.draft_model.write_context_kv_device(
                handle.aux_hidden,
                ctx_dev,
                committed_counts,
                req_dev,
                self.target_kv_pool.page_table_gpu,
                self.draft_kv_pool,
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
