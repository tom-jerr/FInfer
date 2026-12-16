"""DSpark speculative runner helpers and decode-step acceptance logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from finfer.runtime.plan_ring import PlanView


@dataclass
class TokenBlock:
    tokens: list[int]
    stop: bool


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
        stop = False
        if len(emitted) > remaining:
            emitted = emitted[:remaining]
            stop = True
        if not ignore_flags[i]:
            for j, tok in enumerate(emitted):
                if tok in eos_token_ids:
                    emitted = emitted[: j + 1]
                    stop = True
                    break
        blocks.append(TokenBlock(tokens=emitted, stop=stop))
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
    ) -> None:
        self.target_model = target_model
        self.draft_model = draft_model
        self.target_kv_pool = target_kv_pool
        self.draft_kv_pool = draft_kv_pool
        self.target_attention = target_attention
        self.target_kv_store = target_kv_store
        self.eos_token_ids = frozenset(int(t) for t in eos_token_ids)

    @property
    def verify_width(self) -> int:
        return int(self.draft_model.verify_width)

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return tuple(self.draft_model.target_layer_ids)

    @torch.no_grad()
    def inject_prefill(self, plan_view: PlanView, aux_hidden: torch.Tensor) -> None:
        """Projects target aux hidden rows of a prefill chunk into draft context KV."""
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
