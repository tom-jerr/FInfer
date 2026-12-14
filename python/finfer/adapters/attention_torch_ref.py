"""Pure PyTorch reference PagedAttention adapter (precision oracle & fallback)."""

from __future__ import annotations

import math

import torch

from finfer.runtime.kv_pool import KVPool
from finfer.runtime.plan_ring import PlanView


class TorchRefAttentionAdapter:
    """Reference PyTorch causal GQA PagedAttention reading directly from ``KVPool``."""

    supported_page_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)

    def __init__(self) -> None:
        self._num_requests: int = 0
        self._req_slots: list[int] = []
        self._q_lens: list[int] = []
        self._seq_lens: list[int] = []

    def prepare(self, plan_view: PlanView, kv_pool: KVPool) -> None:
        del kv_pool  # Reads page_table_gpu per layer in forward.
        n = int(plan_view.num_requests)
        self._num_requests = n
        self._req_slots = plan_view.req_slots.tolist() if n > 0 else []
        self._q_lens = plan_view.q_lens.tolist() if n > 0 else []
        self._seq_lens = plan_view.seq_lens.tolist() if n > 0 else []

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_pool: KVPool,
        layer_idx: int,
        out: torch.Tensor,
    ) -> torch.Tensor:
        del k, v  # Attention attends over full paged KV state stored in kv_pool.
        if self._num_requests == 0:
            return out

        layer_kv = kv_pool.layer_kv(layer_idx)
        page_size = kv_pool.page_size
        num_qo_heads = q.shape[1]
        num_kv_heads = kv_pool.num_kv_heads
        head_dim = kv_pool.head_dim
        if num_qo_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_qo_heads ({num_qo_heads}) must be a multiple of num_kv_heads ({num_kv_heads})"
            )
        gqa_group = num_qo_heads // num_kv_heads
        scale = 1.0 / math.sqrt(head_dim)

        q_offset = 0
        for req_idx in range(self._num_requests):
            slot = self._req_slots[req_idx]
            q_len = self._q_lens[req_idx]
            kv_len = self._seq_lens[req_idx]
            if q_len == 0:
                continue

            num_pages = (kv_len + page_size - 1) // page_size
            page_ids = kv_pool.page_table_gpu[slot, :num_pages].to(torch.int64)
            kv_pages = layer_kv.index_select(0, page_ids)
            k_seq = kv_pages[:, 0].reshape(num_pages * page_size, num_kv_heads, head_dim)[
                :kv_len
            ]
            v_seq = kv_pages[:, 1].reshape(num_pages * page_size, num_kv_heads, head_dim)[
                :kv_len
            ]

            if gqa_group != 1:
                k_seq = k_seq.repeat_interleave(gqa_group, dim=1)
                v_seq = v_seq.repeat_interleave(gqa_group, dim=1)

            q_req = q[q_offset : q_offset + q_len]
            scores = (
                torch.einsum("qhd,khd->hqk", q_req.float(), k_seq.float()) * scale
            )

            q_start = kv_len - q_len
            q_pos = torch.arange(q_start, kv_len, device=q.device)[:, None]
            k_pos = torch.arange(kv_len, device=q.device)[None, :]
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))

            probs = torch.softmax(scores, dim=-1)
            out_req = torch.einsum("hqk,khd->qhd", probs, v_seq.float()).to(out.dtype)
            out[q_offset : q_offset + q_len].copy_(out_req)
            q_offset += q_len

        return out


TorchRefAttention = TorchRefAttentionAdapter
