"""Thin KVStoreAdapter wrapping page-table deltas, FlashInfer RoPE, and paged KV append."""

from __future__ import annotations

import flashinfer
import torch

from finfer.adapters.base import PagedMetadataWorkspace
from finfer.runtime.kv_pool import KVPool
from finfer.runtime.plan_ring import PlanView
from finfer.specs import canonical_device


class KVStoreAdapter:
    """Applies incremental Rust page deltas and appends RoPE-rotated KV to ``KVPool``."""

    def __init__(
        self,
        rope_theta: float = 1_000_000.0,
        rope_scale: float = 1.0,
        rotary_dim: int | None = None,
        interleave: bool = False,
        max_batch: int = 64,
        max_tokens: int = 8192,
        max_pages_per_req: int = 512,
        device: str | torch.device = "cuda",
    ) -> None:
        self.rope_theta = float(rope_theta)
        self.rope_scale = float(rope_scale)
        self.rotary_dim = rotary_dim
        self.interleave = bool(interleave)
        self._meta = PagedMetadataWorkspace(
            max_batch=max_batch,
            max_pages=max_batch * max_pages_per_req,
            max_tokens=max_tokens,
            device=canonical_device(device),
        )

    def apply_page_deltas(self, plan_view: PlanView, kv_pool: KVPool) -> None:
        """Updates ``kv_pool.page_table_gpu`` only when ``num_page_updates > 0``."""
        n = int(plan_view.num_page_updates)
        if n == 0:
            # Review Focus #4: 15/16 decode steps skip with zero kernel launches or H2D copies.
            return
        if n > kv_pool.delta_req_slots_gpu.numel():
            raise ValueError(
                f"num_page_updates {n} exceeds KVPool delta buffer capacity {kv_pool.delta_req_slots_gpu.numel()}"
            )

        req_slots = kv_pool.delta_req_slots_gpu[:n]
        logical_pages = kv_pool.delta_logical_pages_gpu[:n]
        physical_pages = kv_pool.delta_physical_pages_gpu[:n]
        linear_idx = kv_pool.delta_linear_idx_gpu[:n]

        req_slots.copy_(plan_view.page_delta_req_slots, non_blocking=True)
        logical_pages.copy_(plan_view.page_delta_logical_pages, non_blocking=True)
        physical_pages.copy_(plan_view.page_delta_physical_pages, non_blocking=True)

        linear_idx.copy_(req_slots)
        linear_idx.mul_(kv_pool.max_pages_per_req)
        linear_idx.add_(logical_pages)
        kv_pool.page_table_gpu.view(-1).scatter_(0, linear_idx, physical_pages)

    def append_kv(
        self,
        q: torch.Tensor | None,
        k: torch.Tensor,
        v: torch.Tensor,
        plan_view: PlanView,
        kv_pool: KVPool,
        layer_idx: int,
        *,
        apply_rope: bool = True,
    ) -> None:
        """Applies in-place RoPE to ``(q, k)`` and appends ``(k, v)`` into ``kv_pool``."""
        batch_size = int(plan_view.num_requests)
        nnz = int(plan_view.num_tokens)
        if batch_size == 0 or nnz == 0:
            return

        _, total_pages, _ = self._meta.prepare_kv_metadata(
            plan_view,
            kv_pool,
            pad_to_batch=None,
            include_qo=True,
            copy_kv_meta_to_gpu=True,
        )

        qo_indptr_d = self._meta.qo_indptr_gpu[: batch_size + 1]
        seq_lens_d = self._meta.seq_lens_gpu[:batch_size]
        batch_indices_d = self._meta.tok_batch_idx_gpu[:nnz]
        positions_d = self._meta.tok_pos_gpu[:nnz]

        flashinfer.page.get_batch_indices_positions(
            qo_indptr_d,
            seq_lens_d,
            nnz,
            batch_indices=batch_indices_d,
            positions=positions_d,
        )

        if apply_rope:
            if q is None:
                raise ValueError("q must not be None when apply_rope=True")
            flashinfer.rope.apply_rope_pos_ids_inplace(
                q,
                k,
                positions_d,
                rotary_dim=self.rotary_dim,
                interleave=self.interleave,
                rope_scale=self.rope_scale,
                rope_theta=self.rope_theta,
            )

        flashinfer.page.append_paged_kv_cache(
            k if k.is_contiguous() else k.contiguous(),
            v if v.is_contiguous() else v.contiguous(),
            batch_indices_d,
            positions_d,
            kv_pool.layer_kv(layer_idx),
            self._meta.kv_indices_gpu[:total_pages],
            self._meta.kv_indptr_gpu[: batch_size + 1],
            self._meta.kv_last_page_len_gpu[:batch_size],
            kv_layout="NHD",
        )
