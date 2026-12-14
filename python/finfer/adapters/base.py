"""Adapter protocols and shared zero-sync paged metadata workspace."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import flashinfer
import torch

from finfer.runtime.kv_pool import KVPool
from finfer.runtime.plan_ring import PlanView
from finfer.specs import canonical_device


@runtime_checkable
class AttentionAdapter(Protocol):
    """Protocol for pluggable attention execution backends."""

    supported_page_sizes: tuple[int, ...]

    def prepare(self, plan_view: PlanView, kv_pool: KVPool) -> None: ...

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_pool: KVPool,
        layer_idx: int,
        out: torch.Tensor,
    ) -> torch.Tensor: ...


@runtime_checkable
class KVStoreAdapterProtocol(Protocol):
    """Protocol for page-table delta updates, RoPE, and KV cache append."""

    def apply_page_deltas(self, plan_view: PlanView, kv_pool: KVPool) -> None: ...

    def append_kv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        plan_view: PlanView,
        kv_pool: KVPool,
        layer_idx: int,
    ) -> None: ...


@runtime_checkable
class NormAdapterProtocol(Protocol):
    """Protocol for RMSNorm and fused residual-add RMSNorm."""

    def rmsnorm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-6,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    def fused_add_rmsnorm(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


@runtime_checkable
class LinearAdapter(Protocol):
    """Protocol for dense linear layers wrap-compatible with ParallelStrategy."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor: ...


@runtime_checkable
class SamplerAdapterProtocol(Protocol):
    """Protocol for deterministic and stochastic token sampling."""

    def sample(
        self,
        logits: torch.Tensor,
        seeds: torch.Tensor,
        seq_lens: torch.Tensor,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> torch.Tensor: ...


_PIN_SLOTS: int = 4


class PagedMetadataWorkspace:
    """Pre-allocated host-pinned ring and static GPU buffers for zero-sync metadata prep.

    Uses a ``_PIN_SLOTS``-entry pinned host ring guarded by per-slot ``torch.cuda.Event``
    so asynchronous ``non_blocking=True`` H2D copies never race with CPU host writes
    across consecutive steps.
    """

    def __init__(
        self,
        max_batch: int,
        max_pages: int,
        max_tokens: int,
        device: str | torch.device,
        *,
        allow_grow: bool = True,
    ) -> None:
        self.max_batch = 0
        self.max_pages = 0
        self.max_tokens = 0
        self.device = canonical_device(device)
        self.allow_grow = bool(allow_grow)
        self._pin_cursor = 0
        self._copy_events: list[torch.cuda.Event] = []
        self._alloc_capacity(max_batch, max_pages, max_tokens, self.device)

    def ensure_capacity(
        self,
        max_batch: int,
        max_pages: int,
        max_tokens: int,
        device: str | torch.device,
    ) -> None:
        """Validates or grows static host-pinned ring + GPU scratch buffers."""
        dev = canonical_device(device)
        if (
            self.max_batch >= max_batch
            and self.max_pages >= max_pages
            and self.max_tokens >= max_tokens
            and self.device == dev
        ):
            return
        if not self.allow_grow:
            raise ValueError(
                f"requested capacity (max_batch={max_batch}, max_pages={max_pages}, "
                f"max_tokens={max_tokens}, device={dev}) exceeds fixed workspace "
                f"(max_batch={self.max_batch}, max_pages={self.max_pages}, "
                f"max_tokens={self.max_tokens}, device={self.device})"
            )
        self._alloc_capacity(max_batch, max_pages, max_tokens, dev)

    def _alloc_capacity(
        self,
        max_batch: int,
        max_pages: int,
        max_tokens: int,
        dev: torch.device,
    ) -> None:
        """Allocates static host-pinned ring + GPU scratch buffers."""
        for ev in self._copy_events:
            ev.synchronize()

        self.max_batch = max(self.max_batch, int(max_batch))
        self.max_pages = max(self.max_pages, int(max_pages))
        self.max_tokens = max(self.max_tokens, int(max_tokens))
        self.device = dev

        if dev.type == "cuda" and not self._copy_events:
            with torch.cuda.device(dev):
                self._copy_events = [torch.cuda.Event() for _ in range(_PIN_SLOTS)]

        # 4-slot host-pinned ring (CPU never overwrites a slot whose H2D DMA is still active).
        self.qo_indptr_h = torch.zeros(
            (_PIN_SLOTS, self.max_batch + 1), dtype=torch.int32, pin_memory=True
        )
        self.kv_indptr_h = torch.zeros(
            (_PIN_SLOTS, self.max_batch + 1), dtype=torch.int32, pin_memory=True
        )
        self.kv_last_page_len_h = torch.zeros(
            (_PIN_SLOTS, self.max_batch), dtype=torch.int32, pin_memory=True
        )
        self.pages_per_req_h = torch.zeros(
            (_PIN_SLOTS, self.max_batch), dtype=torch.int32, pin_memory=True
        )
        self.seq_lens_h = torch.zeros(
            (_PIN_SLOTS, self.max_batch), dtype=torch.int32, pin_memory=True
        )
        self.req_slots_h = torch.zeros(
            (_PIN_SLOTS, self.max_batch), dtype=torch.int32, pin_memory=True
        )

        # Static GPU buffers
        self.qo_indptr_gpu = torch.zeros(
            self.max_batch + 1, dtype=torch.int32, device=dev
        )
        self.kv_indptr_gpu = torch.zeros(
            self.max_batch + 1, dtype=torch.int32, device=dev
        )
        self.kv_last_page_len_gpu = torch.zeros(
            self.max_batch, dtype=torch.int32, device=dev
        )
        self.pages_per_req_gpu = torch.zeros(
            self.max_batch, dtype=torch.int32, device=dev
        )
        self.seq_lens_gpu = torch.zeros(
            self.max_batch, dtype=torch.int32, device=dev
        )
        self.req_slots_gpu = torch.zeros(
            self.max_batch, dtype=torch.int32, device=dev
        )
        self.kv_indices_gpu = torch.zeros(
            self.max_pages, dtype=torch.int32, device=dev
        )
        self.page_batch_idx_gpu = torch.zeros(
            self.max_pages, dtype=torch.int32, device=dev
        )
        self.page_pos_gpu = torch.zeros(
            self.max_pages, dtype=torch.int32, device=dev
        )
        self.page_batch_idx_i64_gpu = torch.zeros(
            self.max_pages, dtype=torch.int64, device=dev
        )
        self.page_req_slots_gpu = torch.zeros(
            self.max_pages, dtype=torch.int32, device=dev
        )
        self.page_linear_idx_gpu = torch.zeros(
            self.max_pages, dtype=torch.int64, device=dev
        )
        self.tok_batch_idx_gpu = torch.zeros(
            self.max_tokens, dtype=torch.int32, device=dev
        )
        self.decode_tok_batch_idx_gpu = torch.arange(
            0, self.max_batch, dtype=torch.int32, device=dev
        )
        self.tok_pos_gpu = torch.zeros(
            self.max_tokens, dtype=torch.int32, device=dev
        )

    def record_slot(self, pin_slot: int) -> None:
        """Records completion of all queued H2D copies reading ``pin_slot``."""
        if self._copy_events:
            self._copy_events[pin_slot].record()

    def prepare_kv_metadata(
        self,
        plan_view: PlanView,
        kv_pool: KVPool,
        *,
        pad_to_batch: int | None = None,
        include_qo: bool = False,
        copy_kv_meta_to_gpu: bool = False,
        auto_record_slot: bool = True,
        scratch_page_id: int | None = None,
    ) -> tuple[int, int, int]:
        """Builds CSR KV metadata on pinned host and gathers ``kv_indices`` on GPU.

        Returns ``(active_batch_size, total_pages, pin_slot)``.
        """
        batch_size = int(plan_view.num_requests)
        out_batch = batch_size if pad_to_batch is None else int(pad_to_batch)
        if batch_size > out_batch:
            raise ValueError(
                f"active batch_size {batch_size} exceeds padded capacity {out_batch}"
            )
        pad_slots = out_batch - batch_size
        extra_pad_pages = pad_slots if (scratch_page_id is not None and pad_slots > 0) else 0
        req_pages = (
            self.max_pages
            if not self.allow_grow
            else max(kv_pool.num_pages, kv_pool.max_batch * kv_pool.max_pages_per_req)
            + kv_pool.max_batch
        )
        req_batch = out_batch if not self.allow_grow else max(out_batch, kv_pool.max_batch)
        self.ensure_capacity(
            req_batch,
            req_pages,
            max(int(plan_view.num_tokens), out_batch, self.max_tokens),
            kv_pool.device,
        )

        slot = self._pin_cursor
        self._pin_cursor = (slot + 1) % _PIN_SLOTS
        if self._copy_events:
            self._copy_events[slot].synchronize()

        qo_indptr_h = self.qo_indptr_h[slot]
        kv_indptr_h = self.kv_indptr_h[slot]
        kv_last_page_len_h = self.kv_last_page_len_h[slot]
        pages_per_req_h = self.pages_per_req_h[slot]
        seq_lens_h = self.seq_lens_h[slot]
        req_slots_h = self.req_slots_h[slot]

        page_size = kv_pool.page_size
        qo_indptr_h[0] = 0
        kv_indptr_h[0] = 0

        if batch_size > 0:
            seq_lens = plan_view.seq_lens
            req_slots = plan_view.req_slots
            # Review Focus #4: ((seq_len - 1) % page_size) + 1 ensures 1..page_size (never 0).
            torch.sub(seq_lens, 1, out=kv_last_page_len_h[:batch_size])
            kv_last_page_len_h[:batch_size].remainder_(page_size).add_(1)

            torch.add(seq_lens, page_size - 1, out=pages_per_req_h[:batch_size])
            pages_per_req_h[:batch_size].div_(page_size, rounding_mode="floor")

            torch.cumsum(
                pages_per_req_h[:batch_size],
                dim=0,
                dtype=torch.int32,
                out=kv_indptr_h[1 : batch_size + 1],
            )
            if include_qo:
                torch.cumsum(
                    plan_view.q_lens,
                    dim=0,
                    dtype=torch.int32,
                    out=qo_indptr_h[1 : batch_size + 1],
                )
            seq_lens_h[:batch_size].copy_(seq_lens)
            req_slots_h[:batch_size].copy_(req_slots)

        total_pages = int(kv_indptr_h[batch_size].item()) if batch_size > 0 else 0
        padded_total_pages = total_pages + extra_pad_pages
        if padded_total_pages > self.max_pages:
            raise ValueError(
                f"total_pages {padded_total_pages} exceeds allocated page index capacity {self.max_pages}"
            )

        if pad_slots > 0:
            if scratch_page_id is not None:
                kv_indptr_h[batch_size + 1 : out_batch + 1].copy_(
                    torch.arange(
                        total_pages + 1,
                        padded_total_pages + 1,
                        dtype=torch.int32,
                    )
                )
                kv_last_page_len_h[batch_size:out_batch].fill_(1)
                pages_per_req_h[batch_size:out_batch].fill_(1)
                seq_lens_h[batch_size:out_batch].fill_(1)
                if include_qo:
                    total_q = int(qo_indptr_h[batch_size].item()) if batch_size > 0 else 0
                    qo_indptr_h[batch_size + 1 : out_batch + 1].copy_(
                        torch.arange(total_q + 1, total_q + pad_slots + 1, dtype=torch.int32)
                    )
            else:
                kv_indptr_h[batch_size + 1 : out_batch + 1].fill_(total_pages)
                kv_last_page_len_h[batch_size:out_batch].zero_()
                if include_qo:
                    total_q = int(qo_indptr_h[batch_size].item()) if batch_size > 0 else 0
                    qo_indptr_h[batch_size + 1 : out_batch + 1].fill_(total_q)

        gpu_batch = out_batch if extra_pad_pages > 0 else batch_size
        if copy_kv_meta_to_gpu and gpu_batch > 0:
            self.kv_last_page_len_gpu[:gpu_batch].copy_(
                kv_last_page_len_h[:gpu_batch], non_blocking=True
            )
            self.seq_lens_gpu[:gpu_batch].copy_(
                seq_lens_h[:gpu_batch], non_blocking=True
            )
            if include_qo:
                self.qo_indptr_gpu[: gpu_batch + 1].copy_(
                    qo_indptr_h[: gpu_batch + 1], non_blocking=True
                )

        if total_pages > 0:
            self.kv_indptr_gpu[: gpu_batch + 1].copy_(
                kv_indptr_h[: gpu_batch + 1], non_blocking=True
            )
            self.pages_per_req_gpu[:batch_size].copy_(
                pages_per_req_h[:batch_size], non_blocking=True
            )
            self.req_slots_gpu[:batch_size].copy_(
                req_slots_h[:batch_size], non_blocking=True
            )
            flashinfer.page.get_batch_indices_positions(
                self.kv_indptr_gpu[: batch_size + 1],
                self.pages_per_req_gpu[:batch_size],
                total_pages,
                batch_indices=self.page_batch_idx_gpu[:total_pages],
                positions=self.page_pos_gpu[:total_pages],
            )
            pb64 = self.page_batch_idx_i64_gpu[:total_pages]
            pb64.copy_(self.page_batch_idx_gpu[:total_pages])
            torch.index_select(
                self.req_slots_gpu[:batch_size],
                0,
                pb64,
                out=self.page_req_slots_gpu[:total_pages],
            )
            lin = self.page_linear_idx_gpu[:total_pages]
            lin.copy_(self.page_req_slots_gpu[:total_pages])
            lin.mul_(kv_pool.max_pages_per_req)
            lin.add_(self.page_pos_gpu[:total_pages])
            torch.index_select(
                kv_pool.page_table_gpu.view(-1),
                0,
                lin,
                out=self.kv_indices_gpu[:total_pages],
            )
        elif padded_total_pages > 0:
            self.kv_indptr_gpu[: gpu_batch + 1].copy_(
                kv_indptr_h[: gpu_batch + 1], non_blocking=True
            )
        elif copy_kv_meta_to_gpu:
            self.kv_indptr_gpu[: batch_size + 1].zero_()

        if extra_pad_pages > 0:
            assert scratch_page_id is not None
            self.kv_indices_gpu[total_pages:padded_total_pages].fill_(int(scratch_page_id))

        if auto_record_slot:
            self.record_slot(slot)

        return batch_size, padded_total_pages, slot
