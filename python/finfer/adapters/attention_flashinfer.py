"""FlashInfer 0.7.7 paged attention adapter with static pre-allocated buffers."""

from __future__ import annotations

import flashinfer
import flashinfer.batch_invariant as _fi_bi
import torch

from finfer.adapters.base import PagedMetadataWorkspace
from finfer.runtime.kv_pool import KVPool
from finfer.runtime.plan_ring import PlanView
from finfer.specs import canonical_device

_BI_SUPPORTED_ARCHS = ((10, 0), (10, 3), (10, 7))


class FlashInferAttentionAdapter:
    """Thin FlashInfer 0.7.7 paged Prefill/Decode adapter with zero per-step allocation."""

    supported_page_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)

    def __init__(
        self,
        max_batch: int | None = None,
        max_pages: int | None = None,
        num_qo_heads: int | None = None,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        page_size: int | None = None,
        max_total_num_rows: int = 4096,
        workspace_bytes: int = 128 * 1024 * 1024,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
        *,
        batch_invariant: bool = False,
        kv_layout: str = "NHD",
    ) -> None:
        if kv_layout != "NHD":
            raise ValueError(f"Only kv_layout='NHD' is supported, got {kv_layout!r}")

        self.batch_invariant = bool(batch_invariant)
        self.kv_layout = kv_layout
        self.workspace_bytes = int(workspace_bytes)
        self.max_total_num_rows = int(max_total_num_rows)
        self.dtype = dtype
        self.device = canonical_device(device)

        self._max_batch: int | None = max_batch
        self._max_pages: int | None = max_pages
        self._num_qo_heads: int | None = num_qo_heads
        self._num_kv_heads: int | None = num_kv_heads
        self._head_dim: int | None = head_dim
        self._page_size: int | None = page_size

        self._initialized = False
        self._native_batch_invariant = False
        self._use_fa2_deterministic = False
        self._active_batch = 0
        self._total_pages = 0
        self._active_pin_slot = 0
        self._is_prefill = False
        self._needs_plan = False
        self._last_kv_pool: KVPool | None = None
        self.last_kv_last_page_len_host: torch.Tensor = torch.empty(
            0, dtype=torch.int32
        )

        if max_batch is not None and max_pages is not None:
            self.configure(
                max_batch=max_batch,
                max_pages=max_pages,
                num_qo_heads=num_qo_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                page_size=page_size,
                max_total_num_rows=max_total_num_rows,
                dtype=dtype,
                device=self.device,
            )

    def configure(
        self,
        *,
        max_batch: int,
        max_pages: int,
        num_qo_heads: int | None = None,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        page_size: int | None = None,
        max_total_num_rows: int | None = None,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        """Allocates static workspaces and CUDA-graph-mode FlashInfer wrappers once."""
        if page_size is not None and page_size not in self.supported_page_sizes:
            raise ValueError(
                f"page_size {page_size} unsupported by FlashInferAttentionAdapter; "
                f"supported={self.supported_page_sizes}"
            )
        if self._initialized:
            return

        self._max_batch = int(max_batch)
        self._max_pages = int(max_pages)
        if num_qo_heads is not None:
            self._num_qo_heads = int(num_qo_heads)
        if num_kv_heads is not None:
            self._num_kv_heads = int(num_kv_heads)
        if head_dim is not None:
            self._head_dim = int(head_dim)
        if page_size is not None:
            self._page_size = int(page_size)
        if max_total_num_rows is not None:
            self.max_total_num_rows = int(max_total_num_rows)
        if dtype is not None:
            self.dtype = dtype
        if device is not None:
            self.device = canonical_device(device)

        self._meta = PagedMetadataWorkspace(
            max_batch=self._max_batch,
            max_pages=self._max_pages,
            max_tokens=max(self.max_total_num_rows, self._max_batch),
            device=self.device,
            allow_grow=False,
        )

        # FlashInfer 0.7.7 native `batch_invariant=True` requires SM100/103/107.
        # On SM89 (RTX 4060), FA2 `disable_split_kv=True` provides deterministic batch invariance.
        native_bi = False
        if self.batch_invariant and self.device.type == "cuda":
            native_bi = bool(_fi_bi.is_supported_device(self.device, _BI_SUPPORTED_ARCHS))
        self._native_batch_invariant = native_bi
        self._use_fa2_deterministic = self.batch_invariant and not native_bi

        self._float_workspace_buffer = torch.zeros(
            self.workspace_bytes, dtype=torch.uint8, device=self.device
        )

        self._prefill_qo_indptr_buf = torch.zeros(
            self._max_batch + 1, dtype=torch.int32, device=self.device
        )
        self._prefill_kv_indptr_buf = torch.zeros(
            self._max_batch + 1, dtype=torch.int32, device=self.device
        )
        self._prefill_kv_indices_buf = torch.zeros(
            self._max_pages, dtype=torch.int32, device=self.device
        )
        self._prefill_kv_last_page_len_buf = torch.zeros(
            self._max_batch, dtype=torch.int32, device=self.device
        )

        self._decode_kv_indptr_buf = torch.zeros(
            self._max_batch + 1, dtype=torch.int32, device=self.device
        )
        self._decode_kv_indices_buf = torch.zeros(
            self._max_pages, dtype=torch.int32, device=self.device
        )
        self._decode_kv_last_page_len_buf = torch.zeros(
            self._max_batch, dtype=torch.int32, device=self.device
        )

        self._prefill_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self._float_workspace_buffer,
            kv_layout=self.kv_layout,
            use_cuda_graph=True,
            qo_indptr_buf=self._prefill_qo_indptr_buf,
            paged_kv_indptr_buf=self._prefill_kv_indptr_buf,
            paged_kv_indices_buf=self._prefill_kv_indices_buf,
            paged_kv_last_page_len_buf=self._prefill_kv_last_page_len_buf,
            max_total_num_rows=self.max_total_num_rows,
            batch_invariant=self._native_batch_invariant,
        )
        self._decode_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            self._float_workspace_buffer,
            kv_layout=self.kv_layout,
            use_cuda_graph=True,
            use_tensor_cores=True,
            paged_kv_indptr_buffer=self._decode_kv_indptr_buf,
            paged_kv_indices_buffer=self._decode_kv_indices_buf,
            paged_kv_last_page_len_buffer=self._decode_kv_last_page_len_buf,
            batch_invariant=self._native_batch_invariant,
        )

        self._decode_q_buf: torch.Tensor | None = None
        self._decode_out_buf: torch.Tensor | None = None
        if self._num_qo_heads is not None and self._head_dim is not None:
            self._alloc_decode_buffers()

        self._initialized = True

    def _alloc_decode_buffers(self) -> None:
        assert self._max_batch is not None
        assert self._num_qo_heads is not None
        assert self._head_dim is not None
        self._decode_q_buf = torch.zeros(
            (self._max_batch, self._num_qo_heads, self._head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self._decode_out_buf = torch.zeros(
            (self._max_batch, self._num_qo_heads, self._head_dim),
            dtype=self.dtype,
            device=self.device,
        )

    def _plan_current(self, kv_pool: KVPool) -> None:
        assert self._max_batch is not None
        assert self._num_qo_heads is not None
        pin_slot = self._active_pin_slot
        kv_indptr_h = self._meta.kv_indptr_h[pin_slot, : self._max_batch + 1]
        kv_last_page_len_h = self._meta.kv_last_page_len_h[pin_slot, : self._max_batch]
        kv_indices_d = self._meta.kv_indices_gpu[: self._total_pages]

        if self._is_prefill:
            qo_indptr_h = self._meta.qo_indptr_h[pin_slot, : self._max_batch + 1]
            self._prefill_wrapper.plan(
                qo_indptr_h,
                kv_indptr_h,
                kv_indices_d,
                kv_last_page_len_h,
                num_qo_heads=self._num_qo_heads,
                num_kv_heads=kv_pool.num_kv_heads,
                head_dim_qk=kv_pool.head_dim,
                page_size=kv_pool.page_size,
                causal=True,
                pos_encoding_mode="NONE",
                q_data_type=kv_pool.dtype,
                kv_data_type=kv_pool.dtype,
                disable_split_kv=self._use_fa2_deterministic,
            )
        else:
            self._decode_wrapper.plan(
                kv_indptr_h,
                kv_indices_d,
                kv_last_page_len_h,
                num_qo_heads=self._num_qo_heads,
                num_kv_heads=kv_pool.num_kv_heads,
                head_dim=kv_pool.head_dim,
                page_size=kv_pool.page_size,
                pos_encoding_mode="NONE",
                q_data_type=kv_pool.dtype,
                kv_data_type=kv_pool.dtype,
                disable_split_kv=self._use_fa2_deterministic,
            )
        self._meta.record_slot(pin_slot)
        self._needs_plan = False

    def prepare(self, plan_view: PlanView, kv_pool: KVPool) -> None:
        """Prepares host CSR metadata without GPU->CPU sync and runs wrapper ``plan()``."""
        if not self._initialized:
            self.configure(
                max_batch=kv_pool.max_batch,
                max_pages=max(
                    kv_pool.num_pages, kv_pool.max_batch * kv_pool.max_pages_per_req
                ),
                num_kv_heads=kv_pool.num_kv_heads,
                head_dim=kv_pool.head_dim,
                page_size=kv_pool.page_size,
                dtype=kv_pool.dtype,
                device=kv_pool.device,
            )
        if kv_pool.page_size not in self.supported_page_sizes:
            raise ValueError(
                f"page_size {kv_pool.page_size} unsupported by FlashInferAttentionAdapter"
            )
        assert self._max_batch is not None and self._max_pages is not None
        if kv_pool.device != self.device:
            raise ValueError(
                f"kv_pool device {kv_pool.device} mismatches adapter device {self.device}"
            )
        if kv_pool.max_batch > self._max_batch:
            raise ValueError(
                f"kv_pool.max_batch {kv_pool.max_batch} exceeds fixed wrapper max_batch {self._max_batch}"
            )
        if int(plan_view.num_requests) > self._max_batch:
            raise ValueError(
                f"plan_view.num_requests {plan_view.num_requests} exceeds fixed wrapper max_batch {self._max_batch}"
            )

        is_prefill = bool(plan_view.is_prefill)
        if is_prefill and int(plan_view.num_tokens) > self.max_total_num_rows:
            raise ValueError(
                f"plan_view.num_tokens {plan_view.num_tokens} exceeds fixed max_total_num_rows {self.max_total_num_rows}"
            )

        if int(plan_view.num_requests) > 0:
            page_size = kv_pool.page_size
            total_pages_needed = sum(
                (int(seq_len) + page_size - 1) // page_size
                for seq_len in plan_view.seq_lens.tolist()
            )
            if total_pages_needed > self._max_pages:
                raise ValueError(
                    f"total_pages {total_pages_needed} exceeds fixed wrapper max_pages {self._max_pages}"
                )

        self._is_prefill = is_prefill
        self._last_kv_pool = kv_pool
        active_batch, total_pages, pin_slot = self._meta.prepare_kv_metadata(
            plan_view,
            kv_pool,
            pad_to_batch=self._max_batch,
            include_qo=self._is_prefill,
            copy_kv_meta_to_gpu=False,
            auto_record_slot=False,
        )
        self._active_batch = active_batch
        self._total_pages = total_pages
        self._active_pin_slot = pin_slot
        self.last_kv_last_page_len_host = self._meta.kv_last_page_len_h[
            pin_slot, :active_batch
        ]

        if active_batch == 0:
            self._meta.record_slot(pin_slot)
            self._needs_plan = False
            return

        if self._num_qo_heads is not None:
            self._plan_current(kv_pool)
        else:
            self._needs_plan = True

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_pool: KVPool,
        layer_idx: int,
        out: torch.Tensor,
    ) -> torch.Tensor:
        del k, v  # KV cache is already updated via KVStoreAdapter.append_kv.
        if self._active_batch == 0:
            return out

        if self._num_qo_heads is None:
            self._num_qo_heads = int(q.shape[1])
            self._head_dim = kv_pool.head_dim
            self._alloc_decode_buffers()
        if self._needs_plan:
            self._plan_current(kv_pool)

        layer_kv = kv_pool.layer_kv(layer_idx)
        if self._is_prefill:
            self._prefill_wrapper.run(q, layer_kv, out=out)
            return out

        assert self._max_batch is not None
        if self._active_batch == self._max_batch:
            self._decode_wrapper.run(q, layer_kv, out=out)
            return out

        assert self._decode_q_buf is not None and self._decode_out_buf is not None
        self._decode_q_buf[: self._active_batch].copy_(q)
        self._decode_wrapper.run(
            self._decode_q_buf, layer_kv, out=self._decode_out_buf
        )
        out.copy_(self._decode_out_buf[: self._active_batch])
        return out


FlashInferAttention = FlashInferAttentionAdapter
