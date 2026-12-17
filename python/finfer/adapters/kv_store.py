"""Thin KVStoreAdapter wrapping page-table deltas, FlashInfer RoPE, and paged KV append."""

from __future__ import annotations

import flashinfer
import torch

from finfer.adapters.base import PagedMetadataWorkspace
from finfer.kernels.adallm import dspark_prepare_verify_meta
from finfer.kernels.adallm.ops import fp8_paged_kv_append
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
        kv_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.rope_theta = float(rope_theta)
        self.rope_scale = float(rope_scale)
        self.rotary_dim = rotary_dim
        self.interleave = bool(interleave)
        self._fp8_append = kv_dtype == torch.float8_e4m3fn
        self._meta = PagedMetadataWorkspace(
            max_batch=max_batch,
            max_pages=max_batch * max_pages_per_req + max_batch,
            # +1 leaves a scratch destination past the packed verify rows.
            max_tokens=max(max_tokens, max_batch) + 1,
            device=canonical_device(device),
        )
        self._prepared_key: tuple[int, int, int, int] | None = None
        self._prepared_batch: int = 0
        self._prepared_nnz: int = 0
        self._prepared_total_pages: int = 0
        self._prepared_pin_slot: int = 0
        self._prepared_for_graph: bool = False
        self._prepared_is_decode_fast: bool = False
        self._verify_req_slots_i64 = torch.zeros(
            max_batch, dtype=torch.int64, device=self._meta.device
        )

    @property
    def metadata(self) -> PagedMetadataWorkspace:
        return self._meta

    def apply_page_deltas(self, plan_view: PlanView, kv_pool: KVPool) -> None:
        """Updates ``kv_pool.page_table_gpu`` only when ``num_page_updates > 0``."""
        n = int(plan_view.num_page_updates)
        if n == 0:
            # Review Focus #4: 15/16 decode steps skip with zero kernel launches or H2D copies.
            return
        self._prepared_key = None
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

    def prepare(
        self,
        plan_view: PlanView,
        kv_pool: KVPool,
        *,
        pad_to_batch: int | None = None,
    ) -> None:
        """Computes KV append CSR metadata and token (batch_idx, pos) once per step."""
        active_batch = int(plan_view.num_requests)
        active_nnz = int(plan_view.num_tokens)
        if active_batch == 0 or active_nnz == 0:
            self._prepared_key = (id(kv_pool), int(plan_view.step_id), 0, 0)
            self._prepared_batch = 0
            self._prepared_nnz = 0
            self._prepared_total_pages = 0
            self._prepared_for_graph = False
            return

        use_graph_pad = pad_to_batch is not None and not plan_view.is_prefill
        decode_fast = (not plan_view.is_prefill) and active_nnz == active_batch
        out_batch = int(pad_to_batch) if pad_to_batch is not None else active_batch
        nnz = out_batch if use_graph_pad else active_nnz
        scratch = kv_pool.scratch_page_id if pad_to_batch is not None else None

        _, total_pages, pin_slot = self._meta.prepare_kv_metadata(
            plan_view,
            kv_pool,
            pad_to_batch=pad_to_batch,
            include_qo=not decode_fast,
            copy_kv_meta_to_gpu=True,
            auto_record_slot=False,
            scratch_page_id=scratch,
        )
        if decode_fast:
            torch.sub(
                self._meta.seq_lens_gpu[:out_batch],
                1,
                out=self._meta.tok_pos_gpu[:out_batch],
            )
            self._meta.record_slot(pin_slot)
            self._prepared_is_decode_fast = True
        else:
            flashinfer.page.get_batch_indices_positions(
                self._meta.qo_indptr_gpu[: out_batch + 1],
                self._meta.seq_lens_gpu[:out_batch],
                nnz,
                batch_indices=self._meta.tok_batch_idx_gpu[:nnz],
                positions=self._meta.tok_pos_gpu[:nnz],
            )
            self._meta.record_slot(pin_slot)
            self._prepared_is_decode_fast = False
        self._prepared_key = (id(kv_pool), int(plan_view.step_id), out_batch, nnz)
        self._prepared_batch = out_batch
        self._prepared_nnz = nnz
        self._prepared_total_pages = total_pages
        self._prepared_pin_slot = pin_slot
        self._prepared_for_graph = use_graph_pad

    def prepare_verify_device(
        self,
        plan_view: PlanView | None,
        kv_pool: KVPool,
        context_lens_gpu: torch.Tensor,
        q_len: int = 8,
        *,
        req_slots_gpu: torch.Tensor | None = None,
        stopped_gpu: torch.Tensor | None = None,
        anchors_gpu: torch.Tensor | None = None,
        draft_tokens_gpu: torch.Tensor | None = None,
        verify_ids_out: torch.Tensor | None = None,
    ) -> None:
        """Fills static metadata buffers on device from GPU context lengths."""
        batch = int(req_slots_gpu.numel()) if req_slots_gpu is not None else int(plan_view.num_requests)  # type: ignore[union-attr]
        width = int(q_len)
        step_id = -1 if plan_view is None else int(plan_view.step_id)
        if width <= 0:
            raise ValueError(f"q_len must be > 0, got {width}")
        if batch == 0:
            self._prepared_key = (id(kv_pool), step_id, 0, 0)
            self._prepared_batch = 0
            self._prepared_nnz = 0
            self._prepared_total_pages = 0
            self._prepared_for_graph = False
            self._prepared_is_decode_fast = False
            return
        ctx = context_lens_gpu.reshape(-1)
        if int(ctx.shape[0]) != batch:
            raise ValueError(
                f"context_lens_gpu length {int(ctx.shape[0])} != num_requests {batch}"
            )
        device = self._meta.device
        page_size = int(kv_pool.page_size)
        page_table = kv_pool.page_table_gpu
        max_pages_per_req = int(page_table.shape[1])
        if max_pages_per_req <= 0:
            raise ValueError("page_table_gpu must have at least one logical page column")
        nnz = batch * width
        meta = self._meta
        # +1 token slot leaves the packed-path scratch destination available if
        # both prepare_verify_device variants share one workspace in a step.
        meta.ensure_capacity(
            batch, batch * max_pages_per_req + 1, nnz + 1, device
        )
        capacity = int(meta.kv_indices_gpu.numel())
        if capacity < batch * max_pages_per_req + 1:
            raise ValueError(
                f"kv_indices capacity {capacity} cannot hold "
                f"{batch * max_pages_per_req} pages plus scratch slot"
            )
        if device.type == "cuda" and ctx.is_cuda and batch <= 128:
            if req_slots_gpu is not None:
                req_i64 = req_slots_gpu.reshape(-1)
                if req_i64.dtype != torch.int64:
                    req_i64 = req_i64.to(torch.int64)
            else:
                assert plan_view is not None
                if self._verify_req_slots_i64.numel() < batch:
                    self._verify_req_slots_i64 = torch.zeros(batch, dtype=torch.int64, device=device)
                req_i64 = self._verify_req_slots_i64[:batch]
                req_i64.copy_(plan_view.req_slots[:batch], non_blocking=True)
            ctx_i64 = ctx if ctx.dtype == torch.int64 else ctx.to(torch.int64)
            pt = page_table if page_table.dtype == torch.int32 else page_table.to(torch.int32)
            dspark_prepare_verify_meta(
                ctx_i64,
                req_i64,
                pt,
                meta.qo_indptr_gpu,
                meta.kv_indptr_gpu,
                meta.seq_lens_gpu,
                meta.kv_last_page_len_gpu,
                meta.pages_per_req_gpu,
                meta.req_slots_gpu,
                meta.kv_indices_gpu,
                meta.tok_pos_gpu,
                meta.tok_batch_idx_gpu,
                verify_lens=None,
                stopped=stopped_gpu,
                anchors=anchors_gpu,
                draft_tokens=draft_tokens_gpu,
                verify_ids_out=verify_ids_out,
                width=width,
                total_rows=nnz,
                page_size=page_size,
                scratch_page_id=int(kv_pool.scratch_page_id),
            )
            self._prepared_key = (id(kv_pool), step_id, batch, nnz)
            self._prepared_batch = batch
            self._prepared_nnz = nnz
            self._prepared_total_pages = capacity
            self._prepared_for_graph = req_slots_gpu is not None
            self._prepared_is_decode_fast = False
            return
        scratch_slot = capacity - 1
        ctx_i32 = ctx.to(device=device, dtype=torch.int32)
        req_slots = meta.req_slots_gpu[:batch]
        req_slots.copy_(plan_view.req_slots[:batch], non_blocking=True)

        seq_lens = ctx_i32 + width
        meta.seq_lens_gpu[:batch].copy_(seq_lens)
        meta.qo_indptr_gpu[: batch + 1].copy_(
            torch.arange(
                0, (batch + 1) * width, width, dtype=torch.int32, device=device
            )
        )
        meta.kv_last_page_len_gpu[:batch].copy_(
            ((seq_lens - 1) % page_size) + 1
        )
        pages_per_req = (seq_lens + page_size - 1) // page_size
        meta.pages_per_req_gpu[:batch].copy_(pages_per_req)
        indptr = meta.kv_indptr_gpu[: batch + 1]
        indptr[0].zero_()
        indptr[1 : batch + 1].copy_(
            torch.cumsum(pages_per_req, dim=0, dtype=torch.int32)
        )

        tok_pos = (
            ctx_i32[:, None]
            + torch.arange(width, dtype=torch.int32, device=device)[None, :]
        ).reshape(-1)
        meta.tok_pos_gpu[:nnz].copy_(tok_pos)
        batch_idx = torch.arange(
            batch, dtype=torch.int32, device=device
        ).repeat_interleave(width)
        meta.tok_batch_idx_gpu[:nnz].copy_(batch_idx)

        req_idx = torch.arange(batch, dtype=torch.long, device=device)
        req_grid = req_idx[:, None].expand(batch, max_pages_per_req)
        j_grid = torch.arange(
            max_pages_per_req, dtype=torch.long, device=device
        )[None, :].expand(batch, max_pages_per_req)
        valid = j_grid < pages_per_req.to(torch.long)[:, None]
        dest_valid = indptr[:batch].to(torch.long)[:, None] + j_grid
        dest = torch.where(
            valid, dest_valid, torch.full_like(dest_valid, scratch_slot)
        )
        logical = torch.where(valid, j_grid, torch.zeros_like(j_grid))
        phys = page_table[
            req_slots.to(torch.long)[:, None].expand(batch, max_pages_per_req),
            logical,
        ]
        src = torch.where(
            valid, phys, torch.full_like(phys, int(kv_pool.scratch_page_id))
        )
        meta.kv_indices_gpu.index_copy_(0, dest.reshape(-1), src.reshape(-1))

        self._prepared_key = (id(kv_pool), step_id, batch, nnz)
        self._prepared_batch = batch
        self._prepared_nnz = nnz
        self._prepared_total_pages = capacity
        self._prepared_for_graph = False
        self._prepared_is_decode_fast = False

    def prepare_verify_device_packed(
        self,
        plan_view: PlanView | None,
        kv_pool: KVPool,
        context_lens_gpu: torch.Tensor,
        verify_lens_gpu: torch.Tensor,
        total_rows: int,
        *,
        width: int | None = None,
        req_slots_gpu: torch.Tensor | None = None,
        stopped_gpu: torch.Tensor | None = None,
        anchors_gpu: torch.Tensor | None = None,
        draft_tokens_gpu: torch.Tensor | None = None,
        verify_ids_out: torch.Tensor | None = None,
    ) -> None:
        """Fills packed verify metadata on device from GPU context/verify lengths."""
        batch = int(req_slots_gpu.numel()) if req_slots_gpu is not None else int(plan_view.num_requests)  # type: ignore[union-attr]
        step_id = -1 if plan_view is None else int(plan_view.step_id)
        if batch == 0:
            self._prepared_key = (id(kv_pool), step_id, 0, 0)
            self._prepared_batch = 0
            self._prepared_nnz = 0
            self._prepared_total_pages = 0
            self._prepared_for_graph = False
            self._prepared_is_decode_fast = False
            return
        ctx = context_lens_gpu.reshape(-1)
        if int(ctx.shape[0]) != batch:
            raise ValueError(
                f"context_lens_gpu length {int(ctx.shape[0])} != num_requests {batch}"
            )
        verify_lens_in = verify_lens_gpu.reshape(-1)
        if int(verify_lens_in.shape[0]) != batch:
            raise ValueError(
                f"verify_lens_gpu length {int(verify_lens_in.shape[0])} != "
                f"num_requests {batch}"
            )
        total_rows = int(total_rows)
        if total_rows < 1:
            raise ValueError(f"total_rows must be > 0, got {total_rows}")
        device = self._meta.device
        page_size = int(kv_pool.page_size)
        page_table = kv_pool.page_table_gpu
        max_pages_per_req = int(page_table.shape[1])
        if max_pages_per_req <= 0:
            raise ValueError("page_table_gpu must have at least one logical page column")
        meta = self._meta
        meta.ensure_capacity(
            batch, batch * max_pages_per_req + 1, total_rows + 1, device
        )
        capacity = int(meta.kv_indices_gpu.numel())
        if capacity < batch * max_pages_per_req + 1:
            raise ValueError(
                f"kv_indices capacity {capacity} cannot hold "
                f"{batch * max_pages_per_req} pages plus scratch slot"
            )
        token_capacity = int(meta.tok_pos_gpu.numel())
        if token_capacity < total_rows + 1:
            raise ValueError(
                f"token metadata capacity {token_capacity} cannot hold "
                f"{total_rows} packed rows plus scratch slot"
            )
        if width is None:
            q_lens = getattr(plan_view, "q_lens", None) if plan_view is not None else None
            max_q_len = 0
            if q_lens is not None and int(q_lens.shape[0]) >= batch:
                for value in q_lens[:batch]:
                    max_q_len = max(max_q_len, int(value))
            width = max(max_q_len, 1)
        else:
            width = int(width)
        if total_rows > batch * width:
            raise ValueError(
                f"total_rows {total_rows} exceeds batch*verify_width {batch * width}"
            )
        if device.type == "cuda" and ctx.is_cuda and batch <= 128:
            if req_slots_gpu is not None:
                req_i64 = req_slots_gpu.reshape(-1)
                if req_i64.dtype != torch.int64:
                    req_i64 = req_i64.to(torch.int64)
            else:
                assert plan_view is not None
                if self._verify_req_slots_i64.numel() < batch:
                    self._verify_req_slots_i64 = torch.zeros(batch, dtype=torch.int64, device=device)
                req_i64 = self._verify_req_slots_i64[:batch]
                req_i64.copy_(plan_view.req_slots[:batch], non_blocking=True)
            ctx_i64 = ctx if ctx.dtype == torch.int64 else ctx.to(torch.int64)
            vl_i32 = verify_lens_in if verify_lens_in.dtype == torch.int32 else verify_lens_in.to(torch.int32)
            pt = page_table if page_table.dtype == torch.int32 else page_table.to(torch.int32)
            dspark_prepare_verify_meta(
                ctx_i64,
                req_i64,
                pt,
                meta.qo_indptr_gpu,
                meta.kv_indptr_gpu,
                meta.seq_lens_gpu,
                meta.kv_last_page_len_gpu,
                meta.pages_per_req_gpu,
                meta.req_slots_gpu,
                meta.kv_indices_gpu,
                meta.tok_pos_gpu,
                meta.tok_batch_idx_gpu,
                verify_lens=vl_i32,
                stopped=stopped_gpu,
                anchors=anchors_gpu,
                draft_tokens=draft_tokens_gpu,
                verify_ids_out=verify_ids_out,
                width=width,
                total_rows=total_rows,
                page_size=page_size,
                scratch_page_id=int(kv_pool.scratch_page_id),
            )
            self._prepared_key = (id(kv_pool), step_id, batch, total_rows)
            self._prepared_batch = batch
            self._prepared_nnz = total_rows
            self._prepared_total_pages = capacity
            self._prepared_for_graph = req_slots_gpu is not None
            self._prepared_is_decode_fast = False
            return
        scratch_slot = capacity - 1
        token_scratch = token_capacity - 1

        ctx_i32 = ctx.to(device=device, dtype=torch.int32)
        verify_i32 = verify_lens_in.to(device=device, dtype=torch.int32)
        req_slots = meta.req_slots_gpu[:batch]
        req_slots.copy_(plan_view.req_slots[:batch], non_blocking=True)

        seq_lens = ctx_i32 + verify_i32
        meta.seq_lens_gpu[:batch].copy_(seq_lens)
        qo_indptr = meta.qo_indptr_gpu[: batch + 1]
        qo_indptr[0].zero_()
        qo_indptr[1 : batch + 1].copy_(
            torch.cumsum(verify_i32, dim=0, dtype=torch.int32)
        )
        meta.kv_last_page_len_gpu[:batch].copy_(
            ((seq_lens - 1) % page_size) + 1
        )
        pages_per_req = (seq_lens + page_size - 1) // page_size
        meta.pages_per_req_gpu[:batch].copy_(pages_per_req)
        indptr = meta.kv_indptr_gpu[: batch + 1]
        indptr[0].zero_()
        indptr[1 : batch + 1].copy_(
            torch.cumsum(pages_per_req, dim=0, dtype=torch.int32)
        )

        j_grid = torch.arange(
            max_pages_per_req, dtype=torch.long, device=device
        )[None, :].expand(batch, max_pages_per_req)
        valid_pages = j_grid < pages_per_req.to(torch.long)[:, None]
        dest_valid = indptr[:batch].to(torch.long)[:, None] + j_grid
        dest = torch.where(
            valid_pages,
            dest_valid,
            torch.full_like(dest_valid, scratch_slot),
        )
        logical = torch.where(
            valid_pages, j_grid, torch.zeros_like(j_grid)
        )
        phys = page_table[
            req_slots.to(torch.long)[:, None].expand(batch, max_pages_per_req),
            logical,
        ]
        src = torch.where(
            valid_pages,
            phys,
            torch.full_like(phys, int(kv_pool.scratch_page_id)),
        )
        meta.kv_indices_gpu.index_copy_(0, dest.reshape(-1), src.reshape(-1))

        col = torch.arange(width, dtype=torch.long, device=device)
        verify_long = verify_i32.to(torch.long)
        grid_valid = col[None, :] < verify_long[:, None]
        dest_grid = qo_indptr[:batch].to(torch.long)[:, None] + col[None, :]
        tok_dest = torch.where(
            grid_valid,
            dest_grid,
            torch.full_like(dest_grid, token_scratch),
        )
        pos_grid = ctx_i32[:, None] + col.to(torch.int32)[None, :]
        pos_src = torch.where(grid_valid, pos_grid, torch.zeros_like(pos_grid))
        batch_grid = (
            torch.arange(batch, dtype=torch.long, device=device)[:, None]
            .expand(batch, width)
            .to(torch.int32)
        )
        batch_src = torch.where(
            grid_valid, batch_grid, torch.zeros_like(batch_grid)
        )
        meta.tok_pos_gpu.index_copy_(
            0, tok_dest.reshape(-1), pos_src.reshape(-1)
        )
        meta.tok_batch_idx_gpu.index_copy_(
            0, tok_dest.reshape(-1), batch_src.reshape(-1)
        )

        self._prepared_key = (id(kv_pool), step_id, batch, total_rows)
        self._prepared_batch = batch
        self._prepared_nnz = total_rows
        self._prepared_total_pages = capacity
        self._prepared_for_graph = False
        self._prepared_is_decode_fast = False

    def prepare_graph_capture(self, kv_pool: KVPool, bucket_batch: int) -> None:
        """Seeds static metadata buffers with dummy scratch-page entries for CUDA Graph capture."""
        b = int(bucket_batch)
        self._meta.ensure_capacity(
            max(b, kv_pool.max_batch),
            max(kv_pool.num_pages, kv_pool.max_batch * kv_pool.max_pages_per_req)
            + kv_pool.max_batch,
            max(b, self._meta.max_tokens),
            kv_pool.device,
        )
        self._meta.qo_indptr_gpu[: b + 1].copy_(
            torch.arange(0, b + 1, dtype=torch.int32, device=kv_pool.device)
        )
        self._meta.kv_indptr_gpu[: b + 1].copy_(
            torch.arange(0, b + 1, dtype=torch.int32, device=kv_pool.device)
        )
        self._meta.kv_last_page_len_gpu[:b].fill_(1)
        self._meta.seq_lens_gpu[:b].fill_(1)
        self._meta.kv_indices_gpu[:b].fill_(int(kv_pool.scratch_page_id))
        torch.sub(
            self._meta.seq_lens_gpu[:b],
            1,
            out=self._meta.tok_pos_gpu[:b],
        )
        self._prepared_key = (id(kv_pool), -1, b, b)
        self._prepared_batch = b
        self._prepared_nnz = b
        self._prepared_total_pages = b
        self._prepared_for_graph = True
        self._prepared_is_decode_fast = True

    def append_kv(
        self,
        q: torch.Tensor | None,
        k: torch.Tensor,
        v: torch.Tensor,
        plan_view: PlanView | None,
        kv_pool: KVPool,
        layer_idx: int,
        *,
        apply_rope: bool = True,
        graph_batch: int | None = None,
        graph_verify: tuple[int, int] | None = None,
    ) -> None:
        """Applies in-place RoPE to ``(q, k)`` and appends ``(k, v)`` into ``kv_pool``."""
        if graph_verify is not None:
            batch_size = int(graph_verify[0])
            nnz = int(graph_verify[1])
            use_full_indices = True
            is_decode_fast = False
        elif graph_batch is not None:
            batch_size = int(graph_batch)
            nnz = int(graph_batch)
            use_full_indices = True
            is_decode_fast = True
        else:
            assert plan_view is not None
            active_batch = int(plan_view.num_requests)
            active_nnz = int(plan_view.num_tokens)
            if active_batch == 0 or active_nnz == 0:
                return
            key_step = int(plan_view.step_id)
            if (
                self._prepared_key is None
                or self._prepared_key[0] != id(kv_pool)
                or self._prepared_key[1] != key_step
            ):
                self.prepare(plan_view, kv_pool)
            batch_size = self._prepared_batch
            nnz = self._prepared_nnz
            use_full_indices = self._prepared_for_graph
            is_decode_fast = self._prepared_is_decode_fast

        if batch_size == 0 or nnz == 0:
            return

        batch_indices_d = (
            self._meta.decode_tok_batch_idx_gpu[:nnz]
            if is_decode_fast
            else self._meta.tok_batch_idx_gpu[:nnz]
        )
        positions_d = self._meta.tok_pos_gpu[:nnz]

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

        kv_indices = (
            self._meta.kv_indices_gpu
            if use_full_indices
            else self._meta.kv_indices_gpu[: self._prepared_total_pages]
        )
        cache = kv_pool.layer_kv(layer_idx)
        kv_indptr = self._meta.kv_indptr_gpu[: batch_size + 1]
        if self._fp8_append:
            fp8_paged_kv_append(
                k, v, cache, batch_indices_d, positions_d, kv_indices, kv_indptr,
                scratch_page_id=kv_pool.scratch_page_id,
            )
            return
        flashinfer.page.append_paged_kv_cache(
            k if k.is_contiguous() else k.contiguous(),
            v if v.is_contiguous() else v.contiguous(),
            batch_indices_d,
            positions_d,
            cache,
            kv_indices,
            kv_indptr,
            self._meta.kv_last_page_len_gpu[:batch_size],
            kv_layout="NHD",
        )
