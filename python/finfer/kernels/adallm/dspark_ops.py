"""Python bindings for SM89 fused DSpark CUDA kernels."""

from __future__ import annotations

import ctypes
import math

import torch

from finfer.kernels.adallm import ops as _ops

_REGISTERED = False


def _lib() -> ctypes.CDLL:
    global _REGISTERED
    lib = _ops._load_lib()
    if _REGISTERED:
        return lib

    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cf = ctypes.c_float

    lib.finfer_dspark_draft_paged_attn.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, cf,
        ci, ci, ci, ci, ci, ci, ci, vp,
    ]
    lib.finfer_dspark_draft_paged_attn.restype = ci

    lib.finfer_dspark_markov_greedy_step_strided.argtypes = [vp] * 7 + [ci] * 6 + [vp, vp]
    lib.finfer_dspark_markov_greedy_step_strided.restype = ci

    lib.finfer_dspark_fused_ctx_kv_write.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci, ci, ci, ci, ci, cf, cf, vp,
    ]
    lib.finfer_dspark_fused_ctx_kv_write.restype = ci

    lib.finfer_dspark_prepare_verify_meta.argtypes = (
        [vp] * 17 + [ci] * 6 + [vp]
    )
    lib.finfer_dspark_prepare_verify_meta.restype = ci

    lib.finfer_dspark_greedy_accept_truncate.argtypes = (
        [vp] * 8 + [ci] + [vp] * 11 + [ci] * 5 + [vp]
    )
    lib.finfer_dspark_greedy_accept_truncate.restype = ci

    lib.finfer_dspark_ring_alloc.argtypes = [
        ci, ci, ci, ctypes.POINTER(vp), ctypes.POINTER(vp),
    ]
    lib.finfer_dspark_ring_alloc.restype = ci

    lib.finfer_dspark_ring_free.argtypes = [vp]
    lib.finfer_dspark_ring_free.restype = ci

    lib.finfer_dspark_persistent_graph_create.argtypes = (
        [vp, ctypes.POINTER(vp), ci]
        + [vp] * 17
        + [ci, ci, ci, vp, ctypes.POINTER(vp)]
    )
    lib.finfer_dspark_persistent_graph_create.restype = ci

    lib.finfer_dspark_persistent_graph_launch.argtypes = [vp, vp]
    lib.finfer_dspark_persistent_graph_launch.restype = ci

    lib.finfer_dspark_persistent_graph_destroy.argtypes = [vp]
    lib.finfer_dspark_persistent_graph_destroy.restype = ci

    _REGISTERED = True
    return lib


def dspark_draft_paged_attn(
    q: torch.Tensor,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    layer_kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    req_slots: torch.Tensor,
    ctx_lens: torch.Tensor,
    *,
    stopped: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    sm_scale: float | None = None,
    scratch_page_id: int | None = None,
) -> torch.Tensor:
    """Writes block K/V and computes non-causal BF16 paged attention on SM89."""
    bs_gamma, num_qo_heads, head_dim = q.shape
    num_kv_heads = int(k_blk.shape[1])
    bs = int(req_slots.numel())
    gamma = bs_gamma // bs
    if out is None:
        out = torch.empty((bs_gamma, num_qo_heads, head_dim), dtype=q.dtype, device=q.device)
    scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)
    page_size = int(layer_kv_cache.shape[2])
    max_pages_per_req = int(page_table.shape[1])
    scratch = int(layer_kv_cache.shape[0] - 1) if scratch_page_id is None else int(scratch_page_id)
    stream_ptr = torch.cuda.current_stream(q.device).cuda_stream
    rc = _lib().finfer_dspark_draft_paged_attn(
        q.data_ptr(),
        k_blk.data_ptr(),
        v_blk.data_ptr(),
        layer_kv_cache.data_ptr(),
        page_table.data_ptr(),
        req_slots.data_ptr(),
        ctx_lens.data_ptr(),
        0 if stopped is None else stopped.data_ptr(),
        out.data_ptr(),
        float(scale),
        int(bs),
        int(gamma),
        int(num_qo_heads),
        int(num_kv_heads),
        int(page_size),
        int(max_pages_per_req),
        int(scratch),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"finfer_dspark_draft_paged_attn failed with rc={rc}")
    return out


def dspark_markov_greedy_step(
    base_logits_step: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    prev_tokens: torch.Tensor,
    out_tokens: torch.Tensor,
    partial_vals: torch.Tensor,
    partial_idx: torch.Tensor,
    vocab_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Read and write one strided block column using target token IDs."""
    bs, vocab = base_logits_step.shape
    rank = int(w1.shape[1])
    if base_logits_step.stride(1) != 1 or w2.shape != (vocab, rank):
        raise ValueError("Markov logits need contiguous vocab rows matching w2")
    if vocab_ids is not None and (
        vocab_ids.shape != (vocab,) or vocab_ids.dtype != torch.int64
        or not vocab_ids.is_contiguous() or vocab_ids.device != w2.device
    ):
        raise ValueError("vocab_ids must be a contiguous int64 vector matching w2")
    stream_ptr = torch.cuda.current_stream(base_logits_step.device).cuda_stream
    rc = _lib().finfer_dspark_markov_greedy_step_strided(
        base_logits_step.data_ptr(),
        w1.data_ptr(),
        w2.data_ptr(),
        prev_tokens.data_ptr(),
        out_tokens.data_ptr(),
        partial_vals.data_ptr(),
        partial_idx.data_ptr(),
        int(bs),
        int(vocab),
        int(rank),
        base_logits_step.stride(0),
        prev_tokens.stride(0),
        out_tokens.stride(0),
        0 if vocab_ids is None else vocab_ids.data_ptr(),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"finfer_dspark_markov_greedy_step failed with rc={rc}")
    return out_tokens


def dspark_fused_ctx_kv_write(
    kv_all: torch.Tensor,
    k_norm_weights: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    req_slots: torch.Tensor,
    ctx_lens: torch.Tensor,
    counts: torch.Tensor,
    *,
    qo_indptr: torch.Tensor | None = None,
    width: int,
    eps: float,
    rope_theta: float,
    scratch_page_id: int | None = None,
) -> None:
    """Applies per-layer K RMSNorm + NeoX RoPE + paged KV scatter for committed rows."""
    bs = int(req_slots.numel())
    num_layers, num_pages_plus1, _, page_size, kv_heads, _ = kv_cache.shape
    max_pages_per_req = int(page_table.shape[1])
    scratch = int(num_pages_plus1 - 1) if scratch_page_id is None else int(scratch_page_id)
    stream_ptr = torch.cuda.current_stream(kv_all.device).cuda_stream
    rc = _lib().finfer_dspark_fused_ctx_kv_write(
        kv_all.data_ptr(),
        k_norm_weights.data_ptr(),
        kv_cache.data_ptr(),
        page_table.data_ptr(),
        req_slots.data_ptr(),
        ctx_lens.data_ptr(),
        counts.data_ptr(),
        0 if qo_indptr is None else qo_indptr.data_ptr(),
        int(bs),
        int(width),
        int(num_layers),
        int(kv_heads),
        int(page_size),
        int(max_pages_per_req),
        int(num_pages_plus1),
        int(scratch),
        float(eps),
        float(rope_theta),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"finfer_dspark_fused_ctx_kv_write failed with rc={rc}")


def dspark_prepare_verify_meta(
    ctx_lens: torch.Tensor,
    req_slots: torch.Tensor,
    page_table: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    seq_lens_out: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    pages_per_req_out: torch.Tensor,
    req_slots_out: torch.Tensor,
    kv_indices_out: torch.Tensor,
    tok_pos_out: torch.Tensor,
    tok_batch_idx_out: torch.Tensor,
    *,
    verify_lens: torch.Tensor | None = None,
    stopped: torch.Tensor | None = None,
    anchors: torch.Tensor | None = None,
    draft_tokens: torch.Tensor | None = None,
    verify_ids_out: torch.Tensor | None = None,
    width: int,
    total_rows: int,
    page_size: int,
    scratch_page_id: int,
) -> None:
    """Fills paged verify metadata (and optional packed verify_ids) in one launch."""
    bs = int(req_slots.numel())
    max_pages_per_req = int(page_table.shape[1])
    stream_ptr = torch.cuda.current_stream(ctx_lens.device).cuda_stream
    rc = _lib().finfer_dspark_prepare_verify_meta(
        ctx_lens.data_ptr(),
        req_slots.data_ptr(),
        0 if verify_lens is None else verify_lens.data_ptr(),
        page_table.data_ptr(),
        0 if stopped is None else stopped.data_ptr(),
        0 if anchors is None else anchors.data_ptr(),
        0 if draft_tokens is None else draft_tokens.data_ptr(),
        qo_indptr.data_ptr(),
        kv_indptr.data_ptr(),
        seq_lens_out.data_ptr(),
        kv_last_page_len.data_ptr(),
        pages_per_req_out.data_ptr(),
        req_slots_out.data_ptr(),
        kv_indices_out.data_ptr(),
        tok_pos_out.data_ptr(),
        tok_batch_idx_out.data_ptr(),
        0 if verify_ids_out is None else verify_ids_out.data_ptr(),
        int(bs),
        int(width),
        int(total_rows),
        int(page_size),
        int(max_pages_per_req),
        int(scratch_page_id),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"finfer_dspark_prepare_verify_meta failed with rc={rc}")


def dspark_greedy_accept_truncate(
    logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    req_slots: torch.Tensor,
    context_len: torch.Tensor,
    anchor: torch.Tensor,
    out_tokens: torch.Tensor,
    out_counts: torch.Tensor,
    effective_counts: torch.Tensor,
    out_margins: torch.Tensor,
    top2_v1_ws: torch.Tensor,
    top2_i1_ws: torch.Tensor,
    top2_v2_ws: torch.Tensor,
    argmax_ws: torch.Tensor,
    *,
    qo_indptr: torch.Tensor | None = None,
    verify_lens: torch.Tensor | None = None,
    max_committed_len: torch.Tensor | None = None,
    ignore_eos: torch.Tensor | None = None,
    eos_ids: torch.Tensor | None = None,
    num_eos: int = 0,
    stopped: torch.Tensor | None = None,
    update_state: bool = True,
) -> None:
    """Computes argmax, top1-top2 margins, greedy prefix accept, and GPU EOS/len truncation."""
    total_rows, vocab = logits.shape
    bs, gamma = draft_tokens.shape
    stream_ptr = torch.cuda.current_stream(logits.device).cuda_stream
    rc = _lib().finfer_dspark_greedy_accept_truncate(
        logits.data_ptr(),
        draft_tokens.data_ptr(),
        0 if qo_indptr is None else qo_indptr.data_ptr(),
        0 if verify_lens is None else verify_lens.data_ptr(),
        req_slots.data_ptr(),
        0 if max_committed_len is None else max_committed_len.data_ptr(),
        0 if ignore_eos is None else ignore_eos.data_ptr(),
        0 if eos_ids is None else eos_ids.data_ptr(),
        int(num_eos),
        context_len.data_ptr(),
        anchor.data_ptr(),
        0 if stopped is None else stopped.data_ptr(),
        out_tokens.data_ptr(),
        out_counts.data_ptr(),
        effective_counts.data_ptr(),
        out_margins.data_ptr(),
        top2_v1_ws.data_ptr(),
        top2_i1_ws.data_ptr(),
        top2_v2_ws.data_ptr(),
        argmax_ws.data_ptr(),
        int(bs),
        int(gamma),
        int(total_rows),
        int(vocab),
        1 if update_state else 0,
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"finfer_dspark_greedy_accept_truncate failed with rc={rc}")


_RING_MAX_BS = 8
_RING_MAX_WIDTH = 8


class _MappedRingHeader(ctypes.Structure):
    _fields_ = [
        ("gpu_done_step", ctypes.c_int32),
        ("exit_reason", ctypes.c_int32),
        ("max_steps", ctypes.c_int32),
        ("max_bs", ctypes.c_int32),
        ("width", ctypes.c_int32),
        ("pad", ctypes.c_int32 * 11),
    ]


class _MappedStepSlot(ctypes.Structure):
    _fields_ = [
        ("tokens", ctypes.c_int64 * (_RING_MAX_BS * _RING_MAX_WIDTH)),
        ("eff_counts", ctypes.c_int32 * _RING_MAX_BS),
        ("raw_counts", ctypes.c_int32 * _RING_MAX_BS),
        ("verify_lens", ctypes.c_int32 * _RING_MAX_BS),
        ("verify_rows", ctypes.c_int32),
        ("tier_idx", ctypes.c_int32),
        ("min_margin", ctypes.c_float),
        ("pad", ctypes.c_int32 * 5),
    ]


assert ctypes.sizeof(_MappedRingHeader) == 64
assert ctypes.sizeof(_MappedStepSlot) == 640


class DSparkMappedRing:
    """Pinned host-mapped ring written by GPU `WHILE` loop and polled asynchronously by CPU."""

    def __init__(self, max_steps: int, max_bs: int, width: int) -> None:
        hptr = ctypes.c_void_p()
        dptr = ctypes.c_void_p()
        rc = _lib().finfer_dspark_ring_alloc(
            int(max_steps), int(max_bs), int(width), ctypes.byref(hptr), ctypes.byref(dptr)
        )
        if rc != 0 or not hptr.value or not dptr.value:
            raise RuntimeError(f"finfer_dspark_ring_alloc failed with rc={rc}")
        self._host_ptr: ctypes.c_void_p | None = hptr
        self.dev_ptr: int = int(dptr.value)
        self.max_steps = int(max_steps)
        self.max_bs = int(max_bs)
        self.width = int(width)
        self._header = _MappedRingHeader.from_address(int(hptr.value))
        slot_array_type = _MappedStepSlot * int(max_steps)
        self._slots = slot_array_type.from_address(int(hptr.value) + 64)

    def reset(self) -> None:
        self._header.exit_reason = 0
        self._header.gpu_done_step = 0

    @property
    def gpu_done_step(self) -> int:
        return int(self._header.gpu_done_step)

    @property
    def exit_reason(self) -> int:
        return int(self._header.exit_reason)

    def read_step(self, step_idx: int, bs: int) -> dict:
        slot = self._slots[int(step_idx)]
        w = self.width
        toks = slot.tokens
        eff = [int(slot.eff_counts[b]) for b in range(bs)]
        raw = [int(slot.raw_counts[b]) for b in range(bs)]
        vl = [int(slot.verify_lens[b]) for b in range(bs)]
        rows = [
            [int(toks[b * w + j]) for j in range(eff[b])]
            for b in range(bs)
        ]
        return {
            "tokens_by_req": rows,
            "eff_counts": eff,
            "raw_counts": raw,
            "verify_lens": vl,
            "verify_rows": int(slot.verify_rows),
            "tier_idx": int(slot.tier_idx),
            "min_margin": float(slot.min_margin),
        }

    def close(self) -> None:
        if self._host_ptr is not None:
            _lib().finfer_dspark_ring_free(self._host_ptr)
            self._host_ptr = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class DSparkPersistentGraph:
    """Single instantiated `cudaGraphCondTypeWhile` + `cudaGraphCondTypeSwitch` graph."""

    def __init__(
        self,
        *,
        g_draft_raw: int,
        g_branch_raws: list[int],
        conf: torch.Tensor,
        req_slots: torch.Tensor,
        stopped: torch.Tensor,
        tiers: torch.Tensor,
        tier_sps: torch.Tensor,
        force_tier_idx: torch.Tensor,
        selected_tier_out: torch.Tensor,
        out_tokens: torch.Tensor,
        raw_counts: torch.Tensor,
        eff_counts: torch.Tensor,
        verify_lens: torch.Tensor,
        out_margins: torch.Tensor,
        context_len: torch.Tensor,
        alloc_tokens: torch.Tensor,
        step_idx_dev: torch.Tensor,
        max_steps_dev: torch.Tensor,
        ring_dev_ptr: int,
        bs: int,
        gamma: int,
        width: int,
        stream: torch.cuda.Stream,
    ) -> None:
        n_tiers = len(g_branch_raws)
        branch_arr = (ctypes.c_void_p * n_tiers)(
            *[ctypes.c_void_p(int(g)) for g in g_branch_raws]
        )
        handle = ctypes.c_void_p()
        rc = _lib().finfer_dspark_persistent_graph_create(
            ctypes.c_void_p(int(g_draft_raw)),
            branch_arr,
            int(n_tiers),
            ctypes.c_void_p(conf.data_ptr()),
            ctypes.c_void_p(req_slots.data_ptr()),
            ctypes.c_void_p(stopped.data_ptr()),
            ctypes.c_void_p(tiers.data_ptr()),
            ctypes.c_void_p(tier_sps.data_ptr()),
            ctypes.c_void_p(force_tier_idx.data_ptr()),
            ctypes.c_void_p(selected_tier_out.data_ptr()),
            ctypes.c_void_p(out_tokens.data_ptr()),
            ctypes.c_void_p(raw_counts.data_ptr()),
            ctypes.c_void_p(eff_counts.data_ptr()),
            ctypes.c_void_p(verify_lens.data_ptr()),
            ctypes.c_void_p(out_margins.data_ptr()),
            ctypes.c_void_p(context_len.data_ptr()),
            ctypes.c_void_p(alloc_tokens.data_ptr()),
            ctypes.c_void_p(step_idx_dev.data_ptr()),
            ctypes.c_void_p(max_steps_dev.data_ptr()),
            ctypes.c_void_p(int(ring_dev_ptr)),
            int(bs),
            int(gamma),
            int(width),
            ctypes.c_void_p(int(stream.cuda_stream)),
            ctypes.byref(handle),
        )
        if rc != 0 or not handle.value:
            raise RuntimeError(f"finfer_dspark_persistent_graph_create failed with rc={rc}")
        self._handle: ctypes.c_void_p | None = handle
        self.device = conf.device

    def launch(self, stream: torch.cuda.Stream | None = None) -> None:
        if self._handle is None:
            raise RuntimeError("DSparkPersistentGraph is closed")
        st = torch.cuda.current_stream(self.device) if stream is None else stream
        rc = _lib().finfer_dspark_persistent_graph_launch(
            self._handle, ctypes.c_void_p(int(st.cuda_stream))
        )
        if rc != 0:
            raise RuntimeError(f"finfer_dspark_persistent_graph_launch failed with rc={rc}")

    def close(self) -> None:
        if self._handle is not None:
            _lib().finfer_dspark_persistent_graph_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
