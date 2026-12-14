"""CuTeDSL SM89 kernels for FP8 E4M3 activation quantization and paged KV append."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import torch


@cute.kernel
def _fp8_quantize_1d_kernel(
    x: cute.Tensor,
    out: cute.Tensor,
    inv_scale: cute.Float32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    base = (bidx * bdim + tidx) * 4
    n = x.shape[0]
    for k in cutlass.range_constexpr(4):
        idx = base + k
        if idx < n:
            val = cute.Float32(x[idx]) * inv_scale
            if val > 448.0:
                val = cute.Float32(448.0)
            if val < -448.0:
                val = cute.Float32(-448.0)
            out[idx] = cute.Float8E4M3FN(val)


@cute.jit
def _launch_fp8_quantize_1d(
    x: cute.Tensor,
    out: cute.Tensor,
    inv_scale: cute.Float32,
):
    n = x.shape[0]
    threads = 256
    blocks = (n + threads * 4 - 1) // (threads * 4)
    _fp8_quantize_1d_kernel(x, out, inv_scale).launch(
        grid=[blocks, 1, 1], block=[threads, 1, 1]
    )


@cute.kernel
def _fp8_kv_append_csr_kernel(
    k_in: cute.Tensor,       # [nnz, n_kv_heads * head_dim] bf16
    v_in: cute.Tensor,       # [nnz, n_kv_heads * head_dim] bf16
    kv_cache: cute.Tensor,   # [num_pages, 2, page_size, n_kv_heads * head_dim] float8_e4m3fn
    batch_idx: cute.Tensor,  # [nnz] int32
    positions: cute.Tensor,  # [nnz] int32
    kv_indices: cute.Tensor, # [max_pages] int32
    kv_indptr: cute.Tensor,  # [batch + 1] int32
    page_size: cute.Int32,
    k_inv_scale: cute.Float32,
    v_inv_scale: cute.Float32,
):
    tidx, _, _ = cute.arch.thread_idx()
    tok_idx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()

    nnz = k_in.shape[0]
    if tok_idx < nnz:
        b = batch_idx[tok_idx]
        pos = positions[tok_idx]
        page_slot = kv_indptr[b] + (pos // page_size)
        phys_page = kv_indices[page_slot]
        page_off = pos % page_size

        dim = k_in.shape[1]
        c = tidx
        while c < dim:
            kv_val = cute.Float32(k_in[tok_idx, c]) * k_inv_scale
            if kv_val > 448.0:
                kv_val = cute.Float32(448.0)
            if kv_val < -448.0:
                kv_val = cute.Float32(-448.0)
            kv_cache[phys_page, 0, page_off, c] = cute.Float8E4M3FN(kv_val)

            vv_val = cute.Float32(v_in[tok_idx, c]) * v_inv_scale
            if vv_val > 448.0:
                vv_val = cute.Float32(448.0)
            if vv_val < -448.0:
                vv_val = cute.Float32(-448.0)
            kv_cache[phys_page, 1, page_off, c] = cute.Float8E4M3FN(vv_val)
            c += bdim


@cute.jit
def _launch_fp8_kv_append_csr(
    k_in: cute.Tensor,
    v_in: cute.Tensor,
    kv_cache: cute.Tensor,
    batch_idx: cute.Tensor,
    positions: cute.Tensor,
    kv_indices: cute.Tensor,
    kv_indptr: cute.Tensor,
    page_size: cute.Int32,
    k_inv_scale: cute.Float32,
    v_inv_scale: cute.Float32,
):
    nnz = k_in.shape[0]
    if nnz > 0:
        _fp8_kv_append_csr_kernel(
            k_in,
            v_in,
            kv_cache,
            batch_idx,
            positions,
            kv_indices,
            kv_indptr,
            page_size,
            k_inv_scale,
            v_inv_scale,
        ).launch(grid=[nnz, 1, 1], block=[256, 1, 1])


def cutedsl_fp8_quantize(
    x: torch.Tensor,
    scale: float | torch.Tensor = 1.0,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes `x` (BF16/FP16) into `float8_e4m3fn` using CuTeDSL on SM89."""
    x_c = x.contiguous()
    if isinstance(scale, torch.Tensor):
        s_val = float(scale.item())
        s_t = scale.to(dtype=torch.float32, device=x.device)
    else:
        s_val = float(scale)
        s_t = torch.tensor(s_val, dtype=torch.float32, device=x.device)
    inv_scale = 1.0 / max(s_val, 1e-12)
    if out is None:
        out = torch.empty(x_c.shape, dtype=torch.float8_e4m3fn, device=x_c.device)
    x_1d = x_c.view(-1)
    out_1d = out.view(-1)
    _launch_fp8_quantize_1d(from_dlpack(x_1d), from_dlpack(out_1d), float(inv_scale))
    return out, s_t


def cutedsl_fp8_kv_append(
    k: torch.Tensor,
    v: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    batch_indices: torch.Tensor,
    positions: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    *,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> None:
    """Fused BF16 -> FP8 E4M3 quantization and NHD paged KV cache append via CuTeDSL."""
    nnz = int(k.shape[0])
    if nnz == 0:
        return
    num_pages, two, page_size, n_kv_heads, head_dim = kv_cache_fp8.shape
    assert two == 2
    dim = n_kv_heads * head_dim
    k_2d = k.contiguous().view(nnz, dim)
    v_2d = v.contiguous().view(nnz, dim)
    kv_4d = kv_cache_fp8.view(num_pages, 2, page_size, dim)
    _launch_fp8_kv_append_csr(
        from_dlpack(k_2d),
        from_dlpack(v_2d),
        from_dlpack(kv_4d),
        from_dlpack(batch_indices),
        from_dlpack(positions),
        from_dlpack(kv_indices),
        from_dlpack(kv_indptr),
        int(page_size),
        1.0 / max(float(k_scale), 1e-12),
        1.0 / max(float(v_scale), 1e-12),
    )
