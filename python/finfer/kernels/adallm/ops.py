"""Python bindings & adapters for AdaLLM SM89 NVFP4xFP8 GEMM/GEMV and FP8 KV Attention."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path

import torch
import torch.nn as nn

from finfer.kernels.adallm.cutedsl_ops import cutedsl_fp8_kv_append, cutedsl_fp8_quantize
from finfer.kernels.adallm.quant import pack_nvfp4_weights, quantize_fp8_e4m3_per_tensor

_LIB: ctypes.CDLL | None = None
_DEFAULT_SO = Path(__file__).resolve().with_name("libfinfer_adallm.so")


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if not _DEFAULT_SO.is_file():
        raise FileNotFoundError(
            f"Missing {_DEFAULT_SO}; build with bash /home/lzy/finfer-v2/scripts/build_adallm_kernels.sh"
        )
    lib = ctypes.CDLL(str(_DEFAULT_SO))
    lib.finfer_adallm_nvfp4_fp8_linear.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.finfer_adallm_nvfp4_fp8_linear.restype = ctypes.c_int

    lib.finfer_adallm_fp8_activation_quantize_v2.argtypes = (
        [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    )
    lib.finfer_adallm_fp8_activation_quantize_v2.restype = ctypes.c_int

    lib.finfer_adallm_fp8_paged_kv_append.argtypes = (
        [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    )
    lib.finfer_adallm_fp8_paged_kv_append.restype = ctypes.c_int

    lib.finfer_adallm_fp8_paged_decode_attention.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.finfer_adallm_fp8_paged_decode_attention.restype = ctypes.c_int

    lib.finfer_adallm_fp8_paged_prefill_attention.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.finfer_adallm_fp8_paged_prefill_attention.restype = ctypes.c_int
    _LIB = lib
    return lib


def nvfp4_fp8_linear(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    w_global_scale: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Computes `Out[M, N] = (X_fp8 * x_scale) @ (Dequant(W_nvfp4))^T` on SM89."""
    lib = _load_lib()
    m, k = x_fp8.shape
    n, k_half = w_packed.shape
    if k != k_half * 2:
        raise ValueError(f"K mismatch: x_fp8={k}, w_packed={k_half * 2}")
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x_fp8.device)
    stream_ptr = torch.cuda.current_stream(x_fp8.device).cuda_stream
    rc = lib.finfer_adallm_nvfp4_fp8_linear(
        x_fp8.data_ptr(),
        x_scale.data_ptr(),
        w_packed.data_ptr(),
        w_scale.data_ptr(),
        w_global_scale.data_ptr(),
        out.data_ptr(),
        int(m),
        int(n),
        int(k),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"finfer_adallm_nvfp4_fp8_linear failed with rc={rc}")
    return out


def quantize_fp8_e4m3_native(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the same dynamic per-tensor scale as the PyTorch reference."""
    elements = x.numel()
    if (
        x.device.type != "cuda" or x.dtype != torch.bfloat16 or not x.is_contiguous()
        or not elements or elements % 2 or x.data_ptr() % 4
    ):
        return quantize_fp8_e4m3_per_tensor(x)
    out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    workspace = torch.empty(1 + 96, dtype=torch.float32, device=x.device)
    rc = _load_lib().finfer_adallm_fp8_activation_quantize_v2(
        x.data_ptr(), out.data_ptr(), workspace.data_ptr(), workspace.numel(), elements // 2,
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"finfer_adallm_fp8_activation_quantize failed with rc={rc}")
    return out, workspace[0]


def fp8_paged_kv_append(
    k: torch.Tensor,
    v: torch.Tensor,
    cache: torch.Tensor,
    batch_indices: torch.Tensor,
    positions: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    *,
    scratch_page_id: int = -1,
) -> None:
    """Append contiguous BF16 K/V as saturating E4M3 in NHD layout, with unit scales."""
    rows, heads, dim = k.shape
    if (
        dim != 128 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16
        or v.shape != k.shape or not k.is_contiguous() or not v.is_contiguous()
        or cache.dtype != torch.float8_e4m3fn or not cache.is_contiguous()
        or cache.ndim != 5 or cache.shape[1] != 2 or cache.shape[-2:] != (heads, dim)
        or k.data_ptr() % 4 or v.data_ptr() % 4 or cache.data_ptr() % 2
    ):
        raise ValueError("AdaLLM KV append requires aligned BF16 inputs and FP8 NHD pages with head_dim=128")
    if rows == 0:
        return

    rc = _load_lib().finfer_adallm_fp8_paged_kv_append(
        k.data_ptr(), v.data_ptr(), cache.data_ptr(), batch_indices.data_ptr(), positions.data_ptr(),
        kv_indices.data_ptr(), kv_indptr.data_ptr(), rows, heads, cache.shape[2], scratch_page_id,
        torch.cuda.current_stream(k.device).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"finfer_adallm_fp8_paged_kv_append failed with rc={rc}")


class FP8KVAttentionWorkspace:
    """Pre-allocated static Split-KV reduction workspace (100% CUDA Graph safe)."""

    def __init__(
        self,
        max_batch: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int = 128,
        num_splits: int = 8,
        device: str | torch.device = "cuda",
    ) -> None:
        gqa_group = num_qo_heads // num_kv_heads
        self.ws_o = torch.empty(
            (max_batch, num_kv_heads, num_splits, gqa_group, head_dim),
            dtype=torch.float32,
            device=device,
        )
        self.ws_lse = torch.empty(
            (max_batch, num_kv_heads, num_splits, gqa_group),
            dtype=torch.float32,
            device=device,
        )


def fp8_paged_decode_attention(
    q: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    *,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    sm_scale: float | None = None,
    workspace: FP8KVAttentionWorkspace | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Runs SM89 Split-KV paged decode attention over `float8_e4m3fn` NHD KV cache."""
    lib = _load_lib()
    b, num_qo_heads, head_dim = q.shape
    _, _, page_size, num_kv_heads, kv_head_dim = kv_cache_fp8.shape
    if head_dim != kv_head_dim:
        raise ValueError(f"head_dim mismatch: q={head_dim}, kv={kv_head_dim}")
    if workspace is None:
        workspace = FP8KVAttentionWorkspace(
            b, num_qo_heads, num_kv_heads, head_dim=head_dim, device=q.device
        )
    if out is None:
        out = torch.empty_like(q, dtype=torch.bfloat16)
    scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)
    stream_ptr = torch.cuda.current_stream(q.device).cuda_stream
    rc = lib.finfer_adallm_fp8_paged_decode_attention(
        q.data_ptr(),
        kv_cache_fp8.data_ptr(),
        kv_indptr.data_ptr(),
        kv_indices.data_ptr(),
        kv_last_page_len.data_ptr(),
        float(k_scale),
        float(v_scale),
        float(scale),
        workspace.ws_o.data_ptr(),
        workspace.ws_lse.data_ptr(),
        out.data_ptr(),
        int(b),
        int(num_qo_heads),
        int(num_kv_heads),
        int(head_dim),
        int(page_size),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"finfer_adallm_fp8_paged_decode_attention failed with rc={rc}")
    return out


def fp8_paged_prefill_attention(
    q: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    *,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    sm_scale: float | None = None,
    max_q_len: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Runs SM89 FP8 Tensor Core causal paged prefill attention over `float8_e4m3fn` NHD KV cache."""
    lib = _load_lib()
    _, num_qo_heads, head_dim = q.shape
    _, _, page_size, num_kv_heads, kv_head_dim = kv_cache_fp8.shape
    if head_dim != kv_head_dim:
        raise ValueError(f"head_dim mismatch: q={head_dim}, kv={kv_head_dim}")
    b = int(qo_indptr.numel()) - 1
    if max_q_len is None:
        max_q_len = int((qo_indptr[1:] - qo_indptr[:-1]).max().item()) if b > 0 else 0
    if out is None:
        out = torch.empty_like(q, dtype=torch.bfloat16)
    if b <= 0 or max_q_len <= 0:
        return out
    scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)
    stream_ptr = torch.cuda.current_stream(q.device).cuda_stream
    rc = lib.finfer_adallm_fp8_paged_prefill_attention(
        q.data_ptr(),
        kv_cache_fp8.data_ptr(),
        qo_indptr.data_ptr(),
        kv_indptr.data_ptr(),
        kv_indices.data_ptr(),
        kv_last_page_len.data_ptr(),
        float(k_scale),
        float(v_scale),
        float(scale),
        out.data_ptr(),
        int(b),
        int(max_q_len),
        int(num_qo_heads),
        int(num_kv_heads),
        int(head_dim),
        int(page_size),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"finfer_adallm_fp8_paged_prefill_attention failed with rc={rc}")
    return out


class AdaLLMNVFP4LinearAdapter(nn.Module):
    """Drop-in LinearAdapter storing NVFP4 weights and executing `NVFP4 x FP8` on SM89."""

    def __init__(
        self,
        weight_bf16: torch.Tensor | None = None,
        *,
        bias: torch.Tensor | None = None,
        act_scale: float | None = None,
        w_packed: torch.Tensor | None = None,
        w_scale: torch.Tensor | None = None,
        w_gscale: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if w_packed is not None and w_scale is not None and w_gscale is not None:
            packed, scale, gscale = w_packed.contiguous(), w_scale.contiguous(), w_gscale.float().reshape(())
            out_features, in_features = int(packed.shape[0]), int(packed.shape[1]) * 2
            dev = packed.device
        elif weight_bf16 is not None:
            packed, scale, gscale = pack_nvfp4_weights(weight_bf16)
            out_features, in_features = int(weight_bf16.shape[0]), int(weight_bf16.shape[1])
            dev = weight_bf16.device
        else:
            raise ValueError("Provide either `weight_bf16` or (`w_packed`, `w_scale`, `w_gscale`)")

        self.out_features, self.in_features = out_features, in_features
        self.register_buffer("w_packed", packed, persistent=False)
        self.register_buffer("w_scale", scale, persistent=False)
        self.register_buffer("w_gscale", gscale, persistent=False)
        if bias is not None:
            self.register_buffer("bias", bias.to(dtype=torch.bfloat16, device=dev), persistent=False)
        else:
            self.bias: torch.Tensor | None = None
        if act_scale is not None:
            self.register_buffer(
                "static_act_scale",
                torch.tensor(float(act_scale), dtype=torch.float32, device=dev),
                persistent=False,
            )
        else:
            self.static_act_scale: torch.Tensor | None = None

    @classmethod
    def from_packed(
        cls,
        w_packed: torch.Tensor,
        w_scale: torch.Tensor,
        w_gscale_mul: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        act_scale: float | None = None,
    ) -> AdaLLMNVFP4LinearAdapter:
        """Wraps pre-packed NVFP4 tensors using multiplicative global scale (`w ≈ e2m1 * w_scale * w_gscale_mul`)."""
        return cls(
            None,
            bias=bias,
            act_scale=act_scale,
            w_packed=w_packed,
            w_scale=w_scale,
            w_gscale=w_gscale_mul,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if self.static_act_scale is not None:
            x_fp8, x_scale = cutedsl_fp8_quantize(x_2d, self.static_act_scale)
        else:
            x_fp8, x_scale = quantize_fp8_e4m3_native(x_2d)
        out = nvfp4_fp8_linear(x_fp8, x_scale, self.w_packed, self.w_scale, self.w_gscale)
        if self.bias is not None:
            out = out + self.bias
        return out.view(*orig_shape[:-1], self.out_features)


__all__ = [
    "AdaLLMNVFP4LinearAdapter",
    "FP8KVAttentionWorkspace",
    "cutedsl_fp8_kv_append",
    "cutedsl_fp8_quantize",
    "fp8_paged_decode_attention",
    "fp8_paged_kv_append",
    "fp8_paged_prefill_attention",
    "nvfp4_fp8_linear",
]
