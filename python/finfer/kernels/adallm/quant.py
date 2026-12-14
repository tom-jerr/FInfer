"""NVFP4 (E2M1 + FP8 E4M3 block-16 + FP32 global scale) & FP8 E4M3 packing utilities."""

from __future__ import annotations

import torch

_E2M1_MAGS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_FP8_E4M3_MAX = 448.0
_FP4_E2M1_MAX = 6.0


def pack_nvfp4_weights(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packs `[N, K]` weights into NVFP4 `(w_packed_u8, w_block_scale_fp8, w_global_scale_f32)`.

    Format matches NVIDIA ModelOpt / AdaLLM NVFP4:
      - `w_packed`: `uint8` `[N, K // 2]`, low nibble = even col, high nibble = odd col
      - `w_block_scale`: `float8_e4m3fn` `[N, K // 16]` (micro-block size 16 along K)
      - `w_global_scale`: `float32` scalar tensor (`w ≈ e2m1 * block_scale * global_scale`)
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape {tuple(weight.shape)}")
    n, k = weight.shape
    if k % 32 != 0:
        raise ValueError(f"K={k} must be a multiple of 32 for SM89 NVFP4 kernels")

    w_f = weight.detach().float()
    global_amax = w_f.abs().amax().clamp(min=1e-12)
    w_global_scale = (global_amax / (_FP4_E2M1_MAX * _FP8_E4M3_MAX)).to(torch.float32)

    w_blocks = w_f.view(n, k // 16, 16)
    block_amax = w_blocks.abs().amax(dim=-1)
    s_blk = (block_amax / (_FP4_E2M1_MAX * w_global_scale)).clamp(max=_FP8_E4M3_MAX)
    w_block_scale = s_blk.to(torch.float8_e4m3fn)

    eff_scale = (w_block_scale.float() * w_global_scale).clamp(min=1e-12)
    normed = w_blocks / eff_scale.unsqueeze(-1)

    abs_n = normed.abs()
    mag_code = torch.zeros_like(abs_n, dtype=torch.uint8)
    for thresh in _E2M1_BOUNDS:
        mag_code += (abs_n > thresh).to(torch.uint8)
    sign_bit = ((normed < 0) & (mag_code > 0)).to(torch.uint8) << 3
    codes = (sign_bit | mag_code).view(n, k)

    even = codes[:, 0::2]
    odd = codes[:, 1::2]
    w_packed = (even | (odd << 4)).contiguous()
    return w_packed, w_block_scale.contiguous(), w_global_scale


def dequant_nvfp4_ref(
    w_packed: torch.Tensor,
    w_block_scale: torch.Tensor,
    w_global_scale: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact reference dequantization of NVFP4 packed weights to `[N, K]`."""
    n, k_half = w_packed.shape
    k = k_half * 2
    dev = w_packed.device

    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
        device=dev,
    )
    even_codes = (w_packed & 0x0F).to(torch.int64)
    odd_codes = ((w_packed >> 4) & 0x0F).to(torch.int64)

    unpacked = torch.empty((n, k), dtype=torch.float32, device=dev)
    unpacked[:, 0::2] = lut[even_codes]
    unpacked[:, 1::2] = lut[odd_codes]

    scales = (w_block_scale.float() * w_global_scale.float()).unsqueeze(-1)
    out = (unpacked.view(n, k // 16, 16) * scales).view(n, k)
    return out.to(dtype)


def quantize_fp8_e4m3_per_tensor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference per-tensor dynamic quantization into `(x_fp8_e4m3fn, scale_f32)`."""
    x_f = x.float()
    amax = x_f.abs().amax().clamp(min=1e-12)
    scale = (amax / _FP8_E4M3_MAX).to(torch.float32)
    x_q = (x_f / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return x_q, scale
