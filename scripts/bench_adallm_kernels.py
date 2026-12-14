#!/usr/bin/env python3
"""Microbenchmark AdaLLM SM89 kernels (NVFP4xFP8 GEMM/GEMV & FP8 KV Attn) vs BF16 baselines."""

from __future__ import annotations

import sys
from pathlib import Path

_PYTHON_ROOT = str(Path(__file__).resolve().parents[1] / "python")
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

import flashinfer
import torch
import torch.nn.functional as F

from finfer.kernels.adallm import (
    FP8KVAttentionWorkspace,
    fp8_paged_decode_attention,
    nvfp4_fp8_linear,
    pack_nvfp4_weights,
    quantize_fp8_e4m3_per_tensor,
)


def _bench_us(fn, iters: int = 100, warmup: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return (start.elapsed_time(end) * 1000.0) / iters


def bench_gemm() -> None:
    print("=== NVFP4 x FP8 (AdaLLM SM89) vs PyTorch BF16 Linear ===")
    print(f"{'M':>5} {'N':>5} {'K':>5} | {'BF16(us)':>9} {'AdaLLM(us)':>10} {'Speedup':>8} | {'AdaLLM BW/TF':>14}")
    shapes = [
        (1, 4096, 1024),
        (4, 4096, 1024),
        (8, 4096, 1024),
        (1, 6144, 1024),
        (8, 6144, 1024),
        (64, 4096, 1024),
        (256, 4096, 1024),
        (512, 6144, 1024),
        (1024, 4096, 4096),
    ]
    for m, n, k in shapes:
        x_bf16 = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.5
        w_bf16 = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.05
        x_fp8, x_sc = quantize_fp8_e4m3_per_tensor(x_bf16)
        w_p, w_s, w_gs = pack_nvfp4_weights(w_bf16)
        out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")

        bf16_us = _bench_us(lambda: F.linear(x_bf16, w_bf16))
        ada_us = _bench_us(lambda: nvfp4_fp8_linear(x_fp8, x_sc, w_p, w_s, w_gs, out=out))
        speedup = bf16_us / ada_us
        if m <= 8:
            bytes_rw = w_p.numel() + w_s.numel() + x_fp8.numel() + out.numel() * 2
            metric = f"{bytes_rw / (ada_us * 1e3):6.1f} GB/s"
        else:
            flops = 2.0 * m * n * k
            metric = f"{flops / (ada_us * 1e6):6.1f} TFLOPS"
        print(f"{m:5d} {n:5d} {k:5d} | {bf16_us:9.2f} {ada_us:10.2f} {speedup:7.2f}x | {metric:>14}")


def bench_attn() -> None:
    print("\n=== FP8 KV Paged Decode Attention (AdaLLM SM89) vs BF16 FlashInfer ===")
    print(f"{'B':>3} {'Ctx':>5} | {'BF16_FI(us)':>11} {'AdaLLM_FP8(us)':>14} {'Speedup':>8} | {'KV Bytes Saved':>14}")
    ws_fi = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    page_size = 16
    num_qo_heads = 16
    num_kv_heads = 8
    head_dim = 128

    for b, ctx in [(1, 512), (4, 512), (8, 512), (1, 2048), (4, 2048), (8, 4096)]:
        pages_per_req = (ctx + page_size - 1) // page_size
        tot_pages = b * pages_per_req
        q = torch.randn(b, num_qo_heads, head_dim, dtype=torch.bfloat16, device="cuda")
        kv_bf16 = torch.randn(tot_pages, 2, page_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda")
        kv_fp8 = torch.empty_like(kv_bf16, dtype=torch.float8_e4m3fn)
        kv_fp8.copy_(kv_bf16.float().clamp(-448, 448).to(torch.float8_e4m3fn))

        indptr_h = torch.arange(0, tot_pages + 1, pages_per_req, dtype=torch.int32)
        indptr_d = indptr_h.cuda()
        indices_d = torch.arange(0, tot_pages, dtype=torch.int32, device="cuda")
        last_h = torch.full((b,), ((ctx - 1) % page_size) + 1, dtype=torch.int32)
        last_d = last_h.cuda()

        w_fi = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws_fi, kv_layout="NHD", use_tensor_cores=True)
        w_fi.plan(
            indptr_h,
            indices_d,
            last_h,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            pos_encoding_mode="NONE",
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )
        out_fi = torch.empty_like(q)
        out_ada = torch.empty_like(q)
        ws_ada = FP8KVAttentionWorkspace(b, num_qo_heads, num_kv_heads, head_dim=head_dim)

        fi_us = _bench_us(lambda: w_fi.run(q, kv_bf16, out=out_fi))
        ada_us = _bench_us(
            lambda: fp8_paged_decode_attention(
                q, kv_fp8, indptr_d, indices_d, last_d, k_scale=1.0, v_scale=1.0, workspace=ws_ada, out=out_ada
            )
        )
        kv_bf16_mb = kv_bf16.numel() * 2 / (1024**2)
        kv_fp8_mb = kv_fp8.numel() / (1024**2)
        print(
            f"{b:3d} {ctx:5d} | {fi_us:11.2f} {ada_us:14.2f} {fi_us / ada_us:7.2f}x | "
            f"{kv_bf16_mb:.1f}->{kv_fp8_mb:.1f} MB (2.0x)"
        )


if __name__ == "__main__":
    bench_gemm()
    bench_attn()
