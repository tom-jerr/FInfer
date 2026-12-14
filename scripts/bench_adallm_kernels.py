#!/usr/bin/env python3
"""Roofline microbenchmark for AdaLLM SM89 kernels split into DECODE and PREFILL."""

from __future__ import annotations

import argparse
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
    fp8_paged_prefill_attention,
    nvfp4_fp8_linear,
    pack_nvfp4_weights,
    quantize_fp8_e4m3_per_tensor,
)

MODEL_PROFILES: dict[str, dict[str, object]] = {
    "qwen3-4b": {
        "label": "Qwen3-4B-NVFP4 (hidden=2560, int=9728, QO=32, KV=8, GQA=4)",
        "num_qo_heads": 32,
        "num_kv_heads": 8,
        "head_dim": 128,
        "linear_shapes": [
            ("qkv_proj", 6144, 2560),
            ("o_proj", 2560, 4096),
            ("gate_up_proj", 19456, 2560),
            ("down_proj", 2560, 9728),
        ],
    },
    "qwen3-0.6b": {
        "label": "Qwen3-0.6B (hidden=1024, int=3072, QO=16, KV=8, GQA=2)",
        "num_qo_heads": 16,
        "num_kv_heads": 8,
        "head_dim": 128,
        "linear_shapes": [
            ("qkv_proj", 4096, 1024),
            ("o_proj", 1024, 2048),
            ("gate_up_proj", 6144, 1024),
            ("down_proj", 1024, 3072),
        ],
    },
}


def _bench_us(
    fn,
    *,
    iters: int = 80,
    warmup: int = 20,
    flush_buf: torch.Tensor | None = None,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if flush_buf is None:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return (start.elapsed_time(end) * 1000.0) / iters

    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for s, e in events:
        flush_buf.zero_()
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return sum(s.elapsed_time(e) for s, e in events) * 1000.0 / iters


def measure_l1_ceilings() -> tuple[float, float, float]:
    x16 = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
    w16 = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
    for _ in range(12):
        torch.mm(x16, w16)
    torch.cuda.synchronize()

    a = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    b = torch.empty_like(a)
    t_copy_us = _bench_us(lambda: b.copy_(a), iters=30, warmup=10)
    dram_bw_gbs = 512e6 / (t_copy_us * 1e-6) / 1e9

    t16_us = _bench_us(lambda: torch.mm(x16, w16), iters=20, warmup=5)
    bf16_tc_tflops = (2.0 * 4096**3) / (t16_us * 1e-6) / 1e12

    x8 = x16.to(torch.float8_e4m3fn)
    w8 = w16.to(torch.float8_e4m3fn).t()
    sa = torch.ones(1, dtype=torch.float32, device="cuda")
    t8_us = _bench_us(
        lambda: torch._scaled_mm(x8, w8, scale_a=sa, scale_b=sa, out_dtype=torch.bfloat16),
        iters=20,
        warmup=5,
    )
    fp8_tc_tflops = (2.0 * 4096**3) / (t8_us * 1e-6) / 1e12
    return dram_bw_gbs, bf16_tc_tflops, fp8_tc_tflops


def bench_decode(profile: dict[str, object], dram_bw_gbs: float, flush_buf: torch.Tensor | None) -> None:
    label = str(profile["label"])
    linear_shapes: list[tuple[str, int, int]] = profile["linear_shapes"]  # type: ignore[assignment]
    num_qo_heads = int(profile["num_qo_heads"])  # type: ignore[arg-type]
    num_kv_heads = int(profile["num_kv_heads"])  # type: ignore[arg-type]
    head_dim = int(profile["head_dim"])  # type: ignore[arg-type]

    print(f"\n================ DECODE (Memory-Bandwidth Bound, {label}) ================")
    print(f"L1 Sustained DRAM Bandwidth Ceiling: {dram_bw_gbs:.1f} GB/s")
    print("\n--- [Decode] NVFP4 x FP8 Linear (M<=4 GEMV, M=8 TC) vs PyTorch BF16 ---")
    print(
        f"{'Op':>12} {'M':>3} {'N':>5} {'K':>5} | {'BF16(us)':>9} {'AdaLLM(us)':>10} {'Speedup':>8} | {'BW(GB/s)':>9} {'%L1_BW':>7}"
    )
    for m in [1, 2, 4, 8]:
        for name, n, k in linear_shapes:
            x_bf16 = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.5
            w_bf16 = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.05
            x_fp8, x_sc = quantize_fp8_e4m3_per_tensor(x_bf16)
            w_p, w_s, w_gs = pack_nvfp4_weights(w_bf16)
            out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")

            bf16_us = _bench_us(lambda: F.linear(x_bf16, w_bf16), flush_buf=flush_buf)
            ada_us = _bench_us(
                lambda: nvfp4_fp8_linear(x_fp8, x_sc, w_p, w_s, w_gs, out=out),
                flush_buf=flush_buf,
            )
            bytes_rw = w_p.numel() + w_s.numel() + x_fp8.numel() + out.numel() * 2
            bw = bytes_rw / (ada_us * 1e3)
            pct = 100.0 * bw / dram_bw_gbs
            print(
                f"{name:>12} {m:3d} {n:5d} {k:5d} | {bf16_us:9.2f} {ada_us:10.2f} {bf16_us / ada_us:7.2f}x | {bw:8.1f} {pct:6.1f}%"
            )

    print("\n--- [Decode] FP8 KV Paged Split-KV Attention vs BF16 FlashInfer ---")
    print(
        f"{'B':>3} {'Ctx':>5} | {'FI_BF16(us)':>11} {'AdaLLM_FP8(us)':>14} {'Speedup':>8} | {'BW(GB/s)':>9} {'%L1_BW':>7} | {'KV_Mem':>15}"
    )
    ws_fi = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    page_size = 16

    for b, ctx in [(1, 512), (2, 512), (4, 512), (8, 512), (1, 2048), (4, 2048), (8, 4096)]:
        pages_per_req = (ctx + page_size - 1) // page_size
        tot_pages = b * pages_per_req
        q = torch.randn(b, num_qo_heads, head_dim, dtype=torch.bfloat16, device="cuda")
        kv_bf16 = torch.randn(tot_pages, 2, page_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda")
        kv_fp8 = kv_bf16.float().clamp(-448, 448).to(torch.float8_e4m3fn)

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

        fi_us = _bench_us(lambda: w_fi.run(q, kv_bf16, out=out_fi), flush_buf=flush_buf)
        ada_us = _bench_us(
            lambda: fp8_paged_decode_attention(
                q, kv_fp8, indptr_d, indices_d, last_d, k_scale=1.0, v_scale=1.0, workspace=ws_ada, out=out_ada
            ),
            flush_buf=flush_buf,
        )
        bytes_rw = kv_fp8.numel() + q.numel() * 2 + out_ada.numel() * 2
        bw = bytes_rw / (ada_us * 1e3)
        pct = 100.0 * bw / dram_bw_gbs
        kv_bf16_mb = kv_bf16.numel() * 2 / (1024**2)
        kv_fp8_mb = kv_fp8.numel() / (1024**2)
        print(
            f"{b:3d} {ctx:5d} | {fi_us:11.2f} {ada_us:14.2f} {fi_us / ada_us:7.2f}x | {bw:8.1f} {pct:6.1f}% | "
            f"{kv_bf16_mb:4.1f}->{kv_fp8_mb:4.1f} MB"
        )


def bench_prefill(
    profile: dict[str, object], fp8_tc_tflops: float, bf16_tc_tflops: float, flush_buf: torch.Tensor | None
) -> None:
    label = str(profile["label"])
    linear_shapes: list[tuple[str, int, int]] = profile["linear_shapes"]  # type: ignore[assignment]
    num_qo_heads = int(profile["num_qo_heads"])  # type: ignore[arg-type]
    num_kv_heads = int(profile["num_kv_heads"])  # type: ignore[arg-type]
    head_dim = int(profile["head_dim"])  # type: ignore[arg-type]

    print(f"\n================ PREFILL (FP8 Tensor Core Bound, {label}) ================")
    print(f"L1 Empirical Tensor Core Ceilings: BF16={bf16_tc_tflops:.1f} TFLOPS | FP8={fp8_tc_tflops:.1f} TFLOPS")
    print("\n--- [Prefill] NVFP4 x FP8 Tensor Core GEMM vs PyTorch BF16 Linear ---")
    print(
        f"{'Op':>12} {'M':>4} {'N':>5} {'K':>5} | {'BF16(us)':>9} {'AdaLLM(us)':>10} {'Speedup':>8} | {'TFLOPS':>7} {'%L1_FP8':>8}"
    )

    prefill_cases: list[tuple[str, int, int, int]] = []
    for m in [64, 256, 512]:
        for name, n, k in linear_shapes:
            prefill_cases.append((name, m, n, k))
    prefill_cases.append(("large_4k", 1024, 4096, 4096))

    for name, m, n, k in prefill_cases:
        x_bf16 = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.5
        w_bf16 = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.05
        x_fp8, x_sc = quantize_fp8_e4m3_per_tensor(x_bf16)
        w_p, w_s, w_gs = pack_nvfp4_weights(w_bf16)
        out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")

        bf16_us = _bench_us(lambda: F.linear(x_bf16, w_bf16), iters=60, warmup=15, flush_buf=flush_buf)
        ada_us = _bench_us(
            lambda: nvfp4_fp8_linear(x_fp8, x_sc, w_p, w_s, w_gs, out=out),
            iters=60,
            warmup=15,
            flush_buf=flush_buf,
        )
        tflops = (2.0 * m * n * k) / (ada_us * 1e6)
        pct = 100.0 * tflops / fp8_tc_tflops
        print(
            f"{name:>12} {m:4d} {n:5d} {k:5d} | {bf16_us:9.2f} {ada_us:10.2f} {bf16_us / ada_us:7.2f}x | {tflops:7.2f} {pct:7.1f}%"
        )

    print("\n--- [Prefill] FP8 Tensor Core Paged Attention vs BF16 FlashInfer ---")
    print(
        f"{'B':>2} {'Q_len':>6} {'KV_len':>6} | {'FI_BF16(us)':>11} {'AdaLLM_FP8(us)':>14} {'Speedup':>8} | {'TFLOPS':>7} {'%L1_FP8':>8}"
    )
    ws_fi = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    page_size = 16

    for b, q_len, kv_len in [(1, 256, 512), (1, 512, 512), (1, 512, 2048), (2, 512, 2048), (1, 1024, 4096)]:
        pages_per_req = (kv_len + page_size - 1) // page_size
        tot_pages = b * pages_per_req
        q = torch.randn(b * q_len, num_qo_heads, head_dim, dtype=torch.bfloat16, device="cuda")
        kv_bf16 = torch.randn(tot_pages, 2, page_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda")
        kv_fp8 = kv_bf16.float().clamp(-448, 448).to(torch.float8_e4m3fn)

        qo_indptr_h = torch.arange(0, b * q_len + 1, q_len, dtype=torch.int32)
        qo_indptr_d = qo_indptr_h.cuda()
        kv_indptr_h = torch.arange(0, tot_pages + 1, pages_per_req, dtype=torch.int32)
        kv_indptr_d = kv_indptr_h.cuda()
        indices_d = torch.arange(0, tot_pages, dtype=torch.int32, device="cuda")
        last_h = torch.full((b,), ((kv_len - 1) % page_size) + 1, dtype=torch.int32)
        last_d = last_h.cuda()

        w_fi = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws_fi, kv_layout="NHD")
        w_fi.plan(
            qo_indptr_h,
            kv_indptr_h,
            indices_d,
            last_h,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            causal=True,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )
        out_fi = torch.empty_like(q)
        out_ada = torch.empty_like(q)

        fi_us = _bench_us(lambda: w_fi.run(q, kv_bf16, out=out_fi), iters=60, warmup=15, flush_buf=flush_buf)
        ada_us = _bench_us(
            lambda: fp8_paged_prefill_attention(
                q,
                kv_fp8,
                qo_indptr_d,
                kv_indptr_d,
                indices_d,
                last_d,
                k_scale=1.0,
                v_scale=1.0,
                max_q_len=q_len,
                out=out_ada,
            ),
            iters=60,
            warmup=15,
            flush_buf=flush_buf,
        )
        valid_pairs = q_len * kv_len - (q_len * (q_len - 1)) // 2
        flops = 4.0 * b * valid_pairs * num_qo_heads * head_dim
        tflops = flops / (ada_us * 1e6)
        pct = 100.0 * tflops / fp8_tc_tflops
        print(
            f"{b:2d} {q_len:6d} {kv_len:6d} | {fi_us:11.2f} {ada_us:14.2f} {fi_us / ada_us:7.2f}x | {tflops:7.2f} {pct:7.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Roofline microbenchmark for AdaLLM SM89 kernels.")
    parser.add_argument("--model", choices=sorted(MODEL_PROFILES), default="qwen3-4b")
    parser.add_argument("--cold-l2", action="store_true", help="Flush a 48 MB buffer before each timed iteration.")
    args = parser.parse_args()

    profile = MODEL_PROFILES[args.model]
    flush_buf = torch.empty(48 * 1024 * 1024, dtype=torch.uint8, device="cuda") if args.cold_l2 else None
    mode = "COLD-L2 (48 MB flush)" if args.cold_l2 else "WARM-L2"
    print(f"Benchmark Cache Mode: {mode} | Target: {profile['label']}")

    dram_bw_gbs, bf16_tc_tflops, fp8_tc_tflops = measure_l1_ceilings()
    bench_decode(profile, dram_bw_gbs, flush_buf)
    bench_prefill(profile, fp8_tc_tflops, bf16_tc_tflops, flush_buf)


if __name__ == "__main__":
    main()
