from __future__ import annotations

import math
from pathlib import Path
import sys

_PYTHON_ROOT = str(Path(__file__).resolve().parents[1] / "python")
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

import pytest
import torch
import torch.nn.functional as F

from finfer.kernels.adallm import (
    AdaLLMNVFP4LinearAdapter,
    FP8KVAttentionWorkspace,
    cutedsl_fp8_kv_append,
    cutedsl_fp8_quantize,
    dequant_nvfp4_ref,
    fp8_paged_decode_attention,
    fp8_paged_prefill_attention,
    nvfp4_fp8_linear,
    pack_nvfp4_weights,
    quantize_fp8_e4m3_per_tensor,
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    return float((torch.linalg.norm(af - bf) / torch.linalg.norm(bf).clamp(min=1e-12)).item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [1, 2, 4, 8, 16, 64, 256, 512])
@pytest.mark.parametrize(
    "n,k",
    [
        (4096, 1024),
        (1024, 2048),
        (6144, 1024),
        (1024, 3072),
        (4096, 4096),
    ],
)
def test_nvfp4_fp8_linear_parity_decode_and_prefill(m: int, n: int, k: int) -> None:
    torch.manual_seed(42 + m + n + k)
    x_bf16 = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.5
    w_bf16 = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.05

    w_packed, w_scale, w_gscale = pack_nvfp4_weights(w_bf16)
    x_fp8, x_scale = quantize_fp8_e4m3_per_tensor(x_bf16)

    out = nvfp4_fp8_linear(x_fp8, x_scale, w_packed, w_scale, w_gscale)
    torch.cuda.synchronize()
    assert out.shape == (m, n)
    assert out.dtype == torch.bfloat16
    assert out.isfinite().all()

    # Exact dequantized reference over quantized FP8 activation & NVFP4 weight
    w_deq = dequant_nvfp4_ref(w_packed, w_scale, w_gscale, dtype=torch.float32)
    x_deq = x_fp8.float() * x_scale.float()
    ref = x_deq @ w_deq.t()

    cos = _cos_sim(out, ref)
    rel = _rel_l2(out, ref)
    assert cos >= 0.998, f"M={m},N={n},K={k} cos={cos:.6f} < 0.998"
    assert rel <= 0.03, f"M={m},N={n},K={k} relL2={rel:.6f} > 0.03"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_adallm_nvfp4_linear_adapter_vs_bf16() -> None:
    torch.manual_seed(123)
    w = torch.randn(2048, 1024, dtype=torch.bfloat16, device="cuda") * 0.04
    bias = torch.randn(2048, dtype=torch.bfloat16, device="cuda") * 0.01
    x = torch.randn(4, 1024, dtype=torch.bfloat16, device="cuda")

    adapter = AdaLLMNVFP4LinearAdapter(w, bias=bias)
    out = adapter(x)
    ref = F.linear(x, w, bias)
    torch.cuda.synchronize()
    assert out.isfinite().all()
    assert _cos_sim(out, ref) >= 0.99


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cutedsl_fp8_quantize_and_kv_append_parity() -> None:
    torch.manual_seed(7)
    x = torch.randn(8, 1024, dtype=torch.bfloat16, device="cuda") * 2.0
    _, sc = quantize_fp8_e4m3_per_tensor(x)
    xq_cute, _ = cutedsl_fp8_quantize(x, sc)
    xq_ref, _ = quantize_fp8_e4m3_per_tensor(x)
    torch.cuda.synchronize()
    assert (xq_cute.float() - xq_ref.float()).abs().max().item() <= 1e-6

    num_pages, page_size, n_kv_heads, head_dim = 16, 16, 8, 128
    kv_cache = torch.zeros(
        (num_pages, 2, page_size, n_kv_heads, head_dim),
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    k = torch.randn(3, n_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
    v = torch.randn(3, n_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
    batch_idx = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    positions = torch.tensor([3, 19, 15], dtype=torch.int32, device="cuda")
    kv_indptr = torch.tensor([0, 1, 3, 4], dtype=torch.int32, device="cuda")
    kv_indices = torch.tensor([5, 2, 9, 11], dtype=torch.int32, device="cuda")

    cutedsl_fp8_kv_append(
        k,
        v,
        kv_cache,
        batch_idx,
        positions,
        kv_indices,
        kv_indptr,
        k_scale=0.1,
        v_scale=0.1,
    )
    torch.cuda.synchronize()
    # Token 1 -> batch 1, pos 19 -> page_slot = 1 + 1 = 2 (phys page 9), offset = 3
    k_rec = kv_cache[9, 0, 3].float() * 0.1
    v_rec = kv_cache[9, 1, 3].float() * 0.1
    assert _cos_sim(k_rec, k[1]) >= 0.995
    assert _cos_sim(v_rec, v[1]) >= 0.995


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("batch_size,seq_len", [(1, 64), (2, 512), (4, 512), (8, 2048), (8, 4096)])
def test_fp8_paged_decode_attention_parity(batch_size: int, seq_len: int) -> None:
    torch.manual_seed(99 + batch_size + seq_len)
    num_qo_heads = 16
    num_kv_heads = 8
    head_dim = 128
    page_size = 16
    pages_per_req = (seq_len + page_size - 1) // page_size
    total_pages = batch_size * pages_per_req

    kv_cache_fp8 = torch.zeros(
        (total_pages + 4, 2, page_size, num_kv_heads, head_dim),
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    # Random permuted page assignment to stress non-contiguous physical paging
    perm_pages = torch.randperm(total_pages + 4, dtype=torch.int32, device="cuda")[:total_pages]
    kv_indptr = torch.arange(
        0, batch_size * pages_per_req + 1, pages_per_req, dtype=torch.int32, device="cuda"
    )
    last_len = ((seq_len - 1) % page_size) + 1
    kv_last_page_len = torch.full((batch_size,), last_len, dtype=torch.int32, device="cuda")

    k_scale = 0.08
    v_scale = 0.08
    k_bf16 = torch.randn((batch_size, seq_len, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda") * 0.5
    v_bf16 = torch.randn((batch_size, seq_len, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda") * 0.5

    for b in range(batch_size):
        p0 = int(kv_indptr[b].item())
        for t in range(seq_len):
            phys = int(perm_pages[p0 + t // page_size].item())
            off = t % page_size
            kv_cache_fp8[phys, 0, off].copy_(
                (k_bf16[b, t].float() / k_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            )
            kv_cache_fp8[phys, 1, off].copy_(
                (v_bf16[b, t].float() / v_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            )

    q = torch.randn((batch_size, num_qo_heads, head_dim), dtype=torch.bfloat16, device="cuda") * 0.5
    ws = FP8KVAttentionWorkspace(batch_size, num_qo_heads, num_kv_heads, head_dim=head_dim)
    out = fp8_paged_decode_attention(
        q,
        kv_cache_fp8,
        kv_indptr,
        perm_pages,
        kv_last_page_len,
        k_scale=k_scale,
        v_scale=v_scale,
        workspace=ws,
    )
    torch.cuda.synchronize()
    assert out.isfinite().all()

    # Reference FP32 attention over exact dequantized FP8 KV pages
    refs = []
    sm_scale = 1.0 / math.sqrt(head_dim)
    gqa = num_qo_heads // num_kv_heads
    for b in range(batch_size):
        p0 = int(kv_indptr[b].item())
        pids = perm_pages[p0 : p0 + pages_per_req].to(torch.int64)
        k_seq = (kv_cache_fp8[pids, 0].reshape(-1, num_kv_heads, head_dim)[:seq_len].float() * k_scale)
        v_seq = (kv_cache_fp8[pids, 1].reshape(-1, num_kv_heads, head_dim)[:seq_len].float() * v_scale)
        k_seq = k_seq.repeat_interleave(gqa, dim=1)
        v_seq = v_seq.repeat_interleave(gqa, dim=1)
        scores = torch.einsum("hd,khd->hk", q[b].float(), k_seq) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        refs.append(torch.einsum("hk,khd->hd", probs, v_seq))
    ref = torch.stack(refs, dim=0)

    cos = _cos_sim(out, ref)
    max_abs = float((out.float() - ref).abs().max().item())
    assert cos >= 0.998, f"B={batch_size},ctx={seq_len} cos={cos:.6f} < 0.998"
    assert max_abs <= 0.03, f"B={batch_size},ctx={seq_len} max_abs={max_abs:.6f} > 0.03"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_adallm_cuda_graph_capture_and_replay() -> None:
    torch.manual_seed(2026)
    x_bf16 = torch.randn(4, 1024, dtype=torch.bfloat16, device="cuda") * 0.5
    x_fp8, x_sc = quantize_fp8_e4m3_per_tensor(x_bf16)
    w_packed, w_sc, w_gsc = pack_nvfp4_weights(
        torch.randn(4096, 1024, dtype=torch.bfloat16, device="cuda") * 0.05
    )
    out_gemv = torch.empty((4, 4096), dtype=torch.bfloat16, device="cuda")

    q = torch.randn(4, 16, 128, dtype=torch.bfloat16, device="cuda")
    kv_cache = torch.randint(0, 10, (32, 2, 16, 8, 128), dtype=torch.uint8, device="cuda").view(
        torch.float8_e4m3fn
    )
    kv_indptr = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int32, device="cuda")
    kv_indices = torch.arange(0, 8, dtype=torch.int32, device="cuda")
    kv_last = torch.full((4,), 16, dtype=torch.int32, device="cuda")
    ws = FP8KVAttentionWorkspace(4, 16, 8, head_dim=128)
    out_attn = torch.empty_like(q)

    # Warmup
    nvfp4_fp8_linear(x_fp8, x_sc, w_packed, w_sc, w_gsc, out=out_gemv)
    fp8_paged_decode_attention(
        q, kv_cache, kv_indptr, kv_indices, kv_last, k_scale=0.1, v_scale=0.1, workspace=ws, out=out_attn
    )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        nvfp4_fp8_linear(x_fp8, x_sc, w_packed, w_sc, w_gsc, out=out_gemv)
        fp8_paged_decode_attention(
            q, kv_cache, kv_indptr, kv_indices, kv_last, k_scale=0.1, v_scale=0.1, workspace=ws, out=out_attn
        )

    out_gemv_eager = nvfp4_fp8_linear(x_fp8, x_sc, w_packed, w_sc, w_gsc)
    out_attn_eager = fp8_paged_decode_attention(
        q, kv_cache, kv_indptr, kv_indices, kv_last, k_scale=0.1, v_scale=0.1, workspace=ws
    )
    out_gemv.zero_()
    out_attn.zero_()
    g.replay()
    torch.cuda.synchronize()

    assert torch.equal(out_gemv, out_gemv_eager)
    assert torch.equal(out_attn, out_attn_eager)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "batch_size,q_len,kv_len",
    [
        (1, 64, 64),
        (1, 256, 1024),
        (2, 512, 2048),
    ],
)
def test_fp8_paged_prefill_attention_parity(batch_size: int, q_len: int, kv_len: int) -> None:
    torch.manual_seed(314 + batch_size + q_len + kv_len)
    num_qo_heads = 16
    num_kv_heads = 8
    head_dim = 128
    page_size = 16
    pages_per_req = (kv_len + page_size - 1) // page_size
    total_pages = batch_size * pages_per_req

    kv_cache_fp8 = torch.zeros(
        (total_pages + 4, 2, page_size, num_kv_heads, head_dim),
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    perm_pages = torch.randperm(total_pages + 4, dtype=torch.int32, device="cuda")[:total_pages]
    kv_indptr = torch.arange(
        0, batch_size * pages_per_req + 1, pages_per_req, dtype=torch.int32, device="cuda"
    )
    last_len = ((kv_len - 1) % page_size) + 1
    kv_last_page_len = torch.full((batch_size,), last_len, dtype=torch.int32, device="cuda")
    qo_indptr = torch.arange(0, batch_size * q_len + 1, q_len, dtype=torch.int32, device="cuda")

    k_scale = 0.08
    v_scale = 0.08
    k_bf16 = torch.randn((batch_size, kv_len, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda") * 0.5
    v_bf16 = torch.randn((batch_size, kv_len, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda") * 0.5
    for b in range(batch_size):
        p0 = int(kv_indptr[b].item())
        for t in range(kv_len):
            phys = int(perm_pages[p0 + t // page_size].item())
            off = t % page_size
            kv_cache_fp8[phys, 0, off].copy_(
                (k_bf16[b, t].float() / k_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            )
            kv_cache_fp8[phys, 1, off].copy_(
                (v_bf16[b, t].float() / v_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            )

    q = torch.randn((batch_size * q_len, num_qo_heads, head_dim), dtype=torch.bfloat16, device="cuda") * 0.5
    out = fp8_paged_prefill_attention(
        q,
        kv_cache_fp8,
        qo_indptr,
        kv_indptr,
        perm_pages,
        kv_last_page_len,
        k_scale=k_scale,
        v_scale=v_scale,
        max_q_len=q_len,
    )
    torch.cuda.synchronize()
    assert out.isfinite().all()

    refs = []
    sm_scale = 1.0 / math.sqrt(head_dim)
    gqa = num_qo_heads // num_kv_heads
    causal_offset = kv_len - q_len
    q_pos = causal_offset + torch.arange(q_len, device="cuda")[:, None]
    k_pos = torch.arange(kv_len, device="cuda")[None, :]
    causal_mask = k_pos <= q_pos

    for b in range(batch_size):
        p0 = int(kv_indptr[b].item())
        pids = perm_pages[p0 : p0 + pages_per_req].to(torch.int64)
        k_seq = kv_cache_fp8[pids, 0].reshape(-1, num_kv_heads, head_dim)[:kv_len].float() * k_scale
        v_seq = kv_cache_fp8[pids, 1].reshape(-1, num_kv_heads, head_dim)[:kv_len].float() * v_scale
        k_seq = k_seq.repeat_interleave(gqa, dim=1)
        v_seq = v_seq.repeat_interleave(gqa, dim=1)
        qb = q[b * q_len : (b + 1) * q_len].float()
        scores = torch.einsum("qhd,khd->hqk", qb, k_seq) * sm_scale
        scores = scores.masked_fill(~causal_mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        refs.append(torch.einsum("hqk,khd->qhd", probs, v_seq))
    ref = torch.cat(refs, dim=0)

    cos = _cos_sim(out, ref)
    max_abs = float((out.float() - ref).abs().max().item())
    mean_abs = float((out.float() - ref).abs().mean().item())
    assert cos >= 0.995, f"B={batch_size},q={q_len},kv={kv_len} cos={cos:.6f} < 0.995"
    assert max_abs <= 0.08, f"B={batch_size},q={q_len},kv={kv_len} max_abs={max_abs:.6f} > 0.08"
    assert mean_abs <= 0.02, f"B={batch_size},q={q_len},kv={kv_len} mean_abs={mean_abs:.6f} > 0.02"
