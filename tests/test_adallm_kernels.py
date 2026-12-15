from __future__ import annotations

import json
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
def test_native_fp8_kv_append_paged_and_graph_safe() -> None:
    from finfer.kernels.adallm import fp8_paged_kv_append

    torch.manual_seed(123)
    device = "cuda"
    keys = torch.randn(4, 2, 128, device=device, dtype=torch.bfloat16) * 200
    values = -keys
    cache = torch.zeros(4, 2, 16, 2, 128, device=device, dtype=torch.float8_e4m3fn)
    batch = torch.tensor([0, 0, 1, 2], dtype=torch.int32, device=device)
    positions = torch.tensor([15, 16, 2, 0], dtype=torch.int32, device=device)
    indptr = torch.tensor([0, 2, 3, 4], dtype=torch.int32, device=device)
    indices = torch.tensor([2, 0, 1, 3], dtype=torch.int32, device=device)

    def append() -> None:
        fp8_paged_kv_append(keys, values, cache, batch, positions, indices, indptr,
                            scratch_page_id=3)

    append()
    before = torch.cuda.memory_allocated()
    append()
    assert torch.cuda.memory_allocated() == before
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        append()
    cache.zero_()
    before = torch.cuda.memory_allocated()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == before

    expected = torch.zeros_like(cache)
    for i, (page, slot) in enumerate(((2, 15), (0, 0), (1, 2))):
        expected[page, 0, slot].copy_(keys[i].clamp(-448, 448).to(cache.dtype))
        expected[page, 1, slot].copy_(values[i].clamp(-448, 448).to(cache.dtype))
    assert torch.equal(cache.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shape", [(4, 2560), (96, 9728), (1328, 2560)])
def test_native_dynamic_fp8_quantize_matches_reference(shape: tuple[int, int]) -> None:
    from finfer.kernels.adallm.ops import quantize_fp8_e4m3_native

    torch.manual_seed(37)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    x[0, :4] = torch.tensor([0.0, -0.0, 1.0, -11.0], device=x.device)
    actual, scale = quantize_fp8_e4m3_native(x)
    expected, ref_scale = quantize_fp8_e4m3_per_tensor(x)
    assert torch.equal(scale, ref_scale)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    x.zero_()
    actual, scale = quantize_fp8_e4m3_native(x)
    expected, ref_scale = quantize_fp8_e4m3_per_tensor(x)
    assert torch.equal(scale, ref_scale)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nvfp4_gemv_preserves_block_pair_accumulation() -> None:
    # The small term survives only if the large terms cancel on the same lane.
    x = torch.zeros((4, 1024), device="cuda")
    x[:, 0] = 448
    x[:, 16] = -448
    x[:, 512] = 2**-9
    packed = torch.zeros((1, 512), dtype=torch.uint8, device="cuda")
    packed[0, 0] = packed[0, 8] = 7  # +6
    packed[0, 256] = 1  # +0.5
    scales = torch.ones((1, 64), device="cuda")
    scales[:, :2] = 448
    one = torch.ones((), device="cuda")
    fp8 = torch.float8_e4m3fn
    out = nvfp4_fp8_linear(x.to(fp8), one, packed, scales.to(fp8), one)
    assert torch.equal(out, torch.full_like(out, 2**-10))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [4, 8])
def test_nvfp4_all_four_nibble_patterns(m: int) -> None:
    # One-hot rows expose each decoded nibble. Scale 6 makes GEMM's /6 exact.
    codes = torch.arange(65536, dtype=torch.int32, device="cuda")
    packed = torch.zeros((65536, 32), dtype=torch.uint8, device="cuda")
    packed[:, 0] = codes.to(torch.uint8)
    packed[:, 1] = (codes >> 8).to(torch.uint8)
    scales = torch.full((65536, 4), 6.0, device="cuda").to(torch.float8_e4m3fn)
    one = torch.ones((), device="cuda")
    x = torch.eye(m, 64, device="cuda").to(scales.dtype)
    actual = nvfp4_fp8_linear(x, one, packed, scales, one)
    expected = dequant_nvfp4_ref(packed, scales, one, dtype=torch.bfloat16)
    assert torch.equal(actual, expected[:, :m].t())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [1, 2, 3, 4, 8, 16, 64, 256, 512])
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [1, 4, 8, 16, 64, 256])
@pytest.mark.parametrize(
    "n,k",
    [
        (6144, 2560),
        (2560, 4096),
        (19456, 2560),
        (2560, 9728),
    ],
)
def test_nvfp4_fp8_linear_qwen3_4b_shapes(m: int, n: int, k: int) -> None:
    torch.manual_seed(1000 + m + n + k)
    x_bf16 = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.5
    w_bf16 = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.04
    w_packed, w_scale, w_gscale = pack_nvfp4_weights(w_bf16)
    x_fp8, x_scale = quantize_fp8_e4m3_per_tensor(x_bf16)

    out = nvfp4_fp8_linear(x_fp8, x_scale, w_packed, w_scale, w_gscale)
    torch.cuda.synchronize()
    w_deq = dequant_nvfp4_ref(w_packed, w_scale, w_gscale, dtype=torch.float32)
    ref = (x_fp8.float() * x_scale.float()) @ w_deq.t()
    assert _cos_sim(out, ref) >= 0.998
    assert _rel_l2(out, ref) <= 0.03


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_adallm_nvfp4_from_packed_compressed_tensors_convention() -> None:
    torch.manual_seed(777)
    w_bf16 = torch.randn(512, 1024, dtype=torch.bfloat16, device="cuda") * 0.05
    w_packed, w_scale, w_gscale_mul = pack_nvfp4_weights(w_bf16)
    # compressed-tensors stores reciprocal global scale: (448 * 6) / amax == 1 / w_gscale_mul
    ct_global_scale = (1.0 / w_gscale_mul.float()).reshape(1)
    adapter = AdaLLMNVFP4LinearAdapter.from_packed(
        w_packed, w_scale, (1.0 / ct_global_scale).reshape(())
    )
    x = torch.randn(4, 1024, dtype=torch.bfloat16, device="cuda")
    out = adapter(x)
    w_deq = dequant_nvfp4_ref(w_packed, w_scale, w_gscale_mul, dtype=torch.bfloat16)
    ref = F.linear(x, w_deq)
    torch.cuda.synchronize()
    assert _cos_sim(out, ref) >= 0.998


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("batch_size,seq_len", [(1, 1), (1, 512), (4, 2048), (4, 2053), (8, 2048)])
def test_fp8_paged_decode_attention_gqa4_parity(batch_size: int, seq_len: int) -> None:
    torch.manual_seed(555 + batch_size + seq_len)
    num_qo_heads, num_kv_heads, head_dim, page_size = 32, 8, 128, 16
    pages_per_req = (seq_len + page_size - 1) // page_size
    total_pages = batch_size * pages_per_req
    kv_cache_fp8 = torch.zeros(
        (total_pages + 2, 2, page_size, num_kv_heads, head_dim),
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    perm_pages = torch.randperm(total_pages + 2, dtype=torch.int32, device="cuda")[:total_pages]
    kv_indptr = torch.arange(0, total_pages + 1, pages_per_req, dtype=torch.int32, device="cuda")
    kv_last_page_len = torch.full(
        (batch_size,), ((seq_len - 1) % page_size) + 1, dtype=torch.int32, device="cuda"
    )
    k_scale, v_scale = 0.08, 0.08
    k_bf16 = torch.randn((batch_size, seq_len, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda") * 0.5
    v_bf16 = torch.randn((batch_size, seq_len, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda") * 0.5
    for b in range(batch_size):
        pids = perm_pages[b * pages_per_req : (b + 1) * pages_per_req].to(torch.int64)
        k_q = (k_bf16[b].float() / k_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        v_q = (v_bf16[b].float() / v_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        positions = torch.arange(seq_len, device="cuda")
        pages = pids[positions // page_size]
        kv_cache_fp8[pages, 0, positions % page_size] = k_q
        kv_cache_fp8[pages, 1, positions % page_size] = v_q

    q = torch.randn((batch_size, num_qo_heads, head_dim), dtype=torch.bfloat16, device="cuda") * 0.5
    ws = FP8KVAttentionWorkspace(batch_size, num_qo_heads, num_kv_heads, head_dim=head_dim)
    out = fp8_paged_decode_attention(
        q, kv_cache_fp8, kv_indptr, perm_pages, kv_last_page_len, k_scale=k_scale, v_scale=v_scale, workspace=ws
    )
    torch.cuda.synchronize()
    sm_scale = 1.0 / math.sqrt(head_dim)
    refs = []
    for b in range(batch_size):
        pids = perm_pages[b * pages_per_req : (b + 1) * pages_per_req].to(torch.int64)
        k_seq = (kv_cache_fp8[pids, 0].reshape(-1, num_kv_heads, head_dim)[:seq_len].float() * k_scale).repeat_interleave(4, dim=1)
        v_seq = (kv_cache_fp8[pids, 1].reshape(-1, num_kv_heads, head_dim)[:seq_len].float() * v_scale).repeat_interleave(4, dim=1)
        scores = torch.einsum("hd,khd->hk", q[b].float(), k_seq) * sm_scale
        refs.append(torch.einsum("hk,khd->hd", torch.softmax(scores, dim=-1), v_seq))
    ref = torch.stack(refs, dim=0)
    assert _cos_sim(out, ref) >= 0.998
    assert float((out.float() - ref).abs().max().item()) <= 0.03


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "batch_size,q_len,kv_len,page_size",
    [(1, 256, 512, 16), (1, 512, 2048, 16), (2, 77, 151, 16), (1, 65, 129, 8)],
)
def test_fp8_paged_prefill_attention_gqa4_parity(batch_size: int, q_len: int, kv_len: int, page_size: int) -> None:
    torch.manual_seed(666 + batch_size + q_len + kv_len)
    num_qo_heads, num_kv_heads, head_dim = 32, 8, 128
    pages_per_req = (kv_len + page_size - 1) // page_size
    total_pages = batch_size * pages_per_req
    kv_cache_fp8 = torch.zeros(
        (total_pages + 2, 2, page_size, num_kv_heads, head_dim),
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    perm_pages = torch.randperm(total_pages + 2, dtype=torch.int32, device="cuda")[:total_pages]
    kv_indptr = torch.arange(0, total_pages + 1, pages_per_req, dtype=torch.int32, device="cuda")
    kv_last_page_len = torch.full(
        (batch_size,), ((kv_len - 1) % page_size) + 1, dtype=torch.int32, device="cuda"
    )
    qo_indptr = torch.arange(0, batch_size * q_len + 1, q_len, dtype=torch.int32, device="cuda")
    k_scale, v_scale = 0.08, 0.08
    k_bf16 = torch.randn((batch_size, kv_len, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda") * 0.5
    v_bf16 = torch.randn((batch_size, kv_len, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda") * 0.5
    for b in range(batch_size):
        pids = perm_pages[b * pages_per_req : (b + 1) * pages_per_req].to(torch.int64)
        k_q = (k_bf16[b].float() / k_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        v_q = (v_bf16[b].float() / v_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        tokens = torch.arange(kv_len, device="cuda")
        pages = pids[tokens // page_size]
        kv_cache_fp8[pages, 0, tokens % page_size] = k_q
        kv_cache_fp8[pages, 1, tokens % page_size] = v_q

    q = torch.randn((batch_size * q_len, num_qo_heads, head_dim), dtype=torch.bfloat16, device="cuda") * 0.5
    out = torch.empty_like(q)

    def run():
        return fp8_paged_prefill_attention(
            q, kv_cache_fp8, qo_indptr, kv_indptr, perm_pages, kv_last_page_len,
            k_scale=k_scale, v_scale=v_scale, max_q_len=q_len, out=out,
        )

    assert run() is out
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out.fill_(float("nan"))
    allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations
    sm_scale = 1.0 / math.sqrt(head_dim)
    causal_offset = kv_len - q_len
    causal_mask = torch.arange(kv_len, device="cuda")[None, :] <= (causal_offset + torch.arange(q_len, device="cuda")[:, None])
    refs = []
    for b in range(batch_size):
        pids = perm_pages[b * pages_per_req : (b + 1) * pages_per_req].to(torch.int64)
        k_seq = (kv_cache_fp8[pids, 0].reshape(-1, num_kv_heads, head_dim)[:kv_len].float() * k_scale).repeat_interleave(4, dim=1)
        v_seq = (kv_cache_fp8[pids, 1].reshape(-1, num_kv_heads, head_dim)[:kv_len].float() * v_scale).repeat_interleave(4, dim=1)
        scores = (torch.einsum("qhd,khd->hqk", q[b * q_len : (b + 1) * q_len].float(), k_seq) * sm_scale).masked_fill(~causal_mask[None, :, :], float("-inf"))
        refs.append(torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v_seq))
    ref = torch.cat(refs, dim=0)
    assert _cos_sim(out, ref) >= 0.995
    assert float((out.float() - ref).abs().max().item()) <= 0.08
    assert float((out.float() - ref).abs().mean().item()) <= 0.02


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qwen3_compressed_tensors_nvfp4_e2e_parity(tmp_path: Path) -> None:
    from finfer.adapters.attention_adallm import AdaLLMFP8AttentionAdapter

    from safetensors.torch import save_file
    from finfer import EngineBuilder
    from finfer.models.qwen3 import Qwen3

    torch.manual_seed(2027)
    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "head_dim": 128,
        "hidden_size": 256,
        "intermediate_size": 512,
        "max_position_embeddings": 1024,
        "model_type": "qwen3",
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "num_key_value_heads": 1,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": 128,
        "quantization_config": {
            "format": "nvfp4-pack-quantized",
            "ignore": ["lm_head"],
            "quant_method": "compressed-tensors",
        },
    }

    nvfp4_dir = tmp_path / "qwen3_nvfp4"
    bf16_dir = tmp_path / "qwen3_bf16"
    nvfp4_dir.mkdir()
    bf16_dir.mkdir()

    nvfp4_tensors: dict[str, torch.Tensor] = {}
    bf16_tensors: dict[str, torch.Tensor] = {}

    embed = (torch.randn(128, 256, dtype=torch.bfloat16, device="cuda") * 0.04).contiguous()
    lm_head = (torch.randn(128, 256, dtype=torch.bfloat16, device="cuda") * 0.04).contiguous()
    final_norm = torch.ones(256, dtype=torch.bfloat16, device="cuda")
    for name, t in [
        ("model.embed_tokens.weight", embed),
        ("lm_head.weight", lm_head),
        ("model.norm.weight", final_norm),
    ]:
        nvfp4_tensors[name] = t.cpu()
        bf16_tensors[name] = t.cpu()

    def _store_quant_proj(key_prefix: str, wp: torch.Tensor, ws: torch.Tensor, gs: torch.Tensor) -> None:
        # Exact reciprocal compressed-tensors storage convention: weight_global_scale = 1 / gs_mul
        nvfp4_tensors[f"{key_prefix}.weight_packed"] = wp.contiguous().cpu()
        nvfp4_tensors[f"{key_prefix}.weight_scale"] = ws.contiguous().cpu()
        nvfp4_tensors[f"{key_prefix}.weight_global_scale"] = (1.0 / gs.float()).reshape(1).cpu()
        nvfp4_tensors[f"{key_prefix}.input_global_scale"] = torch.tensor([100.0], dtype=torch.float32)
        bf16_tensors[f"{key_prefix}.weight"] = dequant_nvfp4_ref(wp.contiguous(), ws.contiguous(), gs, dtype=torch.bfloat16).cpu()

    for layer_idx in range(2):
        lp = f"model.layers.{layer_idx}"
        for norm_key, dim in [
            (f"{lp}.input_layernorm.weight", 256),
            (f"{lp}.post_attention_layernorm.weight", 256),
            (f"{lp}.self_attn.q_norm.weight", 128),
            (f"{lp}.self_attn.k_norm.weight", 128),
        ]:
            t = torch.ones(dim, dtype=torch.bfloat16)
            nvfp4_tensors[norm_key] = t
            bf16_tensors[norm_key] = t

        # Shared global scales per fused group matching real compressed-tensors checkpoint
        qkv_w = torch.randn(512, 256, dtype=torch.bfloat16, device="cuda") * 0.04
        wp_qkv, ws_qkv, gs_qkv = pack_nvfp4_weights(qkv_w)
        _store_quant_proj(f"{lp}.self_attn.q_proj", wp_qkv[:256], ws_qkv[:256], gs_qkv)
        _store_quant_proj(f"{lp}.self_attn.k_proj", wp_qkv[256:384], ws_qkv[256:384], gs_qkv)
        _store_quant_proj(f"{lp}.self_attn.v_proj", wp_qkv[384:512], ws_qkv[384:512], gs_qkv)

        o_w = torch.randn(256, 256, dtype=torch.bfloat16, device="cuda") * 0.04
        wp_o, ws_o, gs_o = pack_nvfp4_weights(o_w)
        _store_quant_proj(f"{lp}.self_attn.o_proj", wp_o, ws_o, gs_o)

        gu_w = torch.randn(1024, 256, dtype=torch.bfloat16, device="cuda") * 0.04
        wp_gu, ws_gu, gs_gu = pack_nvfp4_weights(gu_w)
        _store_quant_proj(f"{lp}.mlp.gate_proj", wp_gu[:512], ws_gu[:512], gs_gu)
        _store_quant_proj(f"{lp}.mlp.up_proj", wp_gu[512:1024], ws_gu[512:1024], gs_gu)

        d_w = torch.randn(256, 512, dtype=torch.bfloat16, device="cuda") * 0.04
        wp_d, ws_d, gs_d = pack_nvfp4_weights(d_w)
        _store_quant_proj(f"{lp}.mlp.down_proj", wp_d, ws_d, gs_d)

    (nvfp4_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    save_file(nvfp4_tensors, str(nvfp4_dir / "model.safetensors"))

    cfg_bf16 = dict(cfg)
    cfg_bf16.pop("quantization_config")
    (bf16_dir / "config.json").write_text(json.dumps(cfg_bf16), encoding="utf-8")
    save_file(bf16_tensors, str(bf16_dir / "model.safetensors"))

    m_nv = Qwen3(nvfp4_dir)
    m_bf = Qwen3(bf16_dir)
    assert m_nv.is_nvfp4 and not m_bf.is_nvfp4
    assert m_nv.estimate_weight_bytes() < m_bf.estimate_weight_bytes()

    e_nv = EngineBuilder(
        m_nv, max_batch=2, max_seq_len=64, max_pages=16, cuda_graph_buckets=(1,), enable_cuda_graph=True
    ).build()
    e_bf = EngineBuilder(
        m_bf, max_batch=2, max_seq_len=64, max_pages=16, cuda_graph_buckets=(1,)
    ).build()
    e_nv_eager = None
    try:
        assert isinstance(e_nv.executor.attention, AdaLLMFP8AttentionAdapter)
        assert e_nv.executor.kv_pool.dtype == torch.float8_e4m3fn
        kv_state = e_nv.executor.runtime_config.states[0].storage
        assert kv_state.bytes_per_page == e_nv.executor.kv_pool.kv_cache[:, 0].numel()
        assert e_bf.executor.kv_pool.dtype == torch.bfloat16
        prompt = [5, 17, 42, 99, 12]
        logits_nv = e_nv.forward_first_logits(prompt)
        logits_bf = e_bf.forward_first_logits(prompt)
        assert _cos_sim(logits_nv, logits_bf) >= 0.99

        out_nv = e_nv.generate([prompt], max_new_tokens=6, temperature=0.0)[0]
        assert len(out_nv.token_ids) == 6
        assert out_nv.token_ids[0] == int(logits_nv.argmax().item())

        e_nv_eager = EngineBuilder(
            Qwen3(nvfp4_dir), max_batch=2, max_seq_len=64, max_pages=16, enable_cuda_graph=False
        ).build()
        out_nv_eager = e_nv_eager.generate([prompt], max_new_tokens=6, temperature=0.0)[0]
        assert out_nv.token_ids == out_nv_eager.token_ids
    finally:
        e_nv.close()
        e_bf.close()
        if e_nv_eager is not None:
            e_nv_eager.close()
