from __future__ import annotations

from pathlib import Path
import inspect
import sys
from types import MappingProxyType

_PYTHON_ROOT = str(Path(__file__).resolve().parents[1] / "python")
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

import flashinfer
import pytest
import torch
import torch.nn.functional as F

from finfer import _finfer_core
from finfer.adapters.attention_flashinfer import FlashInferAttentionAdapter
from finfer.adapters.attention_torch_ref import TorchRefAttentionAdapter
from finfer.adapters.kv_store import KVStoreAdapter
from finfer.adapters.linear_torch import TorchLinearAdapter
from finfer.adapters.norm import NormAdapter
from finfer.adapters.sampler import SamplerAdapter
from finfer.runtime.kv_pool import KVPool
from finfer.runtime.plan_ring import PlanRing, PlanView
from finfer.specs import (
    ABI_VERSION,
    PagedStorageSpec,
    PlanFlags,
    PlanLayoutSpec,
    PrefixReusePolicy,
    RollbackPolicy,
    RuntimeConfigSpec,
    StateKind,
    StateSpec,
    StepMode,
)


def _pinned_i32(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32, pin_memory=True)


def _make_plan_view(
    *,
    step_id: int,
    step_mode: StepMode,
    req_slots: list[int],
    q_lens: list[int],
    seq_lens: list[int],
    page_delta_req_slots: list[int] | None = None,
    page_delta_logical_pages: list[int] | None = None,
    page_delta_physical_pages: list[int] | None = None,
    token_ids: list[int] | None = None,
) -> PlanView:
    pd_req = page_delta_req_slots or []
    pd_log = page_delta_logical_pages or []
    pd_phys = page_delta_physical_pages or []
    assert len(pd_req) == len(pd_log) == len(pd_phys)
    num_requests = len(req_slots)
    num_tokens = sum(q_lens)
    toks = token_ids if token_ids is not None else list(range(1, num_tokens + 1))
    flags = (
        int(PlanFlags.HAS_PREFILL)
        if step_mode == StepMode.PREFILL
        else int(PlanFlags.HAS_DECODE)
    )
    return PlanView(
        ring_slot=step_id % 4,
        step_id=step_id,
        collective_epoch=0,
        runtime_generation=1,
        step_mode=int(step_mode),
        layout_id=0,
        num_requests=num_requests,
        num_tokens=num_tokens,
        num_page_updates=len(pd_req),
        num_state_ops=0,
        flags=flags,
        abi_version=ABI_VERSION,
        req_slots=_pinned_i32(req_slots),
        req_generations=_pinned_i32([1] * num_requests),
        q_lens=_pinned_i32(q_lens),
        seq_lens=_pinned_i32(seq_lens),
        token_ids=_pinned_i32(toks),
        page_delta_req_slots=_pinned_i32(pd_req),
        page_delta_logical_pages=_pinned_i32(pd_log),
        page_delta_physical_pages=_pinned_i32(pd_phys),
        state_op_codes=_pinned_i32([]),
        state_op_slots=_pinned_i32([]),
        state_op_args=_pinned_i32([]),
        extensions=MappingProxyType({}),
    )


def _hf_rope_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    rope_theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    head_dim = q.shape[-1]
    inv_freq = 1.0 / (
        rope_theta
        ** (
            torch.arange(0, head_dim, 2, device=q.device, dtype=torch.float32)
            / head_dim
        )
    )
    freqs = torch.outer(positions.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().unsqueeze(1)
    sin = emb.sin().unsqueeze(1)

    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    qf = q.float()
    kf = k.float()
    return (
        (qf * cos + rotate_half(qf) * sin).to(q.dtype),
        (kf * cos + rotate_half(kf) * sin).to(k.dtype),
    )


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()
    )


def test_flashinfer_version() -> None:
    assert flashinfer.__version__ == "0.7.7"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_flashinfer_vs_torch_ref_parity_and_review_focus_4(
    batch_invariant: bool,
) -> None:
    torch.manual_seed(1234)
    device = torch.device("cuda")
    num_layers = 2
    num_qo_heads = 16
    num_kv_heads = 8
    head_dim = 128
    page_size = 16
    max_batch = 8
    max_pages_per_req = 16
    num_pages = 64
    rope_theta = 1_000_000.0

    kv_pool_fi = KVPool(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_pages=num_pages,
        page_size=page_size,
        max_batch=max_batch,
        max_pages_per_req=max_pages_per_req,
        dtype=torch.bfloat16,
        device=device,
    )
    kv_pool_ref = KVPool(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_pages=num_pages,
        page_size=page_size,
        max_batch=max_batch,
        max_pages_per_req=max_pages_per_req,
        dtype=torch.bfloat16,
        device=device,
    )

    kv_store = KVStoreAdapter(
        rope_theta=rope_theta,
        max_batch=max_batch,
        max_tokens=512,
        max_pages_per_req=max_pages_per_req,
        device=device,
    )
    attn_fi = FlashInferAttentionAdapter(
        max_batch=max_batch,
        max_pages=max(num_pages, max_batch * max_pages_per_req),
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        max_total_num_rows=512,
        dtype=torch.bfloat16,
        device=device,
        batch_invariant=batch_invariant,
    )
    attn_ref = TorchRefAttentionAdapter()

    # Step 1: Variable-length prefill chunk including exact page boundary seq_len=16 & 32
    # Req slot 0: len 16 (page 0), Req slot 2: len 32 (pages 1, 2), Req slot 5: len 19 (pages 3, 4)
    prefill_plan = _make_plan_view(
        step_id=1,
        step_mode=StepMode.PREFILL,
        req_slots=[0, 2, 5],
        q_lens=[16, 32, 19],
        seq_lens=[16, 32, 19],
        page_delta_req_slots=[0, 2, 2, 5, 5],
        page_delta_logical_pages=[0, 0, 1, 0, 1],
        page_delta_physical_pages=[10, 3, 7, 15, 2],
    )
    kv_store.apply_page_deltas(prefill_plan, kv_pool_fi)
    kv_store.apply_page_deltas(prefill_plan, kv_pool_ref)

    nnz_p = prefill_plan.num_tokens
    q_p = torch.randn(nnz_p, num_qo_heads, head_dim, dtype=torch.bfloat16, device=device)
    k_p = torch.randn(nnz_p, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    v_p = torch.randn(nnz_p, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)

    q_p_fi, k_p_fi, v_p_fi = q_p.clone(), k_p.clone(), v_p.clone()
    q_p_ref, k_p_ref, v_p_ref = q_p.clone(), k_p.clone(), v_p.clone()

    kv_store.append_kv(q_p_fi, k_p_fi, v_p_fi, prefill_plan, kv_pool_fi, layer_idx=0)
    kv_store.append_kv(q_p_ref, k_p_ref, v_p_ref, prefill_plan, kv_pool_ref, layer_idx=0)

    attn_fi.prepare(prefill_plan, kv_pool_fi)
    attn_ref.prepare(prefill_plan, kv_pool_ref)
    out_p_fi = torch.empty_like(q_p_fi)
    out_p_ref = torch.empty_like(q_p_ref)
    attn_fi.forward(q_p_fi, k_p_fi, v_p_fi, kv_pool_fi, layer_idx=0, out=out_p_fi)
    attn_ref.forward(q_p_ref, k_p_ref, v_p_ref, kv_pool_ref, layer_idx=0, out=out_p_ref)

    assert _cosine_sim(out_p_fi, out_p_ref) >= 0.999
    assert (out_p_fi - out_p_ref).abs().max().item() < 0.05

    # Step 2: Chunked prefill continuation for req slot 5: prev=19, q_len=13 -> seq_len=32 (exact page boundary!)
    chunk2_plan = _make_plan_view(
        step_id=2,
        step_mode=StepMode.PREFILL,
        req_slots=[5],
        q_lens=[13],
        seq_lens=[32],
    )
    # Review Focus #4: num_page_updates == 0 skips cleanly
    kv_store.apply_page_deltas(chunk2_plan, kv_pool_fi)
    kv_store.apply_page_deltas(chunk2_plan, kv_pool_ref)

    q_c = torch.randn(13, num_qo_heads, head_dim, dtype=torch.bfloat16, device=device)
    k_c = torch.randn(13, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    v_c = torch.randn(13, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    q_c_fi, k_c_fi, v_c_fi = q_c.clone(), k_c.clone(), v_c.clone()
    q_c_ref, k_c_ref, v_c_ref = q_c.clone(), k_c.clone(), v_c.clone()

    kv_store.append_kv(q_c_fi, k_c_fi, v_c_fi, chunk2_plan, kv_pool_fi, layer_idx=0)
    kv_store.append_kv(q_c_ref, k_c_ref, v_c_ref, chunk2_plan, kv_pool_ref, layer_idx=0)

    attn_fi.prepare(chunk2_plan, kv_pool_fi)
    attn_ref.prepare(chunk2_plan, kv_pool_ref)
    out_c_fi = torch.empty_like(q_c_fi)
    out_c_ref = torch.empty_like(q_c_ref)
    attn_fi.forward(q_c_fi, k_c_fi, v_c_fi, kv_pool_fi, layer_idx=0, out=out_c_fi)
    attn_ref.forward(q_c_ref, k_c_ref, v_c_ref, kv_pool_ref, layer_idx=0, out=out_c_ref)

    assert _cosine_sim(out_c_fi, out_c_ref) >= 0.999
    assert (out_c_fi - out_c_ref).abs().max().item() < 0.05

    # Step 3: Decode fast path (num_page_updates == 0) + seq_len % page_size == 0!
    # First advance req slot 0 to 17 (needs new page 20), req slot 2 stays 32 -> wait: decode req 2 from 31->32!
    # Let's test decode step with num_page_updates == 0 where req slots have seq_lens [16, 32, 32] (all page-aligned!)
    # Wait: to reach seq_len=16 in decode, req must have had 15 tokens before, so let's add a fresh slot 1 with seq_len=15 -> 16!
    pre_slot1 = _make_plan_view(
        step_id=3,
        step_mode=StepMode.PREFILL,
        req_slots=[1],
        q_lens=[15],
        seq_lens=[15],
        page_delta_req_slots=[1],
        page_delta_logical_pages=[0],
        page_delta_physical_pages=[22],
    )
    kv_store.apply_page_deltas(pre_slot1, kv_pool_fi)
    kv_store.apply_page_deltas(pre_slot1, kv_pool_ref)
    q1 = torch.randn(15, num_qo_heads, head_dim, dtype=torch.bfloat16, device=device)
    k1 = torch.randn(15, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    v1 = torch.randn(15, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    kv_store.append_kv(q1.clone(), k1.clone(), v1.clone(), pre_slot1, kv_pool_fi, layer_idx=0)
    kv_store.append_kv(q1.clone(), k1.clone(), v1.clone(), pre_slot1, kv_pool_ref, layer_idx=0)

    # Now decode slot 1 from 15 -> 16 (seq_len % page_size == 0, num_page_updates == 0!)
    # Also decode slot 2 (allocate page for 33) vs fast path slot 1 & slot 5? Let's test pure num_page_updates == 0 first!
    # Give slot 5 seq_len=31 before? It's at 32. Give slot 3 prefill 31 so both slot 1 (15->16) and slot 3 (31->32) decode with num_page_updates == 0!
    pre_slot3 = _make_plan_view(
        step_id=4,
        step_mode=StepMode.PREFILL,
        req_slots=[3],
        q_lens=[31],
        seq_lens=[31],
        page_delta_req_slots=[3, 3],
        page_delta_logical_pages=[0, 1],
        page_delta_physical_pages=[25, 26],
    )
    kv_store.apply_page_deltas(pre_slot3, kv_pool_fi)
    kv_store.apply_page_deltas(pre_slot3, kv_pool_ref)
    q3 = torch.randn(31, num_qo_heads, head_dim, dtype=torch.bfloat16, device=device)
    k3 = torch.randn(31, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    v3 = torch.randn(31, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    kv_store.append_kv(q3.clone(), k3.clone(), v3.clone(), pre_slot3, kv_pool_fi, layer_idx=0)
    kv_store.append_kv(q3.clone(), k3.clone(), v3.clone(), pre_slot3, kv_pool_ref, layer_idx=0)

    decode_plan = _make_plan_view(
        step_id=5,
        step_mode=StepMode.DECODE,
        req_slots=[1, 3],
        q_lens=[1, 1],
        seq_lens=[16, 32],
    )
    assert decode_plan.num_page_updates == 0

    # Verify apply_page_deltas is a true no-op on num_page_updates == 0
    page_table_snapshot = kv_pool_fi.page_table_gpu.clone()
    kv_store.apply_page_deltas(decode_plan, kv_pool_fi)
    assert torch.equal(kv_pool_fi.page_table_gpu, page_table_snapshot)
    kv_store.apply_page_deltas(decode_plan, kv_pool_ref)

    q_d = torch.randn(2, num_qo_heads, head_dim, dtype=torch.bfloat16, device=device)
    k_d = torch.randn(2, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    v_d = torch.randn(2, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    q_d_fi, k_d_fi, v_d_fi = q_d.clone(), k_d.clone(), v_d.clone()
    q_d_ref, k_d_ref, v_d_ref = q_d.clone(), k_d.clone(), v_d.clone()

    kv_store.append_kv(q_d_fi, k_d_fi, v_d_fi, decode_plan, kv_pool_fi, layer_idx=0)
    kv_store.append_kv(q_d_ref, k_d_ref, v_d_ref, decode_plan, kv_pool_ref, layer_idx=0)

    attn_fi.prepare(decode_plan, kv_pool_fi)
    # Explicitly assert kv_last_page_len == page_size (16), never 0!
    assert attn_fi.last_kv_last_page_len_host[:2].tolist() == [16, 16]

    attn_ref.prepare(decode_plan, kv_pool_ref)
    out_d_fi = torch.empty_like(q_d_fi)
    out_d_ref = torch.empty_like(q_d_ref)
    attn_fi.forward(q_d_fi, k_d_fi, v_d_fi, kv_pool_fi, layer_idx=0, out=out_d_fi)
    attn_ref.forward(q_d_ref, k_d_ref, v_d_ref, kv_pool_ref, layer_idx=0, out=out_d_ref)

    assert _cosine_sim(out_d_fi, out_d_ref) >= 0.999
    assert (out_d_fi - out_d_ref).abs().max().item() < 0.05

    if batch_invariant:
        # Check batch invariance in Decode: slot 3 alone vs batch [1, 3]
        single_decode_plan = _make_plan_view(
            step_id=6,
            step_mode=StepMode.DECODE,
            req_slots=[3],
            q_lens=[1],
            seq_lens=[32],
        )
        attn_fi.prepare(single_decode_plan, kv_pool_fi)
        out_single = torch.empty_like(q_d_fi[1:2])
        attn_fi.forward(
            q_d_fi[1:2], k_d_fi[1:2], v_d_fi[1:2], kv_pool_fi, layer_idx=0, out=out_single
        )
        assert torch.equal(out_single[0], out_d_fi[1])

        # Check batch invariance in variable-length Prefill (batch=1 vs batch=3 at slot index 1)
        # Re-use already-populated slot 5 (q_len=13, kv_len=32, prefill chunk) & slot 2 (len=32) & slot 0 (len=16)
        single_prefill_plan = _make_plan_view(
            step_id=7,
            step_mode=StepMode.PREFILL,
            req_slots=[5],
            q_lens=[13],
            seq_lens=[32],
        )
        attn_fi.prepare(single_prefill_plan, kv_pool_fi)
        out_p_single = torch.empty_like(q_c_fi)
        attn_fi.forward(
            q_c_fi, k_c_fi, v_c_fi, kv_pool_fi, layer_idx=0, out=out_p_single
        )
        assert torch.equal(out_p_single, out_c_fi)

        q_b3_pre = torch.randn(16, num_qo_heads, head_dim, dtype=torch.bfloat16, device=device)
        k_b3_pre = torch.randn(16, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        v_b3_pre = torch.randn(16, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        q_b3_post = torch.randn(9, num_qo_heads, head_dim, dtype=torch.bfloat16, device=device)
        k_b3_post = torch.randn(9, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        v_b3_post = torch.randn(9, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        batch3_prefill_plan = _make_plan_view(
            step_id=8,
            step_mode=StepMode.PREFILL,
            req_slots=[0, 5, 2],
            q_lens=[16, 13, 9],
            seq_lens=[32, 32, 41],
            page_delta_req_slots=[0, 2],
            page_delta_logical_pages=[1, 2],
            page_delta_physical_pages=[30, 31],
        )
        kv_store.apply_page_deltas(batch3_prefill_plan, kv_pool_fi)
        q_b3 = torch.cat([q_b3_pre, q_c_fi, q_b3_post], dim=0)
        k_b3 = torch.cat([k_b3_pre, k_c_fi, k_b3_post], dim=0)
        v_b3 = torch.cat([v_b3_pre, v_c_fi, v_b3_post], dim=0)
        # Note: q_c_fi/k_c_fi already had RoPE applied and KV already stored at positions 19..31 for slot 5,
        # so run attention directly with pre-rotated q_b3 over kv_pool_fi (which still holds slot 5's KV).
        attn_fi.prepare(batch3_prefill_plan, kv_pool_fi)
        out_p_b3 = torch.empty_like(q_b3)
        attn_fi.forward(q_b3, k_b3, v_b3, kv_pool_fi, layer_idx=0, out=out_p_b3)
        assert torch.equal(out_p_single, out_p_b3[16 : 16 + 13])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kv_store_and_norm_and_linear_against_torch_reference() -> None:
    torch.manual_seed(77)
    device = torch.device("cuda")
    page_size = 16
    num_kv_heads = 8
    head_dim = 128
    rope_theta = 1_000_000.0

    kv_pool = KVPool(
        num_layers=2,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_pages=16,
        page_size=page_size,
        max_batch=4,
        max_pages_per_req=4,
        dtype=torch.bfloat16,
        device=device,
    )
    kv_store = KVStoreAdapter(
        rope_theta=rope_theta,
        max_batch=4,
        max_tokens=128,
        max_pages_per_req=4,
        device=device,
    )

    # Test real PyEngineCore -> PlanRing -> PlanView integration for apply_page_deltas + append_kv
    layout = PlanLayoutSpec.new_core(
        layout_id=1, max_batch=4, max_tokens=64, max_page_updates=16, max_state_ops=0
    )
    cfg = RuntimeConfigSpec(
        layout=layout,
        max_prefill_tokens=64,
        max_in_flight=1,
        decode_headroom_pages=0,
        recompute_cost_per_token=4,
        cost_gate_enabled=True,
        states=[
            StateSpec(
                id=0,
                name="paged_kv",
                kind=StateKind.APPEND_ONLY,
                storage=PagedStorageSpec(page_size=page_size, num_pages=16, bytes_per_page=1024),
                rollback=RollbackPolicy.TRUNCATE,
                prefix=PrefixReusePolicy.PAGE_ALIGNED,
            )
        ],
    )
    ring = PlanRing(layout)
    core = _finfer_core.PyEngineCore(
        cfg.to_json(), ring.ptr, ring.ring_bytes, ring.slot_bytes, ring.num_slots
    )
    core.submit_request(req_id=10, prompt_tokens=list(range(100, 120)), max_new_tokens=4)
    hdr = core.schedule_step(0)
    assert hdr is not None
    plan = ring.view(hdr[0], hdr)
    assert plan.num_page_updates == 2

    kv_store.apply_page_deltas(plan, kv_pool)
    slot = int(plan.req_slots[0].item())
    p0 = int(kv_pool.page_table_gpu[slot, 0].item())
    p1 = int(kv_pool.page_table_gpu[slot, 1].item())
    assert p0 != p1

    q = torch.randn(20, 16, head_dim, dtype=torch.bfloat16, device=device)
    k = torch.randn(20, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    v = torch.randn(20, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    pos = torch.arange(20, dtype=torch.int32, device=device)
    q_ref, k_ref = _hf_rope_ref(q, k, pos, rope_theta)

    kv_store.append_kv(q, k, v, plan, kv_pool, layer_idx=1)

    assert _cosine_sim(q, q_ref) >= 0.99999
    assert (q - q_ref).abs().max().item() <= 2e-2
    stored_k = torch.cat([kv_pool.kv_cache[1, p0, 0, :16], kv_pool.kv_cache[1, p1, 0, :4]], dim=0)
    stored_v = torch.cat([kv_pool.kv_cache[1, p0, 1, :16], kv_pool.kv_cache[1, p1, 1, :4]], dim=0)
    assert _cosine_sim(stored_k, k_ref) >= 0.99999
    assert (stored_k - k_ref).abs().max().item() <= 2e-2
    assert torch.equal(stored_v, v)

    # Test skip path: complete step 1 -> decode step has 0 page updates (seq_len 20 -> 21, inside page 1)
    core.complete_step(plan.step_id, [200], 0)
    hdr_dec = core.schedule_step(0)
    assert hdr_dec is not None
    plan_dec = ring.view(hdr_dec[0], hdr_dec)
    assert plan_dec.is_decode and plan_dec.num_page_updates == 0

    # Put sentinel values in unused slice backing memory to ensure apply_page_deltas truly skips
    ring_slot_buf = ring._slot_slices[plan_dec.ring_slot]
    ring_slot_buf.page_delta_req_slots[0] = 0
    ring_slot_buf.page_delta_logical_pages[0] = 0
    ring_slot_buf.page_delta_physical_pages[0] = 999
    kv_store.apply_page_deltas(plan_dec, kv_pool)
    assert int(kv_pool.page_table_gpu[slot, 0].item()) == p0

    # NormAdapter tests: 2D rmsnorm, 3D QK-norm rmsnorm (including in-place), fused_add_rmsnorm
    norm = NormAdapter()
    eps = 1e-6
    x2 = torch.randn(7, 1024, dtype=torch.bfloat16, device=device)
    w2 = torch.randn(1024, dtype=torch.bfloat16, device=device)
    ref2 = (x2.float() * torch.rsqrt(x2.float().pow(2).mean(-1, keepdim=True) + eps) * w2.float()).to(torch.bfloat16)
    out2 = norm.rmsnorm(x2, w2, eps)
    assert _cosine_sim(out2, ref2) >= 0.9999
    assert (out2 - ref2).abs().max().item() <= 3e-2

    x3 = torch.randn(5, 16, 128, dtype=torch.bfloat16, device=device)
    w3 = torch.randn(128, dtype=torch.bfloat16, device=device)
    ref3 = (x3.float() * torch.rsqrt(x3.float().pow(2).mean(-1, keepdim=True) + eps) * w3.float()).to(torch.bfloat16)
    out3 = x3.clone()
    norm.rmsnorm(out3, w3, eps, out=out3)
    assert _cosine_sim(out3, ref3) >= 0.9999

    res = torch.randn(7, 1024, dtype=torch.bfloat16, device=device)
    x_fa = x2.clone()
    res_fa = res.clone()
    norm.fused_add_rmsnorm(x_fa, res_fa, w2, eps)
    res_ref = x2.float() + res.float()
    x_fa_ref = (res_ref * torch.rsqrt(res_ref.pow(2).mean(-1, keepdim=True) + eps) * w2.float()).to(torch.bfloat16)
    assert _cosine_sim(res_fa, res_ref.to(torch.bfloat16)) >= 0.9999
    assert _cosine_sim(x_fa, x_fa_ref) >= 0.9999

    # TorchLinearAdapter test
    weight = torch.randn(256, 1024, dtype=torch.bfloat16, device=device)
    bias = torch.randn(256, dtype=torch.bfloat16, device=device)
    lin_nobias = TorchLinearAdapter(weight)
    lin_bias = TorchLinearAdapter(weight, bias=bias)
    assert torch.equal(lin_nobias(x2), F.linear(x2, weight))
    assert torch.equal(lin_bias(x2), F.linear(x2, weight, bias))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_m4_zero_allocation_100_decode_steps() -> None:
    torch.manual_seed(99)
    device = torch.device("cuda")
    num_layers = 2
    num_qo_heads = 16
    num_kv_heads = 8
    head_dim = 128
    page_size = 16
    max_batch = 4
    max_pages_per_req = 16
    num_pages = 64

    kv_pool = KVPool(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_pages=num_pages,
        page_size=page_size,
        max_batch=max_batch,
        max_pages_per_req=max_pages_per_req,
        dtype=torch.bfloat16,
        device=device,
    )
    kv_store = KVStoreAdapter(
        rope_theta=1_000_000.0,
        max_batch=max_batch,
        max_tokens=256,
        max_pages_per_req=max_pages_per_req,
        device=device,
    )
    attn = FlashInferAttentionAdapter(
        max_batch=max_batch,
        max_pages=num_pages,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        max_total_num_rows=256,
        dtype=torch.bfloat16,
        device=device,
    )
    norm = NormAdapter()
    proj = TorchLinearAdapter(
        torch.randn(1024, num_qo_heads * head_dim, dtype=torch.bfloat16, device=device)
    )
    sampler = SamplerAdapter(max_batch=max_batch, device=device)
    vocab_logits = torch.randn(max_batch, 1024, dtype=torch.bfloat16, device=device)
    seeds = torch.arange(max_batch, dtype=torch.int64, device=device)

    # Pre-assign 2 pages per active slot (slots 0, 1, 2)
    init_plan = _make_plan_view(
        step_id=1,
        step_mode=StepMode.PREFILL,
        req_slots=[0, 1, 2],
        q_lens=[1, 1, 1],
        seq_lens=[1, 1, 1],
        page_delta_req_slots=[0, 0, 1, 1, 2, 2],
        page_delta_logical_pages=[0, 1, 0, 1, 0, 1],
        page_delta_physical_pages=[0, 1, 2, 3, 4, 5],
    )
    kv_store.apply_page_deltas(init_plan, kv_pool)

    q_buf = torch.randn(max_batch, num_qo_heads, head_dim, dtype=torch.bfloat16, device=device)
    k_buf = torch.randn(max_batch, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    v_buf = torch.randn(max_batch, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    out_buf = torch.empty_like(q_buf)
    w_norm = torch.ones(head_dim, dtype=torch.bfloat16, device=device)
    hidden_out = torch.empty(max_batch, 1024, dtype=torch.bfloat16, device=device)

    # Pre-build steady-state decode plans in pinned memory (varying seq_lens & batch sizes)
    decode_plans: list[PlanView] = []
    for step in range(105):
        bs = 2 if (step % 5 == 0) else 3
        slots = [0, 1] if bs == 2 else [0, 1, 2]
        seq_lens = [((step + i) % 30) + 2 for i in range(bs)]
        decode_plans.append(
            _make_plan_view(
                step_id=10 + step,
                step_mode=StepMode.DECODE,
                req_slots=slots,
                q_lens=[1] * bs,
                seq_lens=seq_lens,
            )
        )

    # Warmup 5 decode steps (ensures cuBLAS / FlashInfer lazy handles & caches are settled)
    for p in decode_plans[:5]:
        bs = p.num_requests
        q, k, v, out = q_buf[:bs], k_buf[:bs], v_buf[:bs], out_buf[:bs]
        kv_store.apply_page_deltas(p, kv_pool)
        norm.rmsnorm(q, w_norm, 1e-6, out=q)
        kv_store.append_kv(q, k, v, p, kv_pool, layer_idx=0)
        attn.prepare(p, kv_pool)
        attn.forward(q, k, v, kv_pool, layer_idx=0, out=out)
        proj.forward(out.view(bs, -1), out=hidden_out[:bs])
        tok = sampler.sample(vocab_logits[:bs], seeds[:bs], p.seq_lens, 0.8, 50, 0.9)
        del tok

    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated(device)

    for p in decode_plans[5:]:
        bs = p.num_requests
        q, k, v, out = q_buf[:bs], k_buf[:bs], v_buf[:bs], out_buf[:bs]
        kv_store.apply_page_deltas(p, kv_pool)
        norm.rmsnorm(q, w_norm, 1e-6, out=q)
        kv_store.append_kv(q, k, v, p, kv_pool, layer_idx=0)
        attn.prepare(p, kv_pool)
        attn.forward(q, k, v, kv_pool, layer_idx=0, out=out)
        proj.forward(out.view(bs, -1), out=hidden_out[:bs])
        tok = sampler.sample(vocab_logits[:bs], seeds[:bs], p.seq_lens, 0.8, 50, 0.9)
        del tok

    torch.cuda.synchronize()
    mem_after = torch.cuda.memory_allocated(device)
    assert mem_after - mem_before == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_flashinfer_lazy_init_and_shared_prefix_capacity() -> None:
    torch.manual_seed(321)
    device = torch.device("cuda")
    # num_pages=4 < max_batch * max_pages_per_req = 16; shared prefix references 8 page entries.
    kv_pool = KVPool(
        num_layers=1,
        num_kv_heads=8,
        head_dim=128,
        num_pages=4,
        page_size=16,
        max_batch=4,
        max_pages_per_req=4,
        dtype=torch.bfloat16,
        device=device,
    )
    kv_store = KVStoreAdapter(max_batch=4, max_tokens=256, max_pages_per_req=4, device=device)
    attn_lazy = FlashInferAttentionAdapter()

    # Unsupported page_size must raise cleanly at configure()
    with pytest.raises(ValueError, match="page_size"):
        FlashInferAttentionAdapter().configure(max_batch=2, max_pages=8, page_size=24)

    # All 4 requests share physical pages [0, 1] -> total_pages == 8 > num_pages == 4
    deltas_slot = [0, 0, 1, 1, 2, 2, 3, 3]
    deltas_log = [0, 1, 0, 1, 0, 1, 0, 1]
    deltas_phys = [0, 1, 0, 1, 0, 1, 0, 1]
    plan = _make_plan_view(
        step_id=1,
        step_mode=StepMode.DECODE,
        req_slots=[0, 1, 2, 3],
        q_lens=[1, 1, 1, 1],
        seq_lens=[32, 32, 32, 32],
        page_delta_req_slots=deltas_slot,
        page_delta_logical_pages=deltas_log,
        page_delta_physical_pages=deltas_phys,
    )
    kv_store.apply_page_deltas(plan, kv_pool)
    q = torch.randn(4, 16, 128, dtype=torch.bfloat16, device=device)
    k = torch.randn(4, 8, 128, dtype=torch.bfloat16, device=device)
    v = torch.randn(4, 8, 128, dtype=torch.bfloat16, device=device)
    kv_store.append_kv(q, k, v, plan, kv_pool, layer_idx=0)

    attn_lazy.prepare(plan, kv_pool)
    out = torch.empty_like(q)
    attn_lazy.forward(q, k, v, kv_pool, layer_idx=0, out=out)
    assert out.isfinite().all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_flashinfer_rejects_exceeding_fixed_wrapper_capacity() -> None:
    device = torch.device("cuda")
    attn = FlashInferAttentionAdapter(
        max_batch=2,
        max_pages=4,
        num_qo_heads=16,
        num_kv_heads=8,
        head_dim=128,
        page_size=16,
        max_total_num_rows=32,
        dtype=torch.bfloat16,
        device=device,
    )

    # 1. kv_pool.max_batch > attn._max_batch must raise before touching _meta
    big_batch_pool = KVPool(
        num_layers=1,
        num_kv_heads=8,
        head_dim=128,
        num_pages=4,
        page_size=16,
        max_batch=4,
        max_pages_per_req=2,
        dtype=torch.bfloat16,
        device=device,
    )
    ok_plan = _make_plan_view(
        step_id=1,
        step_mode=StepMode.DECODE,
        req_slots=[0],
        q_lens=[1],
        seq_lens=[16],
    )
    with pytest.raises(ValueError, match="max_batch"):
        attn.prepare(ok_plan, big_batch_pool)
    assert attn._meta.max_batch == 2

    # 2. total_pages > attn._max_pages must raise before touching _meta
    small_pool = KVPool(
        num_layers=1,
        num_kv_heads=8,
        head_dim=128,
        num_pages=8,
        page_size=16,
        max_batch=2,
        max_pages_per_req=4,
        dtype=torch.bfloat16,
        device=device,
    )
    too_many_pages_plan = _make_plan_view(
        step_id=2,
        step_mode=StepMode.DECODE,
        req_slots=[0, 1],
        q_lens=[1, 1],
        seq_lens=[48, 33],  # 3 + 3 = 6 pages > attn._max_pages (4)
    )
    with pytest.raises(ValueError, match="max_pages"):
        attn.prepare(too_many_pages_plan, small_pool)
    assert attn._meta.max_pages == 4

    # 3. prefill num_tokens > max_total_num_rows must raise cleanly
    too_many_rows_plan = _make_plan_view(
        step_id=3,
        step_mode=StepMode.PREFILL,
        req_slots=[0],
        q_lens=[40],
        seq_lens=[40],
    )
    with pytest.raises(ValueError, match="max_total_num_rows"):
        attn.prepare(too_many_rows_plan, small_pool)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sampler_determinism_after_simulated_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(2026)
    device = torch.device("cuda")
    sampler = SamplerAdapter()

    batch_size = 4
    vocab_size = 1024
    # Mildly peaked logits so stochastic sampling varies with seed/seq_len
    logits_t0 = torch.randn(batch_size, vocab_size, dtype=torch.bfloat16, device=device) * 0.5
    logits_t1 = torch.randn(batch_size, vocab_size, dtype=torch.bfloat16, device=device) * 0.5

    seeds = torch.tensor([101, 202, 303, 404], dtype=torch.int64, device=device)
    seq_lens_t0 = torch.tensor([17, 32, 8, 64], dtype=torch.int32, device=device)
    seq_lens_t1 = seq_lens_t0 + 1

    # Greedy mode
    greedy = sampler.sample(logits_t0, seeds, seq_lens_t0, temperature=0.0, top_k=50, top_p=0.9)
    assert torch.equal(greedy.to(torch.int64), torch.argmax(logits_t0, dim=-1))

    # Spy on FlashInfer sampling kernel dispatch per mode
    calls: list[str] = []
    orig_top_k_top_p = flashinfer.sampling.top_k_top_p_sampling_from_probs
    orig_top_p = flashinfer.sampling.top_p_sampling_from_probs
    orig_top_k = flashinfer.sampling.top_k_sampling_from_probs
    orig_plain = flashinfer.sampling.sampling_from_probs

    def wrap(name: str, fn):
        def _inner(*args, **kwargs):
            calls.append(name)
            return fn(*args, **kwargs)
        return _inner

    monkeypatch.setattr(
        flashinfer.sampling,
        "top_k_top_p_sampling_from_probs",
        wrap("top_k_top_p", orig_top_k_top_p),
    )
    monkeypatch.setattr(
        flashinfer.sampling,
        "top_p_sampling_from_probs",
        wrap("top_p", orig_top_p),
    )
    monkeypatch.setattr(
        flashinfer.sampling,
        "top_k_sampling_from_probs",
        wrap("top_k", orig_top_k),
    )
    monkeypatch.setattr(
        flashinfer.sampling,
        "sampling_from_probs",
        wrap("plain", orig_plain),
    )

    # 1. Combined top-k + top-p mode: rollback determinism
    calls.clear()
    sample_t0_run1 = sampler.sample(
        logits_t0, seeds, seq_lens_t0, temperature=0.8, top_k=50, top_p=0.9
    )
    _ = sampler.sample(
        logits_t1, seeds, seq_lens_t1, temperature=0.8, top_k=50, top_p=0.9
    )
    sample_t0_after_rollback = sampler.sample(
        logits_t0, seeds, seq_lens_t0, temperature=0.8, top_k=50, top_p=0.9
    )
    assert torch.equal(sample_t0_run1, sample_t0_after_rollback)

    # Also verify CPU pinned seq_lens/seeds work cleanly
    seeds_cpu = torch.tensor([101, 202, 303, 404], dtype=torch.int32, pin_memory=True)
    seq_lens_cpu = torch.tensor([17, 32, 8, 64], dtype=torch.int32, pin_memory=True)
    sample_cpu_meta = sampler.sample(
        logits_t0, seeds_cpu, seq_lens_cpu, temperature=0.8, top_k=50, top_p=0.9
    )
    assert torch.equal(sample_t0_run1, sample_cpu_meta)
    assert calls.count("top_k_top_p") == 4

    # 2. Pure top-p (top_k=-1, top_p=0.9) -> top_p_sampling_from_probs directly
    calls.clear()
    p1 = sampler.sample(logits_t0, seeds, seq_lens_t0, temperature=0.8, top_k=-1, top_p=0.9)
    p2 = sampler.sample(logits_t0, seeds, seq_lens_t0, temperature=0.8, top_k=-1, top_p=0.9)
    assert torch.equal(p1, p2)
    assert calls == ["top_p", "top_p"]

    # 3. Pure top-k (top_k=8, top_p=1.0) -> top_k_sampling_from_probs directly
    calls.clear()
    k1 = sampler.sample(logits_t0, seeds, seq_lens_t0, temperature=0.8, top_k=8, top_p=1.0)
    k2 = sampler.sample(logits_t0, seeds, seq_lens_t0, temperature=0.8, top_k=8, top_p=1.0)
    assert torch.equal(k1, k2)
    assert calls == ["top_k", "top_k"]

    # 4. Unmasked stochastic (top_k=-1, top_p=1.0) -> sampling_from_probs directly
    calls.clear()
    u1 = sampler.sample(logits_t0, seeds, seq_lens_t0, temperature=0.8, top_k=-1, top_p=1.0)
    u2 = sampler.sample(logits_t0, seeds, seq_lens_t0, temperature=0.8, top_k=-1, top_p=1.0)
    assert torch.equal(u1, u2)
    assert calls == ["plain", "plain"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_decode_plan_with_q_lens_gt_one_prepares_positions_and_matches_ref() -> None:
    device = torch.device("cuda")
    page_size = 16
    kv_pool = KVPool(
        num_layers=2, num_kv_heads=8, head_dim=128, num_pages=16,
        page_size=page_size, max_batch=4, max_pages_per_req=4,
        dtype=torch.bfloat16, device=device,
    )
    plan = _make_plan_view(
        step_id=20,
        step_mode=StepMode.DECODE,
        req_slots=[0, 1],
        q_lens=[3, 2],
        seq_lens=[8, 7],
        page_delta_req_slots=[0, 1],
        page_delta_logical_pages=[0, 0],
        page_delta_physical_pages=[2, 5],
    )
    kv_store = KVStoreAdapter(
        rope_theta=1_000_000.0, max_batch=4, max_tokens=32,
        max_pages_per_req=4, device=device,
    )
    kv_store.apply_page_deltas(plan, kv_pool)
    kv_store.prepare(plan, kv_pool)
    assert kv_store._meta.qo_indptr_gpu[:3].tolist() == [0, 3, 5]
    assert kv_store._meta.tok_pos_gpu[:5].tolist() == [5, 6, 7, 5, 6]

    q = torch.randn(5, 16, 128, dtype=torch.bfloat16, device=device)
    k = torch.randn(5, 8, 128, dtype=torch.bfloat16, device=device)
    v = torch.randn(5, 8, 128, dtype=torch.bfloat16, device=device)
    attn = FlashInferAttentionAdapter(
        max_batch=4, max_pages=16, num_qo_heads=16, num_kv_heads=8,
        head_dim=128, page_size=page_size, max_total_num_rows=32,
        dtype=torch.bfloat16, device=device,
    )
    attn.prepare(plan, kv_pool)
    ref = TorchRefAttentionAdapter()
    ref.prepare(plan, kv_pool)
    kv_store.append_kv(q, k, v, plan, kv_pool, layer_idx=0)
    out = torch.empty_like(q)
    out_ref = torch.empty_like(q)
    attn.forward(q, k, v, kv_pool, 0, out)
    ref.forward(q, k, v, kv_pool, 0, out_ref)
    assert _cosine_sim(out, out_ref) >= 0.999



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kv_store_device_metadata_matches_cpu_metadata() -> None:
    device = torch.device("cuda")
    page_size = 4
    q_len = 4
    kv_pool = KVPool(
        num_layers=2,
        num_kv_heads=1,
        head_dim=8,
        num_pages=16,
        page_size=page_size,
        max_batch=2,
        max_pages_per_req=4,
        dtype=torch.bfloat16,
        device=device,
    )
    kv_store = KVStoreAdapter(
        rope_theta=1_000_000.0,
        max_batch=2,
        max_tokens=64,
        max_pages_per_req=4,
        device=device,
        kv_dtype=torch.bfloat16,
    )
    plan = _make_plan_view(
        step_id=12,
        step_mode=StepMode.DECODE,
        req_slots=[0, 1],
        q_lens=[q_len, q_len],
        seq_lens=[5 + q_len, 7 + q_len],
        page_delta_req_slots=[0, 0, 0, 1, 1, 1],
        page_delta_logical_pages=[0, 1, 2, 0, 1, 2],
        page_delta_physical_pages=[5, 1, 7, 0, 3, 9],
    )
    kv_store.apply_page_deltas(plan, kv_pool)

    kv_store.prepare(plan, kv_pool)
    meta = kv_store.metadata
    total_pages = int(meta.kv_indptr_gpu[2].item())
    expected_qo = meta.qo_indptr_gpu[:3].clone()
    expected_kv_indptr = meta.kv_indptr_gpu[:3].clone()
    expected_last = meta.kv_last_page_len_gpu[:2].clone()
    expected_indices = meta.kv_indices_gpu[:total_pages].clone()
    expected_tok_pos = meta.tok_pos_gpu[: 2 * q_len].clone()
    expected_tok_batch = meta.tok_batch_idx_gpu[: 2 * q_len].clone()

    context_lens_gpu = torch.tensor([5, 7], dtype=torch.long, device=device)
    kv_store.prepare_verify_device(plan, kv_pool, context_lens_gpu, q_len=q_len)

    assert torch.equal(meta.qo_indptr_gpu[:3], expected_qo)
    assert torch.equal(meta.kv_indptr_gpu[:3], expected_kv_indptr)
    assert torch.equal(meta.kv_last_page_len_gpu[:2], expected_last)
    assert torch.equal(meta.kv_indices_gpu[:total_pages], expected_indices)
    assert torch.equal(meta.tok_pos_gpu[: 2 * q_len], expected_tok_pos)
    assert torch.equal(meta.tok_batch_idx_gpu[: 2 * q_len], expected_tok_batch)
    assert expected_qo.tolist() == [0, 4, 8]
    assert expected_kv_indptr.tolist() == [0, 3, 6]
    assert expected_last.tolist() == [1, 3]
    assert expected_tok_pos.tolist() == [5, 6, 7, 8, 7, 8, 9, 10]
    assert expected_tok_batch.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert kv_store._prepared_key == (id(kv_pool), 12, 2, 2 * q_len)
    assert kv_store._prepared_batch == 2
    assert kv_store._prepared_nnz == 2 * q_len
    assert kv_store._prepared_for_graph is False
    assert kv_store._prepared_is_decode_fast is False
    assert kv_store._prepared_total_pages == meta.kv_indices_gpu.numel()


@pytest.mark.parametrize("device_name", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_kv_store_prepare_verify_device_packed_metadata(device_name: str) -> None:
    device = torch.device(device_name)
    page_size = 4
    width = 4
    batch = 3
    kv_pool = KVPool(
        num_layers=1,
        num_kv_heads=1,
        head_dim=8,
        num_pages=16,
        page_size=page_size,
        max_batch=batch,
        max_pages_per_req=4,
        dtype=torch.bfloat16,
        device=device,
    )
    page_table = torch.tensor(
        [
            [5, 6, 7, 8],
            [9, 10, 11, 12],
            [1, 2, 3, 4],
        ],
        dtype=torch.int32,
        device=device,
    )
    kv_pool.page_table_gpu.copy_(page_table)
    kv_store = KVStoreAdapter(
        rope_theta=1_000_000.0,
        max_batch=batch,
        max_tokens=32,
        max_pages_per_req=4,
        device=device,
        kv_dtype=torch.bfloat16,
    )
    plan = _make_plan_view(
        step_id=17,
        step_mode=StepMode.DECODE,
        req_slots=[2, 0, 1],
        q_lens=[width] * batch,
        seq_lens=[2 + width, 3 + width, 7 + width],
    )
    context_lens = torch.tensor([2, 3, 7], dtype=torch.long, device=device)
    verify_lens = torch.tensor([1, 3, 4], dtype=torch.int32, device=device)
    total_rows = 8
    meta = kv_store.metadata

    kv_store.prepare_verify_device_packed(
        plan, kv_pool, context_lens, verify_lens, total_rows
    )

    assert meta.qo_indptr_gpu[: batch + 1].tolist() == [0, 1, 4, 8]
    assert meta.kv_indptr_gpu[: batch + 1].tolist() == [0, 1, 3, 6]
    assert meta.seq_lens_gpu[:batch].tolist() == [3, 6, 11]
    assert meta.kv_last_page_len_gpu[:batch].tolist() == [3, 2, 3]
    assert meta.pages_per_req_gpu[:batch].tolist() == [1, 2, 3]
    assert meta.kv_indices_gpu[:6].tolist() == [1, 5, 6, 9, 10, 11]
    assert meta.tok_pos_gpu[:total_rows].tolist() == [2, 3, 4, 5, 7, 8, 9, 10]
    assert meta.tok_batch_idx_gpu[:total_rows].tolist() == [
        0,
        1,
        1,
        1,
        2,
        2,
        2,
        2,
    ]
    assert kv_store._prepared_key == (id(kv_pool), 17, batch, total_rows)
    assert kv_store._prepared_batch == batch
    assert kv_store._prepared_nnz == total_rows
    assert kv_store._prepared_total_pages == meta.kv_indices_gpu.numel()
    assert kv_store._prepared_for_graph is False
    assert kv_store._prepared_is_decode_fast is False

    with pytest.raises(ValueError, match="verify_width"):
        kv_store.prepare_verify_device_packed(
            plan, kv_pool, context_lens, verify_lens, batch * width + 1
        )

    # Full verify metadata reserves the extra scratch token slot in the workspace.
    small_store = KVStoreAdapter(
        rope_theta=1_000_000.0,
        max_batch=batch,
        max_tokens=1,
        max_pages_per_req=4,
        device=device,
    )
    small_store.prepare_verify_device(plan, kv_pool, context_lens, q_len=width)
    assert small_store.metadata.max_tokens >= batch * width + 1

    src = inspect.getsource(KVStoreAdapter.prepare_verify_device_packed)
    for token in (
        ".item(",
        ".tolist(",
        ".cpu(",
        ".numpy(",
        "masked_select",
        "nonzero(",
    ):
        assert token not in src, f"prepare_verify_device_packed contains {token!r}"


def test_adallm_prepare_verify_device_sets_batch_and_max_q_len() -> None:
    adapters = pytest.importorskip("finfer.adapters.attention_adallm")
    adapter = adapters.AdaLLMFP8AttentionAdapter.__new__(
        adapters.AdaLLMFP8AttentionAdapter
    )
    adapter.prepare_verify_device(batch=2, max_q_len=8)
    assert adapter._batch == 2
    assert adapter._max_q_len == 8
    adapter.prepare_verify_device(1, 4)
    assert adapter._batch == 1
    assert adapter._max_q_len == 4


def test_adallm_prepare_uses_prefill_path_for_multi_token_decode_plan() -> None:
    adapters = pytest.importorskip("finfer.adapters.attention_adallm")
    adapter = adapters.AdaLLMFP8AttentionAdapter.__new__(
        adapters.AdaLLMFP8AttentionAdapter
    )
    plan = _make_plan_view(
        step_id=21,
        step_mode=StepMode.DECODE,
        req_slots=[0],
        q_lens=[3],
        seq_lens=[8],
    )
    adapter.prepare(plan, None)
    assert adapter._max_q_len == 3
