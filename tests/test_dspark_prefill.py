"""DSpark mixed prefill must not redirect captured buffers or quantize stale rows."""

from pathlib import Path

import pytest
import torch

from finfer import DSparkDraftModel, EngineBuilder, Qwen3

_TARGET = Path("/home/lzy/models/Qwen3-4B-NVFP4")
_DRAFT = Path("/home/lzy/models/Qwen3-4B-DSpark-block7")


@pytest.mark.skipif(not _TARGET.is_dir(), reason="Qwen3 config required")
def test_verify_scratch_preserves_prefill_capacity() -> None:
    model = Qwen3(_TARGET, device="cpu")
    model.allocate_scratch(32)
    before = model._get_qkv_attn_bufs(32)
    # DSpark capture requests only batch * verify_width rows after builder allocation.
    model.allocate_scratch(16)
    after = model._get_qkv_attn_bufs(32)
    assert [t.data_ptr() for t in before] == [t.data_ptr() for t in after]


@pytest.mark.skipif(
    not torch.cuda.is_available() or not (_TARGET.is_dir() and _DRAFT.is_dir()),
    reason="CUDA and Qwen3-4B NVFP4 + DSpark required",
)
def test_mixed_prefill_graph_padded_aux_parity_zero_allocations() -> None:
    engine = EngineBuilder(
        model=Qwen3(_TARGET),
        draft_model=DSparkDraftModel(_DRAFT),
        max_batch=2,
        max_seq_len=128,
        max_prefill_tokens=32,
        vram_budget_gb=5.5,
        prefill_graph_buckets=(7, 16),
    ).build()
    try:
        ex = engine.executor
        small, graph = ex._prefill_graphs
        assert small.aux_hidden.data_ptr() == graph.aux_hidden.data_ptr()
        engine.submit([785, 6722, 315, 9625, 374], max_new_tokens=2, ignore_eos=True)
        engine.step_with_outputs()
        engine.submit(list(range(120, 131)), max_new_tokens=1, ignore_eos=True)
        hdr = ex.core.schedule_step(0, allow_mixed=True)
        plan = ex.plan_ring.view(hdr[0], hdr)
        assert plan.is_prefill and plan.is_decode and plan.q_lens.tolist() == [1, 11]
        ex.kv_store.apply_page_deltas(plan, ex.kv_pool)
        ex.kv_store.prepare(plan, ex.kv_pool)
        ex.attention.prepare(plan, ex.kv_pool)
        args = plan, ex.kv_pool, ex.attention, ex.kv_store
        ref, aux = ex.model.forward_step_with_hidden(*args, ex.spec_runner.target_layer_ids)
        ex.model.forward_step_prefill_graph(graph, *args)
        # Even a large stale value must not set the dynamic FP8 activation scale.
        graph.buffers[-1][plan.num_tokens:].fill_(1e8)
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        logits = ex.model.forward_step_prefill_graph(graph, *args)
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
        torch.testing.assert_close(graph.aux_hidden[:plan.num_tokens], aux, rtol=0, atol=0)
        torch.testing.assert_close(logits, ref, rtol=0, atol=0)
        ex.core.complete_step(plan.step_id, logits.argmax(dim=-1).tolist(), 0)
        assert ex.core.leaked_pages() == 0
    finally:
        engine.close()
