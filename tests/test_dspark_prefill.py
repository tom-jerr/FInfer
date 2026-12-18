"""DSpark mixed prefill must not redirect captured buffers or quantize stale rows."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from finfer import DSparkDraftModel, EngineBuilder, Qwen3
from finfer.adapters.linear_torch import TorchLinearAdapter
from finfer.runtime.executor import Executor

_TARGET = Path("/home/lzy/models/Qwen3-4B-NVFP4")
_DRAFT = Path("/home/lzy/models/Qwen3-4B-DSpark-block7")


def test_default_split_graphs_cover_batch_three():
    builder = EngineBuilder(model=object(), draft_model=object(), max_batch=4)
    assert builder.cuda_graph_buckets == (1, 2, 3, 4)
    assert builder.draft_graph_mode == "split"


def test_verify_head_writes_only_live_rows_directly():
    hidden = torch.randn(4, 7)
    head = TorchLinearAdapter(torch.randn(16, 7))
    model = SimpleNamespace(
        lm_head=head, _aux_targets=lambda *args: (),
        _forward_transformer_layers=lambda *args, **kwargs: hidden,
    )
    seen = []
    head.register_forward_hook(lambda _, args, output: seen.append(output.data_ptr()))
    out = torch.zeros(8, 16)
    Qwen3.forward_step_verify_graph(model, 2, 4, torch.zeros(8), out, torch.empty(4),
                                   None, None, None, ())
    torch.testing.assert_close(out[:4], hidden @ head.weight.T)
    assert not out[4:].any()
    assert seen == [out.data_ptr()]


def test_prefill_graph_respects_kernel_row_range() -> None:
    gemm = SimpleNamespace(input_ids=torch.empty(16), min_tokens=8)
    ex = SimpleNamespace(_prefill_graphs=(gemm,))
    assert Executor._pick_prefill_graph(ex, 7) is None
    assert Executor._pick_prefill_graph(ex, 8) is gemm
    assert Executor._pick_prefill_graph(ex, 16) is gemm
    assert Executor._pick_prefill_graph(ex, 17) is None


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
        prefill_graph_buckets=(7, 16, 32),
    ).build()
    try:
        ex = engine.executor
        small, graph, larger = ex._prefill_graphs
        assert (small.min_tokens, graph.min_tokens, larger.min_tokens) == (1, 8, 17)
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
        runner = ex.spec_runner
        pool = runner.draft_kv_pool
        meta = ex.kv_store.metadata
        positions = meta.tok_pos_gpu[:plan.num_tokens]
        slots = meta.req_slots_gpu.index_select(0, meta.tok_batch_idx_gpu[:plan.num_tokens])
        runner.draft_model.write_context_kv(
            aux, positions, slots, ex.kv_pool.page_table_gpu, pool
        )
        expected_kv = pool.kv_cache[:, :pool.num_pages].clone()
        ex.model.forward_step_prefill_graph(graph, *args)
        # Even a large stale value must not set the dynamic FP8 activation scale.
        graph.buffers[-1][plan.num_tokens:].fill_(1e8)
        # Force the graph to actually write all live draft rows again.
        pages = ex.kv_pool.page_table_gpu[slots, positions // pool.page_size]
        pool.kv_cache[:, pages, :, positions % pool.page_size] = 0
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        logits = ex.model.forward_step_prefill_graph(graph, *args)
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
        torch.testing.assert_close(graph.aux_hidden[:plan.num_tokens], aux, rtol=0, atol=0)
        torch.testing.assert_close(logits, ref, rtol=0, atol=0)
        torch.testing.assert_close(pool.kv_cache[:, :pool.num_pages], expected_kv, rtol=0, atol=0)
        ex.core.complete_step(plan.step_id, logits.argmax(dim=-1).tolist(), 0)
        assert ex.core.leaked_pages() == 0
    finally:
        engine.close()


@pytest.mark.skipif(
    not torch.cuda.is_available() or not (_TARGET.is_dir() and _DRAFT.is_dir()),
    reason="CUDA and Qwen3-4B NVFP4 + DSpark required",
)
@pytest.mark.parametrize("outcome", ["finish", "cancel_decode", "error"])
def test_prefill_arrival_overlaps_full_decode_graphs(monkeypatch, outcome) -> None:
    engine = EngineBuilder(
        model=Qwen3(_TARGET), draft_model=DSparkDraftModel(_DRAFT),
        max_batch=2, max_seq_len=128, max_prefill_tokens=64,
        prefill_graph_buckets=(7, 16), vram_budget_gb=5.5,
    ).build()
    try:
        ex = engine.executor
        runner = ex.spec_runner
        events = []
        for label, graph in (
            ("draft", runner._draft_backbone_graphs[1]),
            ("markov", runner._draft_greedy_tail_graphs[1]),
            ("verify", runner._verify_forward_graphs[1, 8, "compact"]),
            ("commit", runner._verify_greedy_epilogue_graphs[1, 8, "compact"]),
            ("prefill", ex._prefill_graphs[1].segments[0]),
        ):
            def replay(name=label, run=graph.replay):
                events.append(name)
                run()
            monkeypatch.setattr(graph, "replay", replay)
        read = runner.read_device_tokens

        def readback(*args, **kwargs):
            events.append("read")
            return read(*args, **kwargs)

        monkeypatch.setattr(runner, "read_device_tokens", readback)
        first, slot, gen = engine.submit([785, 6722, 315, 9625, 374], max_new_tokens=18, ignore_eos=True)
        engine.step_overlap_with_outputs()
        assert engine.step_overlap_with_outputs() == []
        second, *_ = engine.submit(list(range(120, 132)), max_new_tokens=4, ignore_eos=True)
        emitted = engine.step_overlap_with_outputs()
        assert events == ["draft", "markov", "verify", "commit", "prefill", "read"]
        assert emitted and all(row[0] == first for row in emitted)
        if outcome == "cancel_decode":
            engine.cancel(slot, gen)
        if outcome == "error":
            def fail(*args, **kwargs):
                raise RuntimeError("prefill completion failed")
            monkeypatch.setattr(ex, "_finish_synced_tokens", fail)
            with pytest.raises(RuntimeError, match="prefill completion failed"):
                engine.step_overlap_with_outputs()
            assert engine.outputs(second).cancelled
            engine.cancel(slot, gen)
            assert engine.active_pages() == ex.core.leaked_pages() == 0
            return
        assert engine.step_overlap_with_outputs()[0][0] == second
        engine.run_until_done(overlap=True)
        if outcome == "finish":
            assert len(engine.outputs(first).token_ids) == 18
        else:
            assert engine.outputs(first).cancelled
        assert len(engine.outputs(second).token_ids) == 4
        assert engine.active_pages() == ex.core.leaked_pages() == 0
    finally:
        engine.close()
