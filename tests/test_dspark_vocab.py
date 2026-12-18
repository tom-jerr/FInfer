"""Draft vocabulary projection and multi-request Markov chain regressions."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from test_dspark import write_tiny_dspark_checkpoint
from finfer import DSparkDraftModel


@pytest.mark.parametrize("ids", [[], [-1], [32], [9, 9], [1.2], [True]])
def test_invalid_draft_vocab(tmp_path, ids):
    with pytest.raises(ValueError, match="draft_vocab_ids"):
        DSparkDraftModel(write_tiny_dspark_checkpoint(tmp_path), draft_vocab_ids=ids)


@pytest.mark.parametrize("ids", [[8, 1], [8, 1, 31]])
@pytest.mark.parametrize("has_embed", [True, False])
def test_compact_draft_uses_trained_embedding_with_target_fallback(tmp_path, ids, has_embed):
    path = write_tiny_dspark_checkpoint(tmp_path)
    weights = load_file(path / "model.safetensors")
    if not has_embed:
        del weights["embed_tokens.weight"]
        save_file(weights, path / "new.safetensors.tmp")
        (path / "new.safetensors.tmp").replace(path / "model.safetensors")
    draft = DSparkDraftModel(path, dtype=torch.float32, draft_vocab_ids=ids)
    target = torch.zeros(32, 16)
    estimate = draft.estimate_weight_bytes()
    draft.load_weights()
    draft.attach_shared_modules(target, torch.nn.Linear(16, 32, bias=False))
    expected = target.clone()
    if has_embed:
        selected = ids + [31]
        expected[selected] = weights["embed_tokens.weight"][selected]
    tokens = torch.tensor([[1, 31], [8, 31], [30, 31]])
    assert torch.equal(draft._embed_block(tokens), expected[tokens])
    assert not target.any()
    assert draft.estimate_weight_bytes() == estimate


@pytest.mark.parametrize("ids", [range(8), [26, 7, 14, 2, 22]])
def test_draft_vocab_greedy_confidence_and_rejection_probs(tmp_path, ids):
    path = write_tiny_dspark_checkpoint(tmp_path)
    full = DSparkDraftModel(path, dtype=torch.float32)
    draft = DSparkDraftModel(path, dtype=torch.float32, draft_vocab_ids=ids)
    gen = torch.Generator().manual_seed(42)
    head = torch.nn.Linear(16, 32, bias=False).requires_grad_(False)
    head.weight.normal_(generator=gen)
    for model in (full, draft):
        model.load_weights()
        model.attach_shared_modules(torch.empty(32, 16), head)
    assert draft.draft_vocab_size == len(ids)
    assert draft.config.vocab_size == 32
    assert draft.markov_head.markov_w2.weight.shape == (len(ids), 4)
    if isinstance(ids, range):
        assert draft._shared_lm_head.weight.data_ptr() == head.weight.data_ptr()
    keep = torch.tensor(sorted(ids))
    anchor = torch.tensor([31, 11, 19, 29])
    hidden = torch.randn((4, 3, 16), generator=gen)
    logits = draft.compute_base_logits(hidden)
    expected_logits = full.compute_base_logits(hidden)
    torch.testing.assert_close(logits, expected_logits[..., keep])
    drop = torch.ones(32, dtype=torch.bool)
    drop[keep] = False
    expected_logits[..., drop] = -torch.inf
    expected = full.sample_markov_greedy(anchor, expected_logits)
    actual = draft.sample_markov_greedy(anchor, logits)
    assert torch.equal(actual, expected)
    torch.testing.assert_close(
        draft.compute_confidence(hidden, anchor, actual),
        full.compute_confidence(hidden, anchor, expected),
    )
    params = dict(
        temperatures=torch.ones(4), top_ks=torch.full((4,), -1),
        top_ps=torch.ones(4), seeds=anchor, offsets=anchor,
    )
    sampled, probs = draft.sample_markov_stochastic(anchor, logits, **params)
    assert probs.shape == (4, 3, 32)
    assert not probs[..., drop].any()
    assert not drop[sampled].any()
    prev = torch.cat((anchor[:, None], sampled[:, :-1]), dim=1)
    bias = full.markov_head.markov_w2(full.markov_head.markov_w1.weight[prev])
    torch.testing.assert_close(probs, torch.softmax(expected_logits + bias, dim=-1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("ids", [None, [2, 5, 9, 16]])
def test_four_independent_markov_chains_replay(tmp_path, ids):
    draft = DSparkDraftModel(
        write_tiny_dspark_checkpoint(tmp_path, block_size=7),
        device="cuda", draft_vocab_ids=ids,
    )
    draft.load_weights()
    # Pad tiny rank 4 to exercise the fused BF16 path with production rank.
    for proj in (draft.markov_head.markov_w1, draft.markov_head.markov_w2):
        proj.weight = torch.nn.Parameter(F.pad(proj.weight, (0, 252)), requires_grad=False)
    w1, w2 = draft.markov_head.markov_w1.weight, draft.markov_head.markov_w2.weight
    w1.zero_()
    w2.zero_()
    for lane, token in enumerate([2, 5, 9, 16]):
        w1[20 + lane, lane] = w1[token, lane] = 1
        w2[lane if ids else token, lane] = 2
    anchors = torch.arange(20, 24, device="cuda")[:, None].repeat(1, 8)[:, 0]
    logits = torch.zeros((4, 7, draft.draft_vocab_size), device="cuda", dtype=torch.bfloat16)
    out = torch.zeros((4, 7), device="cuda", dtype=torch.long)
    expected = torch.tensor([2, 5, 9, 16], device="cuda")[:, None].expand_as(out)
    draft.sample_markov_greedy(anchors, logits, out=out)
    assert torch.equal(out, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        draft.sample_markov_greedy(anchors, logits, out=out)
    anchors.copy_(anchors.flip(0))
    before = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
    assert torch.equal(out, expected.flip(0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_compact_draft_single_graph_matches_split():
    from finfer import EngineBuilder, Qwen3
    from test_dspark import _TARGET_DIR, _DRAFT_DIR

    if not all(Path(path).is_dir() for path in (_TARGET_DIR, _DRAFT_DIR)):
        pytest.skip("local Qwen3-4B weights required")
    ids = list(range(4096)) + [151645]
    engine = EngineBuilder(
        model=Qwen3(_TARGET_DIR, device="cuda"),
        draft_model=DSparkDraftModel(_DRAFT_DIR, draft_vocab_ids=ids),
        draft_graph_mode="single", max_batch=2, max_seq_len=128,
        max_prefill_tokens=64, vram_budget_gb=5.5,
    ).build()
    try:
        ex = engine.executor
        runner = ex.spec_runner
        assert runner._graph_buffers["base_logits"].shape[-1] == len(ids)
        assert runner._graph_buffers["verify_logits"].shape[-1] == 151936
        for i in (1, 2):
            engine.submit([785, 6722, 315, 9625, i], max_new_tokens=16, ignore_eos=True)
        engine.step_with_outputs()
        hdr = ex.core.schedule_step(0, allow_mixed=False)
        plan = ex.plan_ring.view(hdr[0], hdr)
        ex.kv_store.apply_page_deltas(plan, ex.kv_pool)
        key = (2, 16, "compact")
        whole = Mock(wraps=runner._greedy_graphs[key])
        runner._greedy_graphs[key] = whole
        full = runner.launch_decode_device(plan, initial_state=True, buf_idx=0, total_budget=16)
        whole.replay.assert_called_once_with()
        runner._greedy_graphs.pop(key)
        split = runner.launch_decode_device(plan, initial_state=True, buf_idx=1, total_budget=16)
        for field in ("tokens", "counts", "margins", "confidence", "verify_lens"):
            assert torch.equal(getattr(full, field), getattr(split, field)), field
        ex._abort_spec_steps([plan.step_id])
        assert ex.core.leaked_pages() == 0
    finally:
        engine.close()
