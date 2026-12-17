"""Draft vocabulary projection and multi-request Markov chain regressions."""

import pytest
import torch
import torch.nn.functional as F

from test_dspark import write_tiny_dspark_checkpoint
from finfer import DSparkDraftModel


@pytest.mark.parametrize("ids", [[], [-1], [32], [9, 9], [1.2], [True]])
def test_invalid_draft_vocab(tmp_path, ids):
    with pytest.raises(ValueError, match="draft_vocab_ids"):
        DSparkDraftModel(write_tiny_dspark_checkpoint(tmp_path), draft_vocab_ids=ids)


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
