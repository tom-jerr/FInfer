from __future__ import annotations

from pathlib import Path
import json
import sys

_PYTHON_ROOT = str(Path(__file__).resolve().parents[1] / "python")
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

import pytest
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from finfer import DSparkConfig, DSparkDraftModel, EngineBuilder, KVPool, Qwen3

_QWEN3_06B = "/home/lzy/models/Qwen3-0.6B"
_DSPARK_4B = "/home/lzy/models/Qwen3-4B-DSpark-block7"


@pytest.mark.skipif(
    not torch.cuda.is_available() or not Path(_QWEN3_06B).is_dir(),
    reason="CUDA and Qwen3-0.6B required",
)
def test_qwen3_aux_hidden_matches_hf_output_hidden_states() -> None:
    from transformers import AutoModelForCausalLM

    engine = EngineBuilder(
        model=Qwen3(_QWEN3_06B, device="cuda"),
        max_batch=1,
        max_seq_len=64,
        max_prefill_tokens=32,
        enable_cuda_graph=False,
        enable_overlap=False,
        enable_mixed_batch=False,
    ).build()
    ex = engine.executor
    ids = [10, 20, 30, 40, 50, 60, 70, 80]
    engine.submit(ids, max_new_tokens=1)
    hdr = ex.core.schedule_step(0)
    assert hdr is not None
    plan = ex.plan_ring.view(hdr[0], hdr)
    ex.kv_store.apply_page_deltas(plan, ex.kv_pool)
    ex.kv_store.prepare(plan, ex.kv_pool)
    ex.attention.prepare(plan, ex.kv_pool)

    aux_layers = (0, 4, 27)
    logits, aux = ex.model.forward_step_with_hidden(
        plan, ex.kv_pool, ex.attention, ex.kv_store, aux_layers, return_all_logits=True
    )
    # Eager attention avoids SDPA bf16 rounding that drifts past the 0.999 parity threshold.
    hf = (
        AutoModelForCausalLM.from_pretrained(
            _QWEN3_06B, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .to("cuda")
        .eval()
    )
    with torch.inference_mode():
        # transformers >=5 ties hidden_states[-1] to the post-final-norm output by default;
        # disable it to compare against the raw residual stream after the last layer.
        out = hf(
            torch.tensor([ids], device="cuda"),
            output_hidden_states=True,
            tie_last_hidden_states=False,
        )
    expected = torch.cat([out.hidden_states[k + 1][0] for k in aux_layers], dim=-1)
    assert aux.shape == (len(ids), len(aux_layers) * 1024)
    assert logits.shape == (len(ids), 151936)
    cos = F.cosine_similarity(aux.float(), expected.float(), dim=-1)
    assert float(cos.min().item()) >= 0.999

    with pytest.raises(ValueError):
        ex.model.forward_step_with_hidden(
            plan, ex.kv_pool, ex.attention, ex.kv_store, (99,)
        )


def write_tiny_dspark_checkpoint(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    config = {
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "vocab_size": 32,
        "block_size": 3,
        "mask_token_id": 31,
        "target_layer_ids": [0, 1],
        "num_target_layers": 2,
        "markov_rank": 4,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000,
        "max_position_embeddings": 128,
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")

    g = torch.Generator().manual_seed(0)
    shapes: dict[str, tuple[int, ...]] = {
        "embed_tokens.weight": (32, 16),
        "lm_head.weight": (32, 16),
        "fc.weight": (16, 32),
        "hidden_norm.weight": (16,),
        "norm.weight": (16,),
        "markov_head.markov_w1.weight": (32, 4),
        "markov_head.markov_w2.weight": (32, 4),
        "confidence_head.proj.weight": (1, 20),
        "confidence_head.proj.bias": (1,),
    }
    for i in range(2):
        p = f"layers.{i}"
        shapes |= {
            f"{p}.input_layernorm.weight": (16,),
            f"{p}.post_attention_layernorm.weight": (16,),
            f"{p}.self_attn.q_norm.weight": (8,),
            f"{p}.self_attn.k_norm.weight": (8,),
            f"{p}.self_attn.q_proj.weight": (16, 16),
            f"{p}.self_attn.k_proj.weight": (8, 16),
            f"{p}.self_attn.v_proj.weight": (8, 16),
            f"{p}.self_attn.o_proj.weight": (16, 16),
            f"{p}.mlp.gate_proj.weight": (24, 16),
            f"{p}.mlp.up_proj.weight": (24, 16),
            f"{p}.mlp.down_proj.weight": (16, 24),
        }
    tensors = {
        name: torch.randn(shape, generator=g, dtype=torch.float32)
        for name, shape in shapes.items()
    }
    save_file(tensors, str(root / "model.safetensors"))
    return root


def test_dspark_config_and_weight_loader(tmp_path: Path) -> None:
    path = write_tiny_dspark_checkpoint(tmp_path)
    draft = DSparkDraftModel(path, device="cpu", dtype=torch.float32)
    assert draft.verify_width == 4
    assert draft.target_layer_ids == (0, 1)
    assert draft.mask_token_id == 31
    assert draft.config.gamma == 3
    assert draft.estimate_weight_bytes() == 19028  # float32 bytes; valid before load
    draft.load_weights()
    assert draft.estimate_weight_bytes() == 19028  # excludes shared embed/lm_head
    embed = torch.zeros(32, 16, dtype=torch.float32)
    head = torch.nn.Linear(16, 32, bias=False, dtype=torch.float32)
    draft.attach_shared_modules(embed, head)
    assert draft._shared_embed_tokens is embed
    assert draft._shared_lm_head is head


def test_dspark_loader_rejects_missing_or_mismatched_weights(tmp_path: Path) -> None:
    path = write_tiny_dspark_checkpoint(tmp_path / "bad")
    with safe_open(str(path / "model.safetensors"), framework="pt") as f:
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    tensors.pop("layers.0.self_attn.q_proj.weight")
    save_file(tensors, str(path / "model.safetensors"))
    draft = DSparkDraftModel(path, device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match="layers.0.self_attn.q_proj.weight"):
        draft.load_weights()

    tensors["layers.0.self_attn.q_proj.weight"] = torch.zeros(8, 16)
    save_file(tensors, str(path / "model.safetensors"))
    with pytest.raises(ValueError, match="layers.0.self_attn.q_proj.weight"):
        draft.load_weights()


def test_dspark_config_requires_checkpoint_keys(tmp_path: Path) -> None:
    path = write_tiny_dspark_checkpoint(tmp_path)
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    cfg.pop("block_size")
    (path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="block_size"):
        DSparkConfig.from_json(path / "config.json")


def _tiny_draft_with_shared(root: Path) -> DSparkDraftModel:
    path = write_tiny_dspark_checkpoint(root)
    draft = DSparkDraftModel(path, device="cpu", dtype=torch.float32)
    draft.load_weights()
    with safe_open(str(path / "model.safetensors"), framework="pt") as handle:
        embed = handle.get_tensor("embed_tokens.weight").clone()
        lm_weight = handle.get_tensor("lm_head.weight").clone()
    lm_head = torch.nn.Linear(16, 32, bias=False, dtype=torch.float32)
    with torch.no_grad():
        lm_head.weight.copy_(lm_weight)
    draft.attach_shared_modules(embed, lm_head)
    return draft


def _tiny_kv_pool() -> KVPool:
    pool = KVPool(
        num_layers=2,
        num_kv_heads=1,
        head_dim=8,
        num_pages=8,
        page_size=4,
        max_batch=2,
        max_pages_per_req=8,
        dtype=torch.float32,
        device="cpu",
    )
    pool.page_table_gpu[0, :4] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    pool.page_table_gpu[1, :4] = torch.tensor([4, 5, 6, 7], dtype=torch.int32)
    return pool


def _ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def _ref_rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    head_dim = x.shape[-1]
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    freqs = positions.float()[..., None] * inv_freq
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos()[..., None, :]
    sin = emb.sin()[..., None, :]
    rot = torch.cat([-x[..., head_dim // 2 :], x[..., : head_dim // 2]], dim=-1)
    return (x.float() * cos + rot.float() * sin).to(x.dtype)


def _ref_context_kv(
    draft: DSparkDraftModel, packed_aux: torch.Tensor, positions: torch.Tensor
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    cfg = draft.config
    ctx = _ref_rmsnorm(
        F.linear(packed_aux, draft.fc.weight),
        draft.hidden_norm.weight,
        cfg.rms_norm_eps,
    )
    pairs = []
    for layer in draft.layers:
        attn = layer.self_attn
        k = F.linear(ctx, attn.k_proj.weight).view(
            -1, cfg.num_key_value_heads, cfg.head_dim
        )
        k = _ref_rope(
            _ref_rmsnorm(k, attn.k_norm.weight, cfg.rms_norm_eps),
            positions,
            cfg.rope_theta,
        )
        v = F.linear(ctx, attn.v_proj.weight).view(
            -1, cfg.num_key_value_heads, cfg.head_dim
        )
        pairs.append((k, v))
    return ctx, pairs


def _ref_block_hidden(
    draft: DSparkDraftModel,
    packed_aux: torch.Tensor,
    context_positions: torch.Tensor,
    anchor_token: int,
    *,
    context_len: int,
    causal: bool,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    cfg = draft.config
    embed = draft._shared_embed_tokens
    _, ctx_pairs = _ref_context_kv(draft, packed_aux, context_positions)
    input_ids = torch.full((cfg.gamma,), draft.mask_token_id, dtype=torch.long)
    input_ids[0] = anchor_token
    x = F.embedding(input_ids, embed)
    positions = context_len + torch.arange(cfg.gamma)
    scale = cfg.head_dim**-0.5
    repeat = cfg.num_attention_heads // cfg.num_key_value_heads
    block_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer_idx, layer in enumerate(draft.layers):
        attn = layer.self_attn
        h = _ref_rmsnorm(x, layer.input_layernorm.weight, cfg.rms_norm_eps)
        q = F.linear(h, attn.q_proj.weight).view(
            cfg.gamma, cfg.num_attention_heads, cfg.head_dim
        )
        q = _ref_rope(
            _ref_rmsnorm(q, attn.q_norm.weight, cfg.rms_norm_eps),
            positions,
            cfg.rope_theta,
        )
        k = F.linear(h, attn.k_proj.weight).view(
            cfg.gamma, cfg.num_key_value_heads, cfg.head_dim
        )
        k = _ref_rope(
            _ref_rmsnorm(k, attn.k_norm.weight, cfg.rms_norm_eps),
            positions,
            cfg.rope_theta,
        )
        v = F.linear(h, attn.v_proj.weight).view(
            cfg.gamma, cfg.num_key_value_heads, cfg.head_dim
        )
        block_kv.append((k, v))
        ctx_k, ctx_v = ctx_pairs[layer_idx]
        all_k = torch.cat([ctx_k, k], dim=0).repeat_interleave(repeat, dim=1)
        all_v = torch.cat([ctx_v, v], dim=0).repeat_interleave(repeat, dim=1)
        scores = torch.einsum("qhd,khd->qhk", q, all_k) * scale
        if causal:
            k_pos = torch.arange(context_len + cfg.gamma)[None, :]
            mask = k_pos <= positions[:, None]
            scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.einsum("qhk,khd->qhd", probs, all_v).reshape(
            cfg.gamma, cfg.num_attention_heads * cfg.head_dim
        )
        x = x + F.linear(attn_out, attn.o_proj.weight)
        h2 = _ref_rmsnorm(x, layer.post_attention_layernorm.weight, cfg.rms_norm_eps)
        gate = F.linear(h2, layer.mlp.gate_proj.weight)
        up = F.linear(h2, layer.mlp.up_proj.weight)
        x = x + F.linear(F.silu(gate) * up, layer.mlp.down_proj.weight)
    return _ref_rmsnorm(x, draft.norm.weight, cfg.rms_norm_eps), block_kv


def test_dspark_context_kv_matches_manual_projection(tmp_path: Path) -> None:
    draft = _tiny_draft_with_shared(tmp_path / "dspark")
    pool = _tiny_kv_pool()
    g = torch.Generator().manual_seed(7)
    packed_aux = torch.randn(6, 32, generator=g, dtype=torch.float32)
    positions = torch.arange(6, dtype=torch.long)
    req_slots = torch.zeros(6, dtype=torch.long)

    draft.write_context_kv(
        packed_aux, positions, req_slots, pool.page_table_gpu, pool
    )

    expected_ctx, expected_kv = _ref_context_kv(draft, packed_aux, positions)
    assert torch.allclose(
        draft.project_target_hidden(packed_aux), expected_ctx, atol=1e-4
    )
    for layer_idx, (exp_k, exp_v) in enumerate(expected_kv):
        for i in range(6):
            pos = int(positions[i])
            page = int(pool.page_table_gpu[int(req_slots[i]), pos // pool.page_size])
            off = pos % pool.page_size
            assert torch.allclose(
                pool.kv_cache[layer_idx, page, 0, off], exp_k[i], atol=1e-4
            )
            assert torch.allclose(
                pool.kv_cache[layer_idx, page, 1, off], exp_v[i], atol=1e-4
            )


def test_dspark_block_forward_is_non_causal_and_writes_block_kv(
    tmp_path: Path,
) -> None:
    draft = _tiny_draft_with_shared(tmp_path / "dspark")
    pool = _tiny_kv_pool()
    g = torch.Generator().manual_seed(7)
    packed_aux = torch.randn(6, 32, generator=g, dtype=torch.float32)
    context_positions = torch.arange(6, dtype=torch.long)
    context_req_slots = torch.zeros(6, dtype=torch.long)
    draft.write_context_kv(
        packed_aux, context_positions, context_req_slots, pool.page_table_gpu, pool
    )

    actual = draft.forward_block_hidden(
        anchor_tokens=torch.tensor([5]),
        context_lens=torch.tensor([6]),
        req_slots=torch.tensor([0]),
        page_table_gpu=pool.page_table_gpu,
        draft_kv_pool=pool,
    )

    ref_non_causal, block_kv = _ref_block_hidden(
        draft, packed_aux, context_positions, 5, context_len=6, causal=False
    )
    ref_causal, _ = _ref_block_hidden(
        draft, packed_aux, context_positions, 5, context_len=6, causal=True
    )
    assert actual.shape == (1, 3, 16)
    assert torch.allclose(actual[0], ref_non_causal, atol=1e-4)
    assert not torch.allclose(ref_non_causal, ref_causal, atol=1e-3)
    logits = draft.compute_base_logits(actual)
    assert logits.shape == (1, 3, 32)
    assert torch.allclose(logits, draft._shared_lm_head(actual), atol=1e-5)

    layer0_k, layer0_v = block_kv[0]
    for rel, pos in enumerate(range(6, 9)):
        page = int(pool.page_table_gpu[0, pos // pool.page_size])
        off = pos % pool.page_size
        assert torch.allclose(
            pool.kv_cache[0, page, 0, off], layer0_k[rel], atol=1e-4
        )
        assert torch.allclose(
            pool.kv_cache[0, page, 1, off], layer0_v[rel], atol=1e-4
        )


def test_dspark_block_forward_masks_per_request_context_len(
    tmp_path: Path,
) -> None:
    draft = _tiny_draft_with_shared(tmp_path / "dspark")
    pool = _tiny_kv_pool()
    g = torch.Generator().manual_seed(13)
    packed_a = torch.randn(6, 32, generator=g, dtype=torch.float32)
    packed_b = torch.randn(2, 32, generator=g, dtype=torch.float32)
    draft.write_context_kv(
        packed_a,
        torch.arange(6, dtype=torch.long),
        torch.zeros(6, dtype=torch.long),
        pool.page_table_gpu,
        pool,
    )
    draft.write_context_kv(
        packed_b,
        torch.arange(2, dtype=torch.long),
        torch.ones(2, dtype=torch.long),
        pool.page_table_gpu,
        pool,
    )

    actual = draft.forward_block_hidden(
        anchor_tokens=torch.tensor([5, 7]),
        context_lens=torch.tensor([6, 2]),
        req_slots=torch.tensor([0, 1]),
        page_table_gpu=pool.page_table_gpu,
        draft_kv_pool=pool,
    )

    ref_a, _ = _ref_block_hidden(
        draft, packed_a, torch.arange(6), 5, context_len=6, causal=False
    )
    ref_b, block_kv_b = _ref_block_hidden(
        draft, packed_b, torch.arange(2), 7, context_len=2, causal=False
    )
    assert actual.shape == (2, 3, 16)
    assert torch.allclose(actual[0], ref_a, atol=1e-4)
    assert torch.allclose(actual[1], ref_b, atol=1e-4)
    layer0_k, layer0_v = block_kv_b[0]
    for rel, pos in enumerate(range(2, 5)):
        page = int(pool.page_table_gpu[1, pos // pool.page_size])
        off = pos % pool.page_size
        assert torch.allclose(
            pool.kv_cache[0, page, 0, off], layer0_k[rel], atol=1e-4
        )
        assert torch.allclose(
            pool.kv_cache[0, page, 1, off], layer0_v[rel], atol=1e-4
        )


def test_dspark_markov_greedy_sampling(tmp_path: Path) -> None:
    draft = _tiny_draft_with_shared(tmp_path / "dspark")
    g = torch.Generator().manual_seed(11)
    base_logits = torch.randn(1, 3, 32, generator=g, dtype=torch.float32)
    anchor = torch.tensor([5], dtype=torch.long)

    actual = draft.sample_markov_greedy(anchor, base_logits)

    prev = anchor
    steps = []
    for step in range(3):
        w1 = draft.markov_head.markov_w1.weight[prev]
        bias = F.linear(w1, draft.markov_head.markov_w2.weight)
        token = (base_logits[:, step] + bias).argmax(dim=-1)
        steps.append(token)
        prev = token
    expected = torch.stack(steps, dim=1)
    assert actual.shape == (1, 3)
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not Path(_DSPARK_4B).is_dir(), reason="Qwen3-4B DSpark checkpoint missing")
def test_dspark_real_config() -> None:
    cfg = DSparkConfig.from_json(Path(_DSPARK_4B) / "config.json")
    assert cfg.gamma == 7
    assert cfg.verify_width == 8
    assert cfg.target_layer_ids == (1, 9, 17, 25, 33)
    assert cfg.markov_rank == 256
    assert cfg.mask_token_id == 151669
