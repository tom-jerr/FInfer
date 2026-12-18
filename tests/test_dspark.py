from __future__ import annotations

from pathlib import Path
import inspect
import json
import sys
from types import SimpleNamespace

_PYTHON_ROOT = str(Path(__file__).resolve().parents[1] / "python")
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

import pytest
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from finfer import (
    DSparkConfig,
    DSparkDraftModel,
    EngineBuilder,
    Executor,
    KVPool,
    NormAdapter,
    Qwen3,
    TensorParallel,
    TorchLinearAdapter,
    TorchRefAttention,
)
from finfer.speculative import (
    DSparkBudgetPlanner,
    DSparkRunner,
    DeviceStepHandle,
    SpsCostTable,
    TokenBlock,
    allocate_verify_lens,
    finalize_emitted_tokens,
    finalize_tokens,
    greedy_accept,
    greedy_accept_tokens_capped_gpu,
    greedy_accept_tokens_gpu,
    greedy_accept_tokens_packed_gpu,
    logits_to_probs,
    stochastic_accept_tokens_gpu,
    stochastic_accept_tokens_packed_gpu,
    verify_logit_margins,
)

_QWEN3_06B = "/home/lzy/models/Qwen3-0.6B"
_DSPARK_4B = "/home/lzy/models/Qwen3-4B-DSpark-block7"
_TARGET_DIR = "/home/lzy/models/Qwen3-4B-NVFP4"
_DRAFT_DIR = "/home/lzy/models/Qwen3-4B-DSpark-block7"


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


@pytest.mark.skipif(
    not torch.cuda.is_available() or not Path(_QWEN3_06B).is_dir(),
    reason="CUDA and Qwen3-0.6B required",
)
def test_qwen3_forward_accepts_shorter_input_ids_override() -> None:
    model = Qwen3(_QWEN3_06B, device="cuda")
    model.load_weights()
    model.allocate_scratch(16)

    seen_rows: list[int] = []

    class _NoopKVStore:
        def append_kv(self, q, k, v, plan_view, kv_pool, layer_idx, *, apply_rope=True):
            seen_rows.append(int(q.shape[0]))

    class _ZeroAttention:
        supported_page_sizes = (16,)

        def prepare(self, plan_view, kv_pool):
            pass

        def forward(self, q, k, v, kv_pool, layer_idx, out):
            out.zero_()
            return out

    def _plan(num_tokens: int) -> SimpleNamespace:
        return SimpleNamespace(
            num_requests=1,
            num_tokens=num_tokens,
            q_lens=torch.tensor([num_tokens], dtype=torch.int32),
            seq_lens=torch.tensor([num_tokens], dtype=torch.int32),
            token_ids=torch.arange(num_tokens, dtype=torch.int32),
            req_slots=torch.tensor([0], dtype=torch.int32),
        )

    ids = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long, device="cuda")
    logits, aux = model.forward_step_with_hidden(
        _plan(8),
        None,
        _ZeroAttention(),
        _NoopKVStore(),
        (0,),
        input_ids=ids,
        return_all_logits=True,
    )
    assert logits.shape == (5, model.config.vocab_size)
    assert aux.shape == (5, model.config.hidden_size)
    assert seen_rows == [5] * len(model.layers)

    logits_ref, aux_ref = model.forward_step_with_hidden(
        _plan(5),
        None,
        _ZeroAttention(),
        _NoopKVStore(),
        (0,),
        input_ids=ids,
        return_all_logits=True,
    )
    assert torch.equal(logits, logits_ref)
    assert torch.equal(aux, aux_ref)

    logits_last, _ = model.forward_step_with_hidden(
        _plan(8),
        None,
        _ZeroAttention(),
        _NoopKVStore(),
        (0,),
        input_ids=ids,
        return_all_logits=False,
    )
    assert logits_last.shape == (1, model.config.vocab_size)
    assert torch.equal(logits_last, logits[-1:])


def write_tiny_dspark_checkpoint(
    root: Path,
    *,
    head_dim: int = 8,
    block_size: int = 3,
    enable_confidence_head: bool = True,
    confidence_head_with_markov: bool = True,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    config = {
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": head_dim,
        "vocab_size": 32,
        "block_size": block_size,
        "mask_token_id": 31,
        "target_layer_ids": [0, 1],
        "num_target_layers": 2,
        "markov_rank": 4,
        "markov_head_type": "vanilla",
        "enable_confidence_head": enable_confidence_head,
        "confidence_head_with_markov": confidence_head_with_markov,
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
    }
    if enable_confidence_head:
        conf_in = 20 if confidence_head_with_markov else 16
        shapes["confidence_head.proj.weight"] = (1, conf_in)
        shapes["confidence_head.proj.bias"] = (1,)
    q_out = 2 * head_dim
    kv_out = head_dim
    for i in range(2):
        p = f"layers.{i}"
        shapes |= {
            f"{p}.input_layernorm.weight": (16,),
            f"{p}.post_attention_layernorm.weight": (16,),
            f"{p}.self_attn.q_norm.weight": (head_dim,),
            f"{p}.self_attn.k_norm.weight": (head_dim,),
            f"{p}.self_attn.q_proj.weight": (q_out, 16),
            f"{p}.self_attn.k_proj.weight": (kv_out, 16),
            f"{p}.self_attn.v_proj.weight": (kv_out, 16),
            f"{p}.self_attn.o_proj.weight": (16, q_out),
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


def test_dspark_modules_reuse_framework_adapters(tmp_path: Path) -> None:
    draft = _tiny_draft_with_shared(tmp_path / "dspark")
    assert isinstance(draft.norm_adapter, NormAdapter)
    assert isinstance(draft.fc, TorchLinearAdapter)
    assert isinstance(draft.hidden_norm, torch.nn.Module)
    layer = draft.layers[0]
    for module in (
        layer.self_attn.q_proj,
        layer.self_attn.k_proj,
        layer.self_attn.v_proj,
        layer.self_attn.o_proj,
        layer.mlp.gate_proj,
        layer.mlp.up_proj,
        layer.mlp.down_proj,
        draft.markov_head.markov_w1,
        draft.markov_head.markov_w2,
        draft.confidence_head.proj,
    ):
        assert isinstance(module, TorchLinearAdapter)
        assert hasattr(module, "weight")
    x = torch.randn(2, 20, dtype=torch.float32)
    expected = F.linear(
        x, draft.confidence_head.proj.weight, draft.confidence_head.proj.bias
    )
    assert torch.allclose(draft.confidence_head.proj(x), expected)
    head_w1 = draft.markov_head.markov_w1.weight
    head_w2 = draft.markov_head.markov_w2
    assert torch.allclose(head_w2(head_w1[:2]), F.linear(head_w1[:2], head_w2.weight))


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

    tensors["unexpected.extra.weight"] = torch.zeros(1, 16)
    save_file(tensors, str(path / "model.safetensors"))
    with pytest.raises(
        ValueError, match="unexpected extra DSpark weights.*unexpected.extra.weight"
    ):
        draft.load_weights()


def test_dspark_config_requires_checkpoint_keys(tmp_path: Path) -> None:
    path = write_tiny_dspark_checkpoint(tmp_path)
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    cfg.pop("block_size")
    (path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="block_size"):
        DSparkConfig.from_json(path / "config.json")


def _tiny_draft_with_shared(
    root: Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    head_dim: int = 8,
    block_size: int = 3,
    enable_confidence_head: bool = True,
    confidence_head_with_markov: bool = True,
) -> DSparkDraftModel:
    path = write_tiny_dspark_checkpoint(
        root,
        head_dim=head_dim,
        block_size=block_size,
        enable_confidence_head=enable_confidence_head,
        confidence_head_with_markov=confidence_head_with_markov,
    )
    draft = DSparkDraftModel(path, device=device, dtype=dtype)
    draft.load_weights()
    with safe_open(str(path / "model.safetensors"), framework="pt") as handle:
        embed = (
            handle.get_tensor("embed_tokens.weight")
            .clone()
            .to(device=device, dtype=dtype)
        )
        lm_weight = (
            handle.get_tensor("lm_head.weight").clone().to(device=device, dtype=dtype)
        )
    lm_head = torch.nn.Linear(16, 32, bias=False, dtype=dtype, device=device)
    with torch.no_grad():
        lm_head.weight.copy_(lm_weight)
    draft.attach_shared_modules(embed, lm_head)
    return draft


def _tiny_kv_pool(
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    head_dim: int = 8,
) -> KVPool:
    pool = KVPool(
        num_layers=2,
        num_kv_heads=1,
        head_dim=head_dim,
        num_pages=8,
        page_size=4,
        max_batch=2,
        max_pages_per_req=8,
        dtype=dtype,
        device=device,
    )
    pool.page_table_gpu[0, :4] = torch.tensor(
        [0, 1, 2, 3], dtype=torch.int32, device=device
    )
    pool.page_table_gpu[1, :4] = torch.tensor(
        [4, 5, 6, 7], dtype=torch.int32, device=device
    )
    return pool


def _ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x32 = x.float()
    return (
        x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
    ).to(x.dtype)


def _ref_rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    head_dim = x.shape[-1]
    inv_freq = 1.0 / (
        theta
        ** (
            torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32)
            / head_dim
        )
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
    input_ids = torch.full(
        (cfg.gamma,), draft.mask_token_id, dtype=torch.long, device=embed.device
    )
    input_ids[0] = anchor_token
    x = F.embedding(input_ids, embed)
    positions = context_len + torch.arange(cfg.gamma, device=embed.device)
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

    draft.write_context_kv(packed_aux, positions, req_slots, pool.page_table_gpu, pool)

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
        assert torch.allclose(pool.kv_cache[0, page, 0, off], layer0_k[rel], atol=1e-4)
        assert torch.allclose(pool.kv_cache[0, page, 1, off], layer0_v[rel], atol=1e-4)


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
        assert torch.allclose(pool.kv_cache[0, page, 0, off], layer0_k[rel], atol=1e-4)
        assert torch.allclose(pool.kv_cache[0, page, 1, off], layer0_v[rel], atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dspark_block_forward_device_matches_cpu(tmp_path: Path) -> None:
    device = torch.device("cuda")
    draft = _tiny_draft_with_shared(
        tmp_path / "dspark", device=device, dtype=torch.bfloat16, head_dim=64
    )
    pool = _tiny_kv_pool(device=device, dtype=torch.bfloat16, head_dim=64)
    g = torch.Generator().manual_seed(13)
    packed_a = torch.randn(6, 32, generator=g, dtype=torch.float32).to(
        device=device, dtype=torch.bfloat16
    )
    packed_b = torch.randn(2, 32, generator=g, dtype=torch.float32).to(
        device=device, dtype=torch.bfloat16
    )
    draft.write_context_kv(
        packed_a,
        torch.arange(6, dtype=torch.long, device=device),
        torch.zeros(6, dtype=torch.long, device=device),
        pool.page_table_gpu,
        pool,
    )
    draft.write_context_kv(
        packed_b,
        torch.arange(2, dtype=torch.long, device=device),
        torch.ones(2, dtype=torch.long, device=device),
        pool.page_table_gpu,
        pool,
    )
    scratch_before = pool.kv_cache[:, pool.scratch_page_id].clone()

    anchors = torch.tensor([5, 7], dtype=torch.long, device=device)
    context_lens = torch.tensor([6, 2], dtype=torch.long, device=device)
    req_slots = torch.tensor([0, 1], dtype=torch.long, device=device)

    device_out = draft.forward_block_hidden_device(
        anchors, context_lens, req_slots, pool.page_table_gpu, pool
    )
    device_kv = pool.kv_cache.clone()
    cpu_out = draft.forward_block_hidden(
        anchors, context_lens, req_slots, pool.page_table_gpu, pool
    )
    assert device_out.shape == (2, 3, 16)
    assert torch.allclose(device_out, cpu_out, atol=1e-2)
    assert torch.allclose(pool.kv_cache, device_kv, atol=1e-2)
    # Block KV writes land on mapped physical pages, never on the scratch page.
    assert torch.equal(pool.kv_cache[:, pool.scratch_page_id], scratch_before)
    # Static capacity check only: page table capacity must hold the whole block.
    small_pool = KVPool(
        num_layers=2,
        num_kv_heads=1,
        head_dim=8,
        num_pages=1,
        page_size=2,
        max_batch=1,
        max_pages_per_req=1,
        dtype=torch.float32,
        device=device,
    )
    small_pool.page_table_gpu[0, :] = 0
    with pytest.raises(ValueError, match="capacity"):
        draft.forward_block_hidden_device(
            torch.tensor([5], dtype=torch.long, device=device),
            torch.tensor([0], dtype=torch.long, device=device),
            torch.tensor([0], dtype=torch.long, device=device),
            small_pool.page_table_gpu,
            small_pool,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dspark_write_context_kv_device_matches_cpu(tmp_path: Path) -> None:
    device = torch.device("cuda")
    draft = _tiny_draft_with_shared(
        tmp_path / "dspark", device=device, dtype=torch.bfloat16, head_dim=64
    )
    pool_dev = _tiny_kv_pool(device=device, dtype=torch.bfloat16, head_dim=64)
    pool_ref = _tiny_kv_pool(device=device, dtype=torch.bfloat16, head_dim=64)
    g = torch.Generator().manual_seed(29)
    sentinel = torch.randn(
        pool_dev.kv_cache.shape, generator=g, dtype=torch.float32
    ).to(device=device, dtype=torch.bfloat16)
    pool_dev.kv_cache.copy_(sentinel)
    pool_ref.kv_cache.copy_(sentinel)

    packed = torch.randn(2 * 4, 32, generator=g, dtype=torch.float32).to(
        device=device, dtype=torch.bfloat16
    )
    context_lens = torch.tensor([5, 7], dtype=torch.long, device=device)
    counts = torch.tensor([3, 1], dtype=torch.int32, device=device)
    req_slots = torch.tensor([1, 0], dtype=torch.long, device=device)

    valid_rows = torch.tensor([0, 1, 2, 4], dtype=torch.long, device=device)
    valid_positions = torch.tensor([5, 6, 7, 7], dtype=torch.long, device=device)
    valid_slots = torch.tensor([1, 1, 1, 0], dtype=torch.long, device=device)
    draft.write_context_kv(
        packed.index_select(0, valid_rows),
        valid_positions,
        valid_slots,
        pool_ref.page_table_gpu,
        pool_ref,
    )
    draft.write_context_kv_device(
        packed, context_lens, counts, req_slots, pool_dev.page_table_gpu, pool_dev
    )

    live = slice(0, pool_dev.num_pages)
    assert torch.allclose(
        pool_dev.kv_cache[:, live], pool_ref.kv_cache[:, live], atol=1e-2
    )
    # Scratch page is the only place invalid grid columns may write.
    expected_scratch = sentinel[:, pool_dev.scratch_page_id].clone()
    assert not torch.equal(
        pool_dev.kv_cache[:, pool_dev.scratch_page_id], expected_scratch
    )


@pytest.mark.parametrize(
    "device_name", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
@pytest.mark.parametrize(
    "verify_lens,context_lens,counts",
    [
        ([4, 2], [3, 5], [3, 1]),
        ([1, 4], [2, 7], [1, 4]),
    ],
)
def test_dspark_write_context_kv_device_packed_matches_full_writer(
    tmp_path: Path,
    device_name: str,
    verify_lens: list[int],
    context_lens: list[int],
    counts: list[int],
) -> None:
    device = torch.device(device_name)
    if device_name == "cuda":
        draft = _tiny_draft_with_shared(
            tmp_path / "dspark", device=device, dtype=torch.bfloat16, head_dim=64
        )
        pool_dtype = torch.bfloat16
        head_dim = 64
        atol, rtol = 5e-2, 2e-2
    else:
        draft = _tiny_draft_with_shared(tmp_path / "dspark", device=device)
        pool_dtype = torch.float32
        head_dim = 8
        atol, rtol = 1e-3, 1e-3
    pool_packed = _tiny_kv_pool(device=device, dtype=pool_dtype, head_dim=head_dim)
    pool_full = _tiny_kv_pool(device=device, dtype=pool_dtype, head_dim=head_dim)
    g = torch.Generator().manual_seed(37)
    sentinel = torch.randn(
        pool_packed.kv_cache.shape, generator=g, dtype=torch.float32
    ).to(device=device, dtype=pool_dtype)
    pool_packed.kv_cache.copy_(sentinel)
    pool_full.kv_cache.copy_(sentinel)

    width = 4
    batch = len(verify_lens)
    total_rows = sum(verify_lens)
    qo = [0]
    for verify_len in verify_lens:
        qo.append(qo[-1] + verify_len)
    packed_aux = torch.randn(total_rows, 32, generator=g, dtype=torch.float32).to(
        device=device, dtype=draft.dtype
    )
    full_aux = torch.randn(batch * width, 32, generator=g, dtype=torch.float32).to(
        device=device, dtype=draft.dtype
    )
    for i, verify_len in enumerate(verify_lens):
        for col in range(verify_len):
            full_aux[i * width + col].copy_(packed_aux[qo[i] + col])
    ctx = torch.tensor(context_lens, dtype=torch.long, device=device)
    cnt = torch.tensor(counts, dtype=torch.int32, device=device)
    slots = torch.tensor([1, 0], dtype=torch.long, device=device)
    qo_indptr = torch.tensor(qo, dtype=torch.int32, device=device)

    draft.write_context_kv_device(
        full_aux, ctx, cnt, slots, pool_full.page_table_gpu, pool_full
    )
    draft.write_context_kv_device_packed(
        packed_aux,
        qo_indptr,
        ctx,
        cnt,
        slots,
        pool_packed.page_table_gpu,
        pool_packed,
        width=width,
    )

    live = slice(0, pool_packed.num_pages)
    assert torch.allclose(
        pool_packed.kv_cache[:, live].float(),
        pool_full.kv_cache[:, live].float(),
        atol=atol,
        rtol=rtol,
    )
    expected_scratch = sentinel[:, pool_packed.scratch_page_id].clone()
    assert not torch.equal(
        pool_packed.kv_cache[:, pool_packed.scratch_page_id], expected_scratch
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dspark_flashinfer_context_kv_matches_torch_reference(tmp_path: Path) -> None:
    device = torch.device("cuda")
    draft = _tiny_draft_with_shared(
        tmp_path / "dspark", device=device, dtype=torch.bfloat16, head_dim=64
    )
    pool = _tiny_kv_pool(device=device, dtype=torch.bfloat16, head_dim=64)
    g = torch.Generator().manual_seed(7)
    packed = torch.randn(6, 32, generator=g, dtype=torch.float32).to(
        device=device, dtype=torch.bfloat16
    )
    positions = torch.arange(6, device=device, dtype=torch.long)
    req_slots = torch.zeros(6, device=device, dtype=torch.long)

    draft.write_context_kv(packed, positions, req_slots, pool.page_table_gpu, pool)

    expected_ctx, expected_kv = _ref_context_kv(draft, packed, positions)
    assert torch.allclose(
        draft.project_target_hidden(packed), expected_ctx, atol=5e-2, rtol=2e-2
    )
    for layer_idx, (exp_k, exp_v) in enumerate(expected_kv):
        for i in range(6):
            pos = int(positions[i].item())
            page = int(
                pool.page_table_gpu[int(req_slots[i]), pos // pool.page_size].item()
            )
            off = pos % pool.page_size
            assert torch.allclose(
                pool.kv_cache[layer_idx, page, 0, off], exp_k[i], atol=5e-2, rtol=2e-2
            )
            assert torch.allclose(
                pool.kv_cache[layer_idx, page, 1, off], exp_v[i], atol=5e-2, rtol=2e-2
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dspark_flashinfer_block_forward_matches_torch_reference(
    tmp_path: Path,
) -> None:
    device = torch.device("cuda")
    draft = _tiny_draft_with_shared(
        tmp_path / "dspark", device=device, dtype=torch.bfloat16, head_dim=64
    )
    pool = _tiny_kv_pool(device=device, dtype=torch.bfloat16, head_dim=64)
    g = torch.Generator().manual_seed(13)
    packed_a = torch.randn(6, 32, generator=g, dtype=torch.float32).to(
        device=device, dtype=torch.bfloat16
    )
    packed_b = torch.randn(2, 32, generator=g, dtype=torch.float32).to(
        device=device, dtype=torch.bfloat16
    )
    draft.write_context_kv(
        packed_a,
        torch.arange(6, device=device),
        torch.zeros(6, device=device, dtype=torch.long),
        pool.page_table_gpu,
        pool,
    )
    draft.write_context_kv(
        packed_b,
        torch.arange(2, device=device),
        torch.ones(2, device=device, dtype=torch.long),
        pool.page_table_gpu,
        pool,
    )

    actual = draft.forward_block_hidden_device(
        torch.tensor([5, 7], device=device),
        torch.tensor([6, 2], device=device),
        torch.tensor([0, 1], device=device),
        pool.page_table_gpu,
        pool,
    )
    ref_a, _ = _ref_block_hidden(
        draft, packed_a, torch.arange(6, device=device), 5, context_len=6, causal=False
    )
    ref_b, block_kv_b = _ref_block_hidden(
        draft, packed_b, torch.arange(2, device=device), 7, context_len=2, causal=False
    )
    assert torch.allclose(actual[0], ref_a.to(actual.dtype), atol=1e-1, rtol=2e-2)
    assert torch.allclose(actual[1], ref_b.to(actual.dtype), atol=1e-1, rtol=2e-2)
    layer0_k, layer0_v = block_kv_b[0]
    for rel, pos in enumerate(range(2, 5)):
        page = int(pool.page_table_gpu[1, pos // pool.page_size].item())
        off = pos % pool.page_size
        assert torch.allclose(
            pool.kv_cache[0, page, 0, off].float(),
            layer0_k[rel].float(),
            atol=5e-2,
            rtol=2e-2,
        )
        assert torch.allclose(
            pool.kv_cache[0, page, 1, off].float(),
            layer0_v[rel].float(),
            atol=5e-2,
            rtol=2e-2,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dspark_cuda_path_uses_flashinfer_ops(tmp_path: Path, monkeypatch) -> None:
    import flashinfer

    calls = {"norm": 0, "rope": 0, "silu": 0, "attention": 0}
    orig_norm = flashinfer.norm.rmsnorm
    orig_rope = flashinfer.rope.apply_rope_pos_ids_inplace
    orig_silu = flashinfer.activation.silu_and_mul
    orig_attn = flashinfer.single_prefill_with_kv_cache

    def spy_norm(*args, **kwargs):
        calls["norm"] += 1
        return orig_norm(*args, **kwargs)

    def spy_rope(*args, **kwargs):
        calls["rope"] += 1
        return orig_rope(*args, **kwargs)

    def spy_silu(*args, **kwargs):
        calls["silu"] += 1
        return orig_silu(*args, **kwargs)

    def spy_attn(*args, **kwargs):
        calls["attention"] += 1
        return orig_attn(*args, **kwargs)

    monkeypatch.setattr(flashinfer.norm, "rmsnorm", spy_norm)
    monkeypatch.setattr(flashinfer.rope, "apply_rope_pos_ids_inplace", spy_rope)
    monkeypatch.setattr(flashinfer.activation, "silu_and_mul", spy_silu)
    monkeypatch.setattr(flashinfer, "single_prefill_with_kv_cache", spy_attn)

    device = torch.device("cuda")
    draft = _tiny_draft_with_shared(
        tmp_path / "dspark", device=device, dtype=torch.bfloat16, head_dim=64
    )
    pool = _tiny_kv_pool(device=device, dtype=torch.bfloat16, head_dim=64)
    g = torch.Generator().manual_seed(7)
    packed = torch.randn(4, 32, generator=g, dtype=torch.float32).to(
        device=device, dtype=torch.bfloat16
    )
    draft.write_context_kv(
        packed,
        torch.arange(4, device=device),
        torch.zeros(4, device=device, dtype=torch.long),
        pool.page_table_gpu,
        pool,
    )
    draft.forward_block_hidden_device(
        torch.tensor([5], device=device),
        torch.tensor([4], device=device),
        torch.tensor([0], device=device),
        pool.page_table_gpu,
        pool,
    )
    assert calls["norm"] > 0
    assert calls["rope"] > 0
    assert calls["silu"] > 0
    assert calls["attention"] > 0


def test_verify_logit_margins_top1_top2() -> None:
    logits = torch.tensor(
        [[10.0, 8.0, 1.0], [2.0, 2.0, -3.0], [-1.0, -2.0, -3.0]],
        dtype=torch.float32,
    )
    margins = verify_logit_margins(logits)
    assert margins.dtype == torch.float32
    assert torch.allclose(margins, torch.tensor([2.0, 0.0, 1.0], dtype=torch.float32))
    assert verify_logit_margins(torch.zeros(0, 4)).shape == (0,)
    assert torch.equal(verify_logit_margins(torch.zeros(2, 1)), torch.zeros(2))
    with pytest.raises(ValueError):
        verify_logit_margins(torch.zeros(4))


def test_greedy_accept_tokens_gpu_matches_reference() -> None:
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    draft = torch.tensor([[3, 4, 5], [7, 8, 9], [3, 4, 5], [1, 2, 3]], dtype=torch.long)
    target_argmax = torch.tensor(
        [[3, 4, 5, 9], [6, 8, 9, 6], [3, 9, 7, 2], [1, 2, 3, 4]],
        dtype=torch.long,
    )
    vocab = 10
    logits = torch.full((4, 4, vocab), -10.0)
    logits.scatter_(2, target_argmax.unsqueeze(-1), 10.0)
    accepted, bonus = greedy_accept(draft, logits)
    expected_counts = (accepted + 1).to(torch.int32)
    expected_tokens = torch.zeros((4, 4), dtype=torch.long)
    for row in range(4):
        a = int(accepted[row].item())
        expected_tokens[row, :a] = draft[row, :a]
        expected_tokens[row, a] = bonus[row]

    for dev in devices:
        tokens, counts = greedy_accept_tokens_gpu(draft.to(dev), logits.to(dev))
        assert tokens.dtype == torch.int64
        assert counts.dtype == torch.int32
        assert tokens.shape == (4, 4)
        assert counts.shape == (4,)
        assert tokens.tolist() == expected_tokens.tolist()
        assert counts.tolist() == expected_counts.tolist()
        assert tokens.tolist() == [
            [3, 4, 5, 9],
            [6, 0, 0, 0],
            [3, 9, 0, 0],
            [1, 2, 3, 4],
        ]
        assert counts.tolist() == [4, 1, 2, 4]


def _argmax_to_logits(argmax: torch.Tensor, vocab: int = 16) -> torch.Tensor:
    logits = torch.full((*argmax.shape, vocab), -10.0)
    logits.scatter_(-1, argmax.unsqueeze(-1), 10.0)
    return logits


def _expected_capped_accept(
    draft: torch.Tensor, full_argmax: torch.Tensor, verify_lens: list[int]
) -> tuple[list[list[int]], list[int]]:
    bs, gamma = draft.shape
    width = gamma + 1
    tokens: list[list[int]] = []
    counts: list[int] = []
    for i in range(bs):
        accepted = 0
        while (
            accepted < verify_lens[i] - 1
            and accepted < gamma
            and int(draft[i, accepted]) == int(full_argmax[i, accepted])
        ):
            accepted += 1
        row = [0] * width
        for col in range(accepted):
            row[col] = int(draft[i, col])
        row[accepted] = int(full_argmax[i, accepted])
        tokens.append(row)
        counts.append(accepted + 1)
    return tokens, counts


@pytest.mark.parametrize(
    "draft_rows,argmax_rows,verify_lens",
    [
        ([[3, 4, 5], [7, 8, 9]], [[3, 4, 5, 9], [7, 8, 9, 6]], [1, 1]),
        ([[3, 4, 5], [7, 8, 9]], [[3, 4, 5, 9], [7, 8, 9, 6]], [4, 4]),
        ([[3, 4, 5], [7, 8, 9]], [[3, 4, 5, 9], [7, 8, 9, 6]], [3, 2]),
        ([[3, 9, 5], [7, 4, 9]], [[3, 4, 5, 9], [7, 8, 9, 6]], [4, 4]),
        ([[1, 4, 5], [0, 8, 9]], [[3, 4, 5, 9], [7, 8, 9, 6]], [4, 4]),
    ],
)
def test_greedy_accept_tokens_capped_and_packed_match_reference(
    draft_rows: list[list[int]],
    argmax_rows: list[list[int]],
    verify_lens: list[int],
) -> None:
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    draft = torch.tensor(draft_rows, dtype=torch.long)
    full_argmax = torch.tensor(argmax_rows, dtype=torch.long)
    expected_tokens, expected_counts = _expected_capped_accept(
        draft, full_argmax, verify_lens
    )
    packed_argmax = torch.cat(
        [full_argmax[i, : verify_lens[i]] for i in range(len(verify_lens))], dim=0
    )
    qo = [0]
    for verify_len in verify_lens:
        qo.append(qo[-1] + verify_len)

    for dev in devices:
        full_logits = _argmax_to_logits(full_argmax).to(dev)
        capped_tokens, capped_counts = greedy_accept_tokens_capped_gpu(
            draft.to(dev),
            full_logits,
            torch.tensor(verify_lens, dtype=torch.int32, device=dev),
        )
        assert capped_tokens.dtype == torch.int64
        assert capped_counts.dtype == torch.int32
        assert capped_tokens.shape == (2, 4)
        assert capped_counts.shape == (2,)
        assert capped_tokens.tolist() == expected_tokens
        assert capped_counts.tolist() == expected_counts

        packed_logits = _argmax_to_logits(packed_argmax).to(dev)
        packed_tokens, packed_counts = greedy_accept_tokens_packed_gpu(
            draft.to(dev),
            packed_logits,
            torch.tensor(qo, dtype=torch.int32, device=dev),
            torch.tensor(verify_lens, dtype=torch.int32, device=dev),
        )
        assert packed_tokens.dtype == torch.int64
        assert packed_counts.dtype == torch.int32
        assert packed_tokens.shape == (2, 4)
        assert packed_counts.shape == (2,)
        assert packed_tokens.tolist() == expected_tokens
        assert packed_counts.tolist() == expected_counts
        assert torch.equal(packed_tokens, capped_tokens)
        assert torch.equal(packed_counts, capped_counts)


def test_greedy_accept_tokens_capped_and_packed_validate_shapes() -> None:
    draft = torch.zeros((2, 3), dtype=torch.long)
    logits = torch.zeros((2, 4, 5))
    verify_lens = torch.ones(2, dtype=torch.int32)
    with pytest.raises(ValueError):
        greedy_accept_tokens_capped_gpu(draft, logits, verify_lens[:1])
    with pytest.raises(ValueError):
        greedy_accept_tokens_capped_gpu(draft[:, :2], logits, verify_lens)
    packed = torch.zeros((4, 5))
    with pytest.raises(ValueError):
        greedy_accept_tokens_packed_gpu(
            draft, packed, torch.tensor([0, 2], dtype=torch.int32), verify_lens
        )
    with pytest.raises(ValueError):
        greedy_accept_tokens_packed_gpu(
            draft,
            packed[0],
            torch.tensor([0, 2, 4], dtype=torch.int32),
            verify_lens,
        )
    with pytest.raises(ValueError):
        greedy_accept_tokens_packed_gpu(
            draft,
            packed,
            torch.tensor([0, 2, 4], dtype=torch.int32),
            verify_lens[:1],
        )


def test_finalize_emitted_tokens_eos_remaining_ignore_eos() -> None:
    blocks = finalize_emitted_tokens(
        tokens_rows=[[3, 4, 5, 0], [7, 8, 0, 0]],
        counts=[3, 1],
        remaining=[10, 10],
        eos_token_ids=frozenset({4}),
    )
    assert blocks[0].tokens == [3, 4]
    assert blocks[0].stop is True
    assert blocks[1].tokens == [7]
    assert blocks[1].stop is False

    blocks = finalize_emitted_tokens(
        tokens_rows=[[3, 4, 5, 0], [7, 8, 0, 0]],
        counts=[3, 2],
        remaining=[10, 1],
        eos_token_ids=frozenset(),
    )
    assert blocks[0].tokens == [3, 4, 5]
    assert blocks[0].stop is False
    assert blocks[1].tokens == [7]
    assert blocks[1].stop is True

    blocks = finalize_emitted_tokens(
        tokens_rows=[[3, 4, 5, 9]],
        counts=[4],
        remaining=[10],
        eos_token_ids=frozenset({4}),
        ignore_eos=[True],
    )
    assert blocks[0].tokens == [3, 4, 5, 9]
    assert blocks[0].stop is False

    blocks = finalize_emitted_tokens(
        tokens_rows=[[3, 4, 5, 9]],
        counts=[4],
        remaining=[10],
        eos_token_ids=frozenset({9}),
    )
    assert blocks[0].tokens == [3, 4, 5, 9]
    assert blocks[0].stop is True

    with pytest.raises(ValueError):
        finalize_emitted_tokens([[]], [0], [5], frozenset())
    with pytest.raises(ValueError):
        finalize_emitted_tokens([[1, 2]], [3], [5], frozenset())
    with pytest.raises(ValueError):
        finalize_emitted_tokens([[1, 2]], [1], [0], frozenset())
    with pytest.raises(ValueError):
        finalize_emitted_tokens(
            [[1, 2]], [1], [5], frozenset(), ignore_eos=[False, True]
        )


def test_dspark_device_paths_have_no_host_sync_or_dynamic_shape_ops() -> None:
    from finfer.adapters.attention_adallm import AdaLLMFP8AttentionAdapter
    from finfer.adapters.kv_store import KVStoreAdapter
    from finfer.models.dspark import DSparkDraftModel
    from finfer.speculative.dspark import (
        greedy_accept_tokens_capped_gpu as accept_capped_fn,
    )
    from finfer.speculative.dspark import (
        greedy_accept_tokens_gpu as accept_fn,
    )
    from finfer.speculative.dspark import (
        greedy_accept_tokens_packed_gpu as accept_packed_fn,
    )
    from finfer.speculative.dspark import (
        verify_logit_margins as margins_fn,
    )

    functions = [
        DSparkDraftModel.forward_block_hidden_device,
        DSparkDraftModel.write_context_kv_device,
        DSparkDraftModel.write_context_kv_device_packed,
        DSparkDraftModel._forward_block_layers,
        DSparkDraftModel._block_attention,
        DSparkDraftModel._rmsnorm,
        DSparkDraftModel._rope_qk,
        DSparkDraftModel._rope_k,
        DSparkDraftModel._mlp_activation,
        DSparkDraftModel.compute_confidence,
        accept_fn,
        accept_capped_fn,
        accept_packed_fn,
        margins_fn,
        DSparkRunner.launch_decode_device,
        DSparkRunner.decode_step_device_sync,
        KVStoreAdapter.prepare_verify_device,
        KVStoreAdapter.prepare_verify_device_packed,
        AdaLLMFP8AttentionAdapter.prepare_verify_device,
    ]
    forbidden = (
        ".item(",
        ".tolist(",
        ".cpu(",
        ".numpy(",
        "masked_select",
        "nonzero(",
    )
    for fn in functions:
        src = inspect.getsource(fn)
        for token in forbidden:
            assert token not in src, f"{fn.__qualname__} contains {token!r}"


def test_dspark_context_writes_reject_out_of_capacity_positions(tmp_path: Path) -> None:
    draft = _tiny_draft_with_shared(tmp_path / "dspark")
    pool = _tiny_kv_pool()  # 8 pages * page_size 4 = 32 token capacity
    packed = torch.randn(1, 32, dtype=torch.float32)

    with pytest.raises(ValueError, match="capacity"):
        draft.write_context_kv(
            packed,
            torch.tensor([32], dtype=torch.long),
            torch.tensor([0], dtype=torch.long),
            pool.page_table_gpu,
            pool,
        )
    with pytest.raises(ValueError, match="capacity"):
        draft.forward_block_hidden(
            anchor_tokens=torch.tensor([5]),
            context_lens=torch.tensor([30]),  # 30 + gamma(3) = 33 > 32
            req_slots=torch.tensor([0]),
            page_table_gpu=pool.page_table_gpu,
            draft_kv_pool=pool,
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


def _ref_confidence(
    draft: DSparkDraftModel,
    hidden: torch.Tensor,
    anchor: torch.Tensor,
    draft_tokens: torch.Tensor,
) -> torch.Tensor:
    prev = torch.cat([anchor[:, None], draft_tokens[:, :-1]], dim=1)
    features = hidden
    if draft.config.confidence_head_with_markov:
        embedding = F.embedding(prev, draft.markov_head.markov_w1.weight).to(
            hidden.dtype
        )
        features = torch.cat([hidden, embedding], dim=-1)
    proj = draft.confidence_head.proj
    raw = F.linear(features.to(proj.weight.dtype), proj.weight, proj.bias)
    return torch.sigmoid(raw.float().squeeze(-1))


def test_dspark_confidence_head_with_markov_matches_reference(tmp_path: Path) -> None:
    draft = _tiny_draft_with_shared(tmp_path / "dspark")
    g = torch.Generator().manual_seed(21)
    hidden = torch.randn(2, 3, 16, generator=g, dtype=torch.float32)
    anchor = torch.tensor([5, 7], dtype=torch.long)
    drafts = torch.tensor([[1, 2, 3], [4, 6, 8]], dtype=torch.long)

    confidence = draft.compute_confidence(hidden, anchor, drafts)

    expected = _ref_confidence(draft, hidden, anchor, drafts)
    assert confidence.shape == (2, 3)
    assert confidence.dtype == torch.float32
    assert torch.allclose(confidence, expected, atol=1e-6)
    assert torch.all((confidence >= 0.0) & (confidence <= 1.0))


def test_dspark_confidence_head_hidden_only_matches_reference(tmp_path: Path) -> None:
    draft = _tiny_draft_with_shared(
        tmp_path / "dspark", confidence_head_with_markov=False
    )
    g = torch.Generator().manual_seed(23)
    hidden = torch.randn(2, 3, 16, generator=g, dtype=torch.float32)
    anchor = torch.tensor([5, 7], dtype=torch.long)
    drafts = torch.tensor([[1, 2, 3], [4, 6, 8]], dtype=torch.long)

    confidence = draft.compute_confidence(hidden, anchor, drafts)

    expected = _ref_confidence(draft, hidden, anchor, drafts)
    assert confidence.shape == (2, 3)
    assert confidence.dtype == torch.float32
    assert torch.allclose(confidence, expected, atol=1e-6)


def test_dspark_confidence_head_gamma_one_uses_anchor_only(tmp_path: Path) -> None:
    draft = _tiny_draft_with_shared(tmp_path / "dspark", block_size=1)
    g = torch.Generator().manual_seed(27)
    hidden = torch.randn(2, 1, 16, generator=g, dtype=torch.float32)
    anchor = torch.tensor([5, 7], dtype=torch.long)
    drafts = torch.tensor([[9], [11]], dtype=torch.long)

    confidence = draft.compute_confidence(hidden, anchor, drafts)

    expected = _ref_confidence(draft, hidden, anchor, drafts)
    assert confidence.shape == (2, 1)
    assert torch.allclose(confidence, expected, atol=1e-6)


def test_dspark_confidence_head_disabled_returns_ones(tmp_path: Path) -> None:
    draft = _tiny_draft_with_shared(tmp_path / "dspark", enable_confidence_head=False)
    assert draft.confidence_head is None
    hidden = torch.zeros(2, 3, 16, dtype=torch.float32)
    anchor = torch.tensor([5, 7], dtype=torch.long)
    drafts = torch.tensor([[1, 2, 3], [4, 6, 8]], dtype=torch.long)

    confidence = draft.compute_confidence(hidden, anchor, drafts)

    assert confidence.shape == (2, 3)
    assert confidence.dtype == torch.float32
    assert confidence.device == hidden.device
    assert torch.equal(confidence, torch.ones(2, 3, dtype=torch.float32))


def test_dspark_confidence_head_validates_shapes(tmp_path: Path) -> None:
    draft = _tiny_draft_with_shared(tmp_path / "dspark")
    hidden = torch.zeros(2, 3, 16, dtype=torch.float32)
    anchor = torch.tensor([5, 7], dtype=torch.long)
    drafts = torch.tensor([[1, 2, 3], [4, 6, 8]], dtype=torch.long)

    with pytest.raises(ValueError):
        draft.compute_confidence(hidden[:, :, :8], anchor, drafts)
    with pytest.raises(ValueError):
        draft.compute_confidence(hidden, anchor[:1], drafts)
    with pytest.raises(ValueError):
        draft.compute_confidence(hidden, anchor, drafts[:, :2])
    with pytest.raises(ValueError):
        draft.compute_confidence(hidden[0], anchor, drafts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dspark_confidence_head_cuda_bf16_matches_reference(tmp_path: Path) -> None:
    device = torch.device("cuda")
    draft = _tiny_draft_with_shared(
        tmp_path / "dspark", device=device, dtype=torch.bfloat16, head_dim=64
    )
    g = torch.Generator().manual_seed(31)
    hidden = torch.randn(2, 3, 16, generator=g, dtype=torch.float32).to(
        device=device, dtype=torch.bfloat16
    )
    anchor = torch.tensor([5, 7], dtype=torch.long, device=device)
    drafts = torch.tensor([[1, 2, 3], [4, 6, 8]], dtype=torch.long, device=device)

    confidence = draft.compute_confidence(hidden, anchor, drafts)

    expected = _ref_confidence(draft, hidden, anchor, drafts)
    assert confidence.shape == (2, 3)
    assert confidence.dtype == torch.float32
    assert torch.allclose(confidence, expected, atol=1e-4)
    assert torch.all((confidence >= 0.0) & (confidence <= 1.0))


@pytest.mark.skipif(
    not Path(_DSPARK_4B).is_dir(), reason="Qwen3-4B DSpark checkpoint missing"
)
def test_dspark_real_config() -> None:
    cfg = DSparkConfig.from_json(Path(_DSPARK_4B) / "config.json")
    assert cfg.gamma == 7
    assert cfg.verify_width == 8
    assert cfg.target_layer_ids == (1, 9, 17, 25, 33)
    assert cfg.markov_rank == 256
    assert cfg.mask_token_id == 151669


def test_greedy_accept_counts_and_bonus() -> None:
    draft = torch.tensor([[3, 4, 5], [7, 8, 9]], dtype=torch.long)
    logits = torch.full((2, 4, 10), -10.0)
    for row, tok in enumerate([3, 4, 9, 2]):
        logits[0, row, tok] = 10.0
    for row, tok in enumerate([7, 8, 9, 6]):
        logits[1, row, tok] = 10.0
    counts, bonus = greedy_accept(draft, logits)
    assert counts.tolist() == [2, 3]
    assert bonus.tolist() == [9, 6]


def test_finalize_tokens_eos_length_and_zero_accept() -> None:
    blocks = finalize_tokens(
        draft_tokens=[[3, 4, 5], [7, 8, 9]],
        accepted_counts=[2, 3],
        bonus=[6, 6],
        remaining_new_tokens=[10, 2],
        eos_token_ids=frozenset({4}),
    )
    assert blocks[0].tokens == [3, 4]
    assert blocks[0].stop is True
    assert blocks[1].tokens == [7, 8]
    assert blocks[1].stop is True

    blocks = finalize_tokens(
        draft_tokens=[[3, 4, 5]],
        accepted_counts=[0],
        bonus=[9],
        remaining_new_tokens=[8],
        eos_token_ids=frozenset(),
    )
    assert blocks[0].tokens == [9]
    assert blocks[0].stop is False

    with pytest.raises(ValueError):
        finalize_tokens([[1]], [1], [2], [0], frozenset())


def test_finalize_tokens_respects_ignore_eos() -> None:
    common = dict(
        draft_tokens=[[3, 4, 5]],
        accepted_counts=[2],
        bonus=[9],
        remaining_new_tokens=[10],
        eos_token_ids=frozenset({4}),
    )
    blocks = finalize_tokens(**common, ignore_eos=[False])
    assert blocks[0].tokens == [3, 4]
    assert blocks[0].stop is True
    blocks = finalize_tokens(**common, ignore_eos=[True])
    assert blocks[0].tokens == [3, 4, 9]
    assert blocks[0].stop is False

    # Bonus token hitting EOS is also ignored when ignore_eos is set.
    blocks = finalize_tokens(
        draft_tokens=[[3]],
        accepted_counts=[0],
        bonus=[9],
        remaining_new_tokens=[10],
        eos_token_ids=frozenset({9}),
        ignore_eos=[True],
    )
    assert blocks[0].tokens == [9]
    assert blocks[0].stop is False
    blocks = finalize_tokens(
        draft_tokens=[[3]],
        accepted_counts=[0],
        bonus=[9],
        remaining_new_tokens=[10],
        eos_token_ids=frozenset({9}),
    )
    assert blocks[0].tokens == [9]
    assert blocks[0].stop is True

    # ignore_eos does not bypass the remaining-token length cap.
    blocks = finalize_tokens(
        draft_tokens=[[3, 4, 5]],
        accepted_counts=[2],
        bonus=[9],
        remaining_new_tokens=[1],
        eos_token_ids=frozenset(),
        ignore_eos=[True],
    )
    assert blocks[0].tokens == [3]
    assert blocks[0].stop is True

    with pytest.raises(ValueError):
        finalize_tokens([[1]], [0], [2], [5], frozenset(), ignore_eos=[False, True])


class _RecordingDraft:
    verify_width = 3
    target_layer_ids = (0, 1)

    def __init__(self, draft_tokens: torch.Tensor) -> None:
        self._draft_tokens = draft_tokens
        self.block_args: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.kv_writes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def forward_block_hidden(
        self, anchor_tokens, context_lens, req_slots, page_table_gpu, draft_kv_pool
    ) -> torch.Tensor:
        self.block_args = (
            anchor_tokens.clone(),
            context_lens.clone(),
            req_slots.clone(),
        )
        return torch.zeros(
            (int(anchor_tokens.shape[0]), self.verify_width - 1, 4),
            device=anchor_tokens.device,
        )

    def compute_base_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            (int(hidden.shape[0]), int(hidden.shape[1]), 8), device=hidden.device
        )

    def sample_markov_greedy(self, anchor_tokens, base_logits) -> torch.Tensor:
        return self._draft_tokens.to(device=base_logits.device, dtype=torch.long)

    def write_context_kv(
        self, packed_aux, positions, req_slots, page_table_gpu, draft_kv_pool
    ) -> None:
        self.kv_writes.append(
            (packed_aux.clone(), positions.clone(), req_slots.clone())
        )


class _RecordingTarget:
    def __init__(self, logits: torch.Tensor, aux: torch.Tensor) -> None:
        self._logits = logits
        self._aux = aux
        self.last_input_ids: torch.Tensor | None = None
        self.last_aux_layer_ids: tuple[int, ...] | None = None
        self.last_return_all_logits: bool | None = None

    def forward_step_with_hidden(
        self,
        plan_view,
        kv_pool,
        attention_adapter,
        kv_store_adapter,
        aux_layer_ids,
        *,
        input_ids=None,
        return_all_logits=False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.last_input_ids = input_ids.clone()
        self.last_aux_layer_ids = tuple(aux_layer_ids)
        self.last_return_all_logits = bool(return_all_logits)
        return self._logits, self._aux


class _FakePool:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.page_table_gpu = torch.zeros((2, 8), dtype=torch.int32)


def _plan_view(
    *,
    token_ids: list[int],
    seq_lens: list[int],
    req_slots: list[int],
    q_lens: list[int] | None = None,
    req_generations: list[int] | None = None,
) -> SimpleNamespace:
    batch = len(seq_lens)
    if q_lens is None:
        assert len(token_ids) % batch == 0
        q_lens = [len(token_ids) // batch] * batch
    if req_generations is None:
        req_generations = [0] * batch
    return SimpleNamespace(
        num_requests=batch,
        num_tokens=len(token_ids),
        token_ids=torch.tensor(token_ids, dtype=torch.int32),
        q_lens=torch.tensor(q_lens, dtype=torch.int32),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        req_slots=torch.tensor(req_slots, dtype=torch.int32),
        req_generations=torch.tensor(req_generations, dtype=torch.int32),
    )


def _runner(
    draft: _RecordingDraft,
    target: _RecordingTarget,
    *,
    eos_token_ids: frozenset[int] = frozenset(),
    budget_planner: object | None = None,
    verify_mode: str = "compact",
) -> tuple[DSparkRunner, _FakePool, _FakePool]:
    target_pool = _FakePool()
    draft_pool = _FakePool()
    runner = DSparkRunner(
        target_model=target,
        draft_model=draft,
        target_kv_pool=target_pool,
        draft_kv_pool=draft_pool,
        target_attention=object(),
        target_kv_store=object(),
        eos_token_ids=eos_token_ids,
        budget_planner=budget_planner,
        verify_mode=verify_mode,
    )
    return runner, target_pool, draft_pool


class _DeviceStatePool:
    def __init__(self, device: torch.device, max_batch: int = 4) -> None:
        self.device = device
        self.max_batch = max_batch
        self.max_pages_per_req = 8
        self.page_size = 4
        self.num_pages = 8
        self.scratch_page_id = 8
        self.page_table_gpu = torch.zeros(
            (max_batch, 8), dtype=torch.int32, device=device
        )


class _DeviceRecordingDraft:
    verify_width = 4
    target_layer_ids = (0,)

    def __init__(self, draft_tokens: torch.Tensor) -> None:
        self.draft_tokens = draft_tokens
        self.block_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.kv_calls: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = []

    def forward_block_hidden_device(
        self, anchor_tokens, context_lens, req_slots, page_table_gpu, draft_kv_pool
    ) -> torch.Tensor:
        self.block_calls.append(
            (anchor_tokens.clone(), context_lens.clone(), req_slots.clone())
        )
        return torch.zeros(
            (int(anchor_tokens.shape[0]), 3, 4), device=anchor_tokens.device
        )

    def compute_base_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.zeros((int(hidden.shape[0]), 3, 8), device=hidden.device)

    def sample_markov_greedy(self, anchor_tokens, base_logits) -> torch.Tensor:
        return self.draft_tokens.to(device=base_logits.device, dtype=torch.long)

    def write_context_kv_device(
        self, packed_aux, context_lens, counts, req_slots, page_table_gpu, draft_kv_pool
    ) -> None:
        self.kv_calls.append(
            (
                packed_aux.clone(),
                context_lens.clone(),
                counts.clone(),
                req_slots.clone(),
            )
        )


class _DeviceRecordingTarget:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.next_argmax = torch.zeros((2, 4), dtype=torch.long, device=device)
        self.last_input_ids: torch.Tensor | None = None
        self.last_aux: torch.Tensor | None = None
        self.last_return_all_logits: bool | None = None

    def forward_step_with_hidden(
        self,
        plan_view,
        kv_pool,
        attention_adapter,
        kv_store_adapter,
        aux_layer_ids,
        *,
        input_ids=None,
        return_all_logits=False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert input_ids is not None
        self.last_input_ids = input_ids.clone()
        self.last_return_all_logits = bool(return_all_logits)
        n = int(input_ids.shape[0])
        vocab = 16
        logits = torch.full((n, vocab), -10.0, device=self.device)
        rows = torch.arange(n, device=self.device)
        logits[rows, self.next_argmax.reshape(-1)] = 10.0
        aux = torch.arange(n * 4, dtype=torch.float32, device=self.device).reshape(n, 4)
        aux = aux + int(plan_view.step_id) * 1000.0
        self.last_aux = aux.clone()
        return logits, aux


class _DeviceRecordingKVStore:
    def __init__(self) -> None:
        self.calls: list[tuple[int, torch.Tensor, int]] = []

    def prepare_verify_device(self, plan_view, kv_pool, context_lens_gpu, q_len=8):
        self.calls.append(
            (int(plan_view.step_id), context_lens_gpu.clone(), int(q_len))
        )


class _DeviceRecordingAttention:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def prepare_verify_device(self, batch: int, max_q_len: int = 8) -> None:
        self.calls.append((int(batch), int(max_q_len)))


def _pinned_plan_view(
    *,
    step_id: int,
    token_ids: list[int],
    seq_lens: list[int],
    req_slots: list[int],
    width: int,
) -> SimpleNamespace:
    batch = len(seq_lens)
    return SimpleNamespace(
        step_id=step_id,
        num_requests=batch,
        num_tokens=len(token_ids),
        token_ids=torch.tensor(token_ids, dtype=torch.int32, pin_memory=True),
        q_lens=torch.tensor([width] * batch, dtype=torch.int32, pin_memory=True),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, pin_memory=True),
        req_slots=torch.tensor(req_slots, dtype=torch.int32, pin_memory=True),
        req_generations=torch.tensor([1] * batch, dtype=torch.int32, pin_memory=True),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dspark_runner_launch_decode_device_state_and_double_buffering() -> None:
    device = torch.device("cuda")
    target_pool = _DeviceStatePool(device)
    draft_pool = _DeviceStatePool(device)
    draft = _DeviceRecordingDraft(
        torch.tensor([[3, 4, 5], [7, 8, 9]], dtype=torch.long, device=device)
    )
    target = _DeviceRecordingTarget(device)
    kv_store = _DeviceRecordingKVStore()
    attention = _DeviceRecordingAttention()
    runner = DSparkRunner(
        target_model=target,
        draft_model=draft,
        target_kv_pool=target_pool,
        draft_kv_pool=draft_pool,
        target_attention=attention,
        target_kv_store=kv_store,
        eos_token_ids=frozenset(),
    )

    # Batch rows map to slots [2, 0]; context_lens = seq_lens - W = [3, 1].
    plan1 = _pinned_plan_view(
        step_id=5,
        token_ids=[10, 99, 99, 99, 20, 99, 99, 99],
        seq_lens=[7, 5],
        req_slots=[2, 0],
        width=4,
    )
    target.next_argmax = torch.tensor(
        [[3, 4, 5, 9], [1, 8, 9, 6]], dtype=torch.long, device=device
    )
    handle1 = runner.launch_decode_device(plan1, initial_state=True, buf_idx=0)
    assert handle1.step_id == 5
    assert handle1.buf_idx == 0
    assert list(handle1.req_slots) == [2, 0]
    assert list(handle1.req_gens) == [1, 1]
    assert tuple(handle1.tokens.shape) == (2, 4)
    assert tuple(handle1.counts.shape) == (2,)
    assert handle1.tokens.dtype == torch.int64
    assert handle1.counts.dtype == torch.int32

    # Launch N+1 without reading N; provisional plan lengths/tokens must be ignored.
    draft.draft_tokens = torch.tensor(
        [[2, 6, 1], [8, 4, 0]], dtype=torch.long, device=device
    )
    target.next_argmax = torch.tensor(
        [[2, 6, 1, 7], [8, 4, 0, 3]], dtype=torch.long, device=device
    )
    plan2 = _pinned_plan_view(
        step_id=6,
        token_ids=[0, 0, 0, 0, 0, 0, 0, 0],
        seq_lens=[999, 999],
        req_slots=[2, 0],
        width=4,
    )
    handle2 = runner.launch_decode_device(plan2, initial_state=False, buf_idx=1)
    assert handle2.step_id == 6
    assert handle2.buf_idx == 1

    torch.cuda.synchronize()
    tokens1, counts1 = runner.read_device_tokens(handle1)
    tokens2, counts2 = runner.read_device_tokens(handle2)
    assert tokens1 == [[3, 4, 5, 9], [1, 0, 0, 0]]
    assert counts1 == [4, 1]
    assert tokens2 == [[2, 6, 1, 7], [8, 4, 0, 3]]
    assert counts2 == [4, 4]

    a1, c1, s1 = draft.block_calls[0]
    a2, c2, s2 = draft.block_calls[1]
    assert a1.tolist() == [10, 20]
    assert c1.tolist() == [3, 1]
    assert s1.tolist() == [2, 0]
    assert a2.tolist() == [9, 1]
    assert c2.tolist() == [7, 2]
    assert s2.tolist() == [2, 0]

    assert target.last_input_ids is not None
    assert target.last_input_ids.tolist() == [9, 2, 6, 1, 1, 8, 4, 0]
    assert target.last_return_all_logits is True

    assert kv_store.calls[0][0] == 5
    assert kv_store.calls[0][1].tolist() == [3, 1]
    assert kv_store.calls[0][2] == 4
    assert kv_store.calls[1][0] == 6
    assert kv_store.calls[1][1].tolist() == [7, 2]
    assert attention.calls == [(2, 4), (2, 4)]

    aux1, ctx1, cnt1, slot1 = draft.kv_calls[0]
    assert torch.equal(aux1, target.last_aux - 1000.0)
    assert ctx1.tolist() == [3, 1]
    assert cnt1.tolist() == [4, 1]
    assert slot1.tolist() == [2, 0]
    _, ctx2, cnt2, _ = draft.kv_calls[1]
    assert ctx2.tolist() == [7, 2]
    assert cnt2.tolist() == [4, 4]

    state = runner.device_state
    assert state.context_len.tolist() == [6, 0, 11, 0]
    assert state.anchor.tolist() == [3, 0, 7, 0]


class _DynamicRecordingDraft:
    verify_width = 4
    target_layer_ids = (0,)

    def __init__(self, draft_tokens: torch.Tensor, confidence: torch.Tensor) -> None:
        self.draft_tokens = draft_tokens
        self.confidence = confidence
        self.kv_calls: list[tuple[torch.Tensor, ...]] = []
        self.kv_packed_calls: list[tuple[torch.Tensor, ...]] = []

    def forward_block_hidden_device(
        self, anchor_tokens, context_lens, req_slots, page_table_gpu, draft_kv_pool
    ) -> torch.Tensor:
        return torch.zeros(
            (int(anchor_tokens.shape[0]), 3, 4), device=anchor_tokens.device
        )

    def compute_base_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.zeros((int(hidden.shape[0]), 3, 8), device=hidden.device)

    def sample_markov_greedy(self, anchor_tokens, base_logits) -> torch.Tensor:
        return self.draft_tokens.to(device=base_logits.device, dtype=torch.long)

    def compute_confidence(self, hidden, anchor_tokens, draft_tokens) -> torch.Tensor:
        return self.confidence.to(device=hidden.device, dtype=torch.float32)

    def write_context_kv_device(
        self, packed_aux, context_lens, counts, req_slots, page_table_gpu, draft_kv_pool
    ) -> None:
        self.kv_calls.append(
            (
                packed_aux.clone(),
                context_lens.clone(),
                counts.clone(),
                req_slots.clone(),
            )
        )

    def write_context_kv_device_packed(
        self,
        packed_aux,
        qo_indptr_gpu,
        context_lens,
        counts,
        req_slots,
        page_table_gpu,
        draft_kv_pool,
        width=None,
    ) -> None:
        self.kv_packed_calls.append(
            (
                packed_aux.clone(),
                qo_indptr_gpu.clone(),
                context_lens.clone(),
                counts.clone(),
                req_slots.clone(),
                width,
            )
        )


class _DynamicTokenFunctionTarget:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.input_shapes: list[int] = []
        self.received_plan_num_tokens: list[int] = []

    def forward_step_with_hidden(
        self,
        plan_view,
        kv_pool,
        attention_adapter,
        kv_store_adapter,
        aux_layer_ids,
        *,
        input_ids=None,
        return_all_logits=False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert input_ids is not None
        assert return_all_logits is True
        ids = input_ids.to(device=self.device, dtype=torch.long)
        n = int(ids.shape[0])
        self.input_shapes.append(n)
        self.received_plan_num_tokens.append(int(plan_view.num_tokens))
        vocab = 32
        logits = torch.full((n, vocab), -10.0, device=self.device)
        argmax = (ids + 1) % vocab
        logits[torch.arange(n, device=self.device), argmax] = 10.0
        aux = ids.to(torch.float32).unsqueeze(1).expand(n, 4).clone()
        return logits, aux


class _DynamicRecordingKVStore:
    def __init__(self) -> None:
        self.calls: list[tuple[int, torch.Tensor, int]] = []
        self.packed_calls: list[tuple[int, torch.Tensor, torch.Tensor, int]] = []

    def prepare_verify_device(self, plan_view, kv_pool, context_lens_gpu, q_len=8):
        self.calls.append(
            (int(plan_view.step_id), context_lens_gpu.clone(), int(q_len))
        )

    def prepare_verify_device_packed(
        self, plan_view, kv_pool, context_lens_gpu, verify_lens_gpu, total_rows
    ):
        self.packed_calls.append(
            (
                int(plan_view.step_id),
                context_lens_gpu.clone(),
                verify_lens_gpu.clone(),
                int(total_rows),
            )
        )


def _dynamic_runner_setup(
    device: torch.device,
    *,
    verify_mode: str = "compact",
    budget_planner=None,
):
    target_pool = _DeviceStatePool(device, max_batch=4)
    draft_pool = _DeviceStatePool(device, max_batch=4)
    draft_tokens = torch.tensor(
        [[11, 12, 13], [21, 22, 23]], dtype=torch.long, device=device
    )
    confidence = torch.tensor(
        [[0.9, 0.1, 0.1], [0.2, 0.8, 0.1]], dtype=torch.float32, device=device
    )
    draft = _DynamicRecordingDraft(draft_tokens, confidence)
    target = _DynamicTokenFunctionTarget(device)
    kv_store = _DynamicRecordingKVStore()
    attention = _DeviceRecordingAttention()
    runner = DSparkRunner(
        target_model=target,
        draft_model=draft,
        target_kv_pool=target_pool,
        draft_kv_pool=draft_pool,
        target_attention=attention,
        target_kv_store=kv_store,
        eos_token_ids=frozenset(),
        budget_planner=budget_planner,
        verify_mode=verify_mode,
    )
    return runner, draft, target, kv_store, attention, confidence


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["compact", "cap-accept"])
def test_dspark_runner_dynamic_launch_read_and_metrics(mode: str) -> None:
    device = torch.device("cuda")
    runner, draft, target, kv_store, attention, confidence = _dynamic_runner_setup(
        device, verify_mode=mode
    )
    plan = _pinned_plan_view(
        step_id=9,
        token_ids=[10, 99, 99, 99, 20, 99, 99, 99],
        seq_lens=[7, 5],
        req_slots=[1, 0],
        width=4,
    )
    handle = runner.launch_decode_device(
        plan, initial_state=True, buf_idx=0, total_budget=4
    )
    assert handle.confidence is not None
    assert handle.verify_lens is not None
    assert tuple(handle.tokens.shape) == (2, 4)
    assert tuple(handle.confidence.shape) == (2, 3)
    assert tuple(handle.verify_lens.shape) == (2,)
    assert handle.verify_rows == (4 if mode == "compact" else 8)

    rows, counts = runner.read_device_tokens(handle)
    assert rows == [[11, 12, 0, 0], [21, 22, 0, 0]]
    assert counts == [2, 2]
    assert runner.last_verify_lens == [2, 2]
    assert runner.last_total_verify_rows == (4 if mode == "compact" else 8)
    expected_margin_rows = 4 if mode == "compact" else 8
    assert runner.last_counts == [2, 2]
    assert len(runner.last_verify_margins) == expected_margin_rows
    assert runner.last_verify_margins == pytest.approx([20.0] * expected_margin_rows)
    assert runner.last_verify_margin_min == pytest.approx(20.0)
    hist0 = runner._confidence_history[(1, 1)]
    hist1 = runner._confidence_history[(0, 1)]
    assert hist0 == pytest.approx(tuple(float(v) for v in confidence[0]))
    assert hist1 == pytest.approx(tuple(float(v) for v in confidence[1]))

    state = runner.device_state
    assert state.context_len.tolist() == [3, 5, 0, 0]
    assert state.anchor.tolist() == [22, 12, 0, 0]
    assert target.input_shapes == [4 if mode == "compact" else 8]
    assert target.received_plan_num_tokens == [8]
    assert attention.calls == [(2, 4)]

    if mode == "compact":
        assert kv_store.calls == []
        assert len(kv_store.packed_calls) == 1
        step_id, ctx, verify_lens, total_rows = kv_store.packed_calls[0]
        assert step_id == 9
        assert ctx.tolist() == [3, 1]
        assert verify_lens.tolist() == [2, 2]
        assert total_rows == 4
        assert draft.kv_calls == []
        assert len(draft.kv_packed_calls) == 1
        aux, qo_indptr, ctx2, cnt, slots, width = draft.kv_packed_calls[0]
        assert aux.shape == (4, 4)
        expected_aux = torch.tensor(
            [10, 11, 20, 21], device=device, dtype=torch.float32
        )[:, None].expand(4, 4)
        assert torch.equal(aux, expected_aux)
        assert qo_indptr.tolist() == [0, 2, 4]
        assert ctx2.tolist() == [3, 1]
        assert cnt.tolist() == [2, 2]
        assert slots.tolist() == [1, 0]
        assert width == 4
    else:
        assert kv_store.packed_calls == []
        assert len(kv_store.calls) == 1
        assert kv_store.calls[0][0] == 9
        assert kv_store.calls[0][1].tolist() == [3, 1]
        assert kv_store.calls[0][2] == 4
        assert draft.kv_packed_calls == []
        assert len(draft.kv_calls) == 1
        aux, ctx2, cnt, slots = draft.kv_calls[0]
        assert aux.shape == (8, 4)
        expected_aux = torch.tensor(
            [10, 11, 12, 13, 20, 21, 22, 23], device=device, dtype=torch.float32
        )[:, None].expand(8, 4)
        assert torch.equal(aux, expected_aux)
        assert ctx2.tolist() == [3, 1]
        assert cnt.tolist() == [2, 2]
        assert slots.tolist() == [1, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dspark_runner_decode_step_device_sync_dynamic() -> None:
    device = torch.device("cuda")
    planner = FixedBudgetPlanner(4)
    runner, draft, target, kv_store, attention, _ = _dynamic_runner_setup(
        device, verify_mode="compact", budget_planner=planner
    )
    plan = _pinned_plan_view(
        step_id=11,
        token_ids=[10, 99, 99, 99, 20, 99, 99, 99],
        seq_lens=[7, 5],
        req_slots=[1, 0],
        width=4,
    )
    blocks = runner.decode_step_device_sync(plan, [10, 10], ignore_eos=[True, False])
    assert [block.tokens for block in blocks] == [[11, 12], [21, 22]]
    assert [block.stop for block in blocks] == [False, False]
    assert planner.calls == [[None, None]]
    assert runner.last_verify_lens == [2, 2]
    assert runner.last_total_verify_rows == 4
    assert (1, 1) in runner._confidence_history
    assert (0, 1) in runner._confidence_history
    assert target.input_shapes == [4]
    assert attention.calls == [(2, 4)]
    assert len(kv_store.packed_calls) == 1
    assert len(draft.kv_packed_calls) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["compact", "cap-accept"])
def test_dspark_sync_dynamic_truncates_before_draft_kv_injection(mode: str) -> None:
    device = torch.device("cuda")
    planner = FixedBudgetPlanner(4)
    runner, draft, _target, _kv_store, _attention, _ = _dynamic_runner_setup(
        device, verify_mode=mode, budget_planner=planner
    )
    plan = _pinned_plan_view(
        step_id=11,
        token_ids=[10, 99, 99, 99, 20, 99, 99, 99],
        seq_lens=[7, 5],
        req_slots=[1, 0],
        width=4,
    )
    # req 0 truncates [11, 12] to remaining=1; req 1 keeps [21, 22].
    blocks = runner.decode_step_device_sync(plan, [1, 10])
    assert [block.tokens for block in blocks] == [[11], [21, 22]]
    assert [block.stop for block in blocks] == [True, False]

    # Deferred launch does not advance device state by the untruncated block.
    state = runner.device_state
    assert int(state.context_len[1].item()) == 3
    assert int(state.context_len[0].item()) == 1
    assert int(state.anchor[1].item()) == 10
    assert int(state.anchor[0].item()) == 20

    if mode == "compact":
        assert len(draft.kv_packed_calls) == 1
        _aux, qo_indptr, _ctx, counts, _slots, width = draft.kv_packed_calls[0]
        assert qo_indptr.tolist() == [0, 2, 4]
        assert counts.tolist() == [1, 2]
        assert width == 4
        assert draft.kv_calls == []
    else:
        assert len(draft.kv_calls) == 1
        _aux, _ctx, counts, _slots = draft.kv_calls[0]
        assert counts.tolist() == [1, 2]
        assert draft.kv_packed_calls == []

    # EOS truncation also keeps committed counts only.
    runner.eos_token_ids = frozenset({11})
    blocks_eos = runner.decode_step_device_sync(plan, [10, 10])
    assert [block.tokens for block in blocks_eos] == [[11], [21, 22]]
    assert [block.stop for block in blocks_eos] == [True, False]
    if mode == "compact":
        counts = draft.kv_packed_calls[-1][3]
    else:
        counts = draft.kv_calls[-1][2]
    assert counts.tolist() == [1, 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dspark_launch_rejects_req_generations_length_mismatch() -> None:
    device = torch.device("cuda")
    runner, _draft, _target, _kv_store, _attention, _ = _dynamic_runner_setup(device)
    plan = _pinned_plan_view(
        step_id=12,
        token_ids=[10, 99, 99, 99, 20, 99, 99, 99],
        seq_lens=[7, 5],
        req_slots=[1, 0],
        width=4,
    )
    plan.req_generations = plan.req_generations[:1]
    with pytest.raises(ValueError, match="req_generations"):
        runner.launch_decode_device(plan, initial_state=True, buf_idx=0, total_budget=4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dspark_read_device_tokens_side_stream_ignores_later_main_stream_work() -> None:
    device = torch.device("cuda")
    pool = _DeviceStatePool(device)
    runner = DSparkRunner(
        target_model=object(),
        draft_model=SimpleNamespace(verify_width=4, target_layer_ids=(0,)),
        target_kv_pool=pool,
        draft_kv_pool=pool,
        target_attention=object(),
        target_kv_store=object(),
        eos_token_ids=frozenset(),
    )
    tokens = torch.tensor(
        [[3, 4, 5, 9], [1, 0, 0, 0]], dtype=torch.int64, device=device
    )
    counts = torch.tensor([4, 1], dtype=torch.int32, device=device)
    handle = DeviceStepHandle(
        step_id=1,
        req_slots=[0],
        req_gens=[1],
        req_ids=[1],
        buf_idx=0,
        tokens=tokens,
        counts=counts,
    )
    done_n = torch.cuda.Event()
    done_n.record()
    # Simulate N+1 kernels queued behind N on the main stream.
    torch.cuda._sleep(1_000_000_000)
    done_n1 = torch.cuda.Event()
    done_n1.record()
    rows, counts_out = runner.read_device_tokens(handle, after_event=done_n)
    assert rows == [[3, 4, 5, 9], [1, 0, 0, 0]]
    assert counts_out == [4, 1]
    assert runner._copy_done_events[0].query() is True
    assert done_n1.query() is False
    torch.cuda.synchronize()


def test_dspark_runner_decode_step_reads_anchor_offsets_and_injects_committed_rows() -> (
    None
):
    draft = _RecordingDraft(torch.tensor([[3, 4], [7, 8]], dtype=torch.long))
    logits = torch.full((2, 3, 6), -10.0)
    for row, tok in enumerate([3, 4, 5]):
        logits[0, row, tok] = 10.0
    logits[1, 0, 1] = 10.0
    aux = torch.arange(6 * 4, dtype=torch.float32).reshape(6, 4)
    target = _RecordingTarget(logits.reshape(6, 6), aux)
    runner, _, _ = _runner(draft, target)
    assert runner.verify_width == 3
    assert runner.target_layer_ids == (0, 1)

    plan = _plan_view(
        token_ids=[10, 99, 99, 20, 99, 99],
        seq_lens=[7, 5],
        req_slots=[0, 1],
    )
    blocks = runner.decode_step(plan, [10, 10])
    assert all(isinstance(block, TokenBlock) for block in blocks)
    assert [block.tokens for block in blocks] == [[3, 4, 5], [1]]
    assert [block.stop for block in blocks] == [False, False]

    assert draft.block_args is not None
    anchors, context_lens, req_slots = draft.block_args
    assert anchors.tolist() == [10, 20]
    assert context_lens.tolist() == [4, 2]
    assert req_slots.tolist() == [0, 1]
    assert target.last_input_ids is not None
    assert target.last_input_ids.tolist() == [10, 3, 4, 20, 7, 8]
    assert target.last_aux_layer_ids == (0, 1)
    assert target.last_return_all_logits is True

    assert len(draft.kv_writes) == 1
    packed, positions, slots = draft.kv_writes[0]
    assert torch.equal(packed, aux[[0, 1, 2, 3]])
    assert positions.tolist() == [4, 5, 6, 2]
    assert slots.tolist() == [0, 0, 0, 1]


def test_dspark_runner_injects_kv_for_stopped_requests() -> None:
    draft = _RecordingDraft(torch.tensor([[3, 4], [7, 8]], dtype=torch.long))
    logits = torch.full((2, 3, 6), -10.0)
    for row, tok in enumerate([3, 4, 5]):
        logits[0, row, tok] = 10.0
    logits[1, 0, 1] = 10.0
    aux = torch.arange(6 * 4, dtype=torch.float32).reshape(6, 4)
    target = _RecordingTarget(logits.reshape(6, 6), aux)
    runner, _, _ = _runner(draft, target, eos_token_ids=frozenset({4}))

    plan = _plan_view(
        token_ids=[10, 99, 99, 20, 99, 99],
        seq_lens=[7, 5],
        req_slots=[0, 1],
    )
    blocks = runner.decode_step(plan, [10, 10])
    assert [block.tokens for block in blocks] == [[3, 4], [1]]
    assert [block.stop for block in blocks] == [True, False]

    assert len(draft.kv_writes) == 1
    packed, positions, slots = draft.kv_writes[0]
    assert torch.equal(packed, aux[[0, 1, 3]])
    assert positions.tolist() == [4, 5, 2]
    assert slots.tolist() == [0, 0, 1]


def test_dspark_runner_decode_step_threads_ignore_eos() -> None:
    draft = _RecordingDraft(torch.tensor([[3, 4], [7, 8]], dtype=torch.long))
    logits = torch.full((2, 3, 6), -10.0)
    for row, tok in enumerate([3, 4, 5]):
        logits[0, row, tok] = 10.0
    logits[1, 0, 1] = 10.0
    aux = torch.arange(6 * 4, dtype=torch.float32).reshape(6, 4)
    target = _RecordingTarget(logits.reshape(6, 6), aux)
    runner, _, _ = _runner(draft, target, eos_token_ids=frozenset({4, 1}))

    plan = _plan_view(
        token_ids=[10, 99, 99, 20, 99, 99],
        seq_lens=[7, 5],
        req_slots=[0, 1],
    )
    blocks = runner.decode_step(plan, [10, 10], ignore_eos=[True, False])
    assert [block.tokens for block in blocks] == [[3, 4, 5], [1]]
    assert [block.stop for block in blocks] == [False, True]
    packed, positions, slots = draft.kv_writes[0]
    assert torch.equal(packed, aux[[0, 1, 2, 3]])
    assert positions.tolist() == [4, 5, 6, 2]
    assert slots.tolist() == [0, 0, 0, 1]

    with pytest.raises(ValueError, match="ignore_eos"):
        runner.decode_step(plan, [10, 10], ignore_eos=[True])


def test_dspark_runner_inject_prefill_writes_chunk_positions_and_slots() -> None:
    draft = _RecordingDraft(torch.zeros((2, 2), dtype=torch.long))
    target = _RecordingTarget(torch.zeros(1), torch.zeros(1))
    runner, _, _ = _runner(draft, target)
    aux = torch.arange(5 * 4, dtype=torch.float32).reshape(5, 4)
    plan = _plan_view(
        token_ids=[1, 2, 3, 4, 5],
        q_lens=[2, 3],
        seq_lens=[5, 7],
        req_slots=[0, 1],
    )
    runner.inject_prefill(plan, aux)

    assert len(draft.kv_writes) == 1
    packed, positions, slots = draft.kv_writes[0]
    assert torch.equal(packed, aux)
    assert positions.tolist() == [3, 4, 4, 5, 6]
    assert slots.tolist() == [0, 0, 1, 1, 1]


def test_dspark_budget_planner_flat_and_table() -> None:
    flat = DSparkBudgetPlanner(gamma=3)
    assert flat.gamma == 3
    assert flat.width == 4
    assert flat.plan_batch_budget([]) == 0
    assert flat.plan_batch_budget([None, None]) == 8
    assert flat.plan_batch_budget([None, [0.9, 0.9, 0.9]]) == 8

    # An equal/uninitialized cost table degenerates to verify-all.
    equal = DSparkBudgetPlanner(
        gamma=3, cost_table=[0.5, 0.5, 0.5], default_verify_len=2
    )
    assert equal.plan_batch_budget([None, [0.1, 0.1, 0.1]]) == 8

    table = DSparkBudgetPlanner(gamma=3, cost_table=[0.4, 0.7, 0.9])
    histories = [
        None,  # None -> width 4
        [0.9, 0.8, 0.95],  # full prefix -> 4
        [0.9, 0.5, 0.95],  # prefix 1 -> 2
        [0.1, 0.9, 0.9],  # prefix 0 -> 1
        [0.4, 0.7, 0.9],  # equals cost, not strictly above -> 1
    ]
    assert table.plan_batch_budget(histories) == 4 + 4 + 2 + 1 + 1

    defaulted = DSparkBudgetPlanner(
        gamma=3, cost_table=[0.4, 0.7, 0.9], default_verify_len=2
    )
    assert defaulted.plan_batch_budget([None, [0.9, 0.5, 0.5]]) == 4
    assert defaulted.plan_batch_budget([None]) == 2

    gamma1 = DSparkBudgetPlanner(gamma=1)
    assert gamma1.width == 2
    assert gamma1.plan_batch_budget([[0.6], [0.5], None]) == 6
    # A single-entry cost table is necessarily flat -> verify-all.
    assert (
        DSparkBudgetPlanner(gamma=1, cost_table=[0.5]).plan_batch_budget([[0.6]]) == 2
    )

    with pytest.raises(ValueError):
        DSparkBudgetPlanner(gamma=0)
    with pytest.raises(ValueError):
        DSparkBudgetPlanner(gamma=3, width=3)
    with pytest.raises(ValueError):
        DSparkBudgetPlanner(gamma=3, cost_table=[0.5, 0.5])
    with pytest.raises(ValueError):
        DSparkBudgetPlanner(gamma=3, default_verify_len=0)
    with pytest.raises(ValueError):
        DSparkBudgetPlanner(gamma=3, default_verify_len=5)
    with pytest.raises(ValueError):
        table.plan_batch_budget([[0.5, 0.5]])


_ALLOC_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device_name", _ALLOC_DEVICES)
def test_allocate_verify_lens_budget_and_prefix(device_name: str) -> None:
    device = torch.device(device_name)
    confidence = torch.tensor(
        [[0.9, 0.1, 0.1], [0.9, 0.8, 0.7]], dtype=torch.float32, device=device
    )
    at_min = allocate_verify_lens(confidence, 2)
    assert at_min.tolist() == [1, 1]
    assert at_min.dtype == torch.int32
    assert at_min.device.type == device.type
    assert allocate_verify_lens(confidence, 8).tolist() == [4, 4]
    assert allocate_verify_lens(confidence, 3).tolist() == [2, 1]
    assert allocate_verify_lens(confidence, 5).tolist() == [2, 3]
    assert allocate_verify_lens(confidence, 6).tolist() == [2, 4]
    # Clamp out-of-range budgets to [bs, bs * width].
    assert allocate_verify_lens(confidence, 0).tolist() == [1, 1]
    assert allocate_verify_lens(confidence, -7).tolist() == [1, 1]
    assert allocate_verify_lens(confidence, 100).tolist() == [4, 4]

    # Ties go to the lowest request index.
    tied = torch.tensor(
        [[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=torch.float32, device=device
    )
    assert allocate_verify_lens(tied, 3).tolist() == [2, 1]

    # A second proposal only pays off if the first was accepted (0.8 * 0.7 < 0.6).
    survival = torch.tensor([[0.8, 0.7], [0.6, 0.1]], device=device)
    assert allocate_verify_lens(survival, 4).tolist() == [2, 2]

    # gamma=1 edge: width defaults to 2.
    one_pos = torch.tensor([[0.9], [0.2]], dtype=torch.float32, device=device)
    assert allocate_verify_lens(one_pos, 2).tolist() == [1, 1]
    assert allocate_verify_lens(one_pos, 3).tolist() == [2, 1]
    assert allocate_verify_lens(one_pos, 4).tolist() == [2, 2]

    for budget in range(2, 9):
        lens = allocate_verify_lens(confidence, budget)
        assert lens.dtype == torch.int32
        assert int(lens.sum()) == budget
        assert int(lens.min()) >= 1
        assert int(lens.max()) <= 4
        assert torch.equal(lens, allocate_verify_lens(confidence, budget))


def test_allocate_verify_lens_rejects_bad_inputs_and_avoids_host_sync() -> None:
    conf = torch.rand((2, 3))
    with pytest.raises(ValueError):
        allocate_verify_lens(torch.rand(3), 3)
    with pytest.raises(ValueError):
        allocate_verify_lens(torch.rand((2, 3, 1)), 3)
    with pytest.raises(ValueError):
        allocate_verify_lens(torch.zeros((2, 0)), 2)
    with pytest.raises(ValueError):
        allocate_verify_lens(conf, 3, width=3)
    empty = allocate_verify_lens(torch.zeros((0, 3)), 4)
    assert empty.shape == (0,)
    assert empty.dtype == torch.int32

    source = inspect.getsource(allocate_verify_lens)
    for token in (
        ".item(",
        ".tolist(",
        ".cpu(",
        ".numpy(",
        "masked_select",
        "nonzero",
    ):
        assert token not in source


class FixedBudgetPlanner:
    def __init__(self, budget: int) -> None:
        self.budget = budget
        self.calls: list[list[tuple[float, ...] | None]] = []

    def plan_batch_budget(self, histories) -> int:
        self.calls.append(list(histories))
        return self.budget


class RecordingPlanner(FixedBudgetPlanner):
    """Records the histories passed on every planning call."""


def _history_plan(slots: list[int], gens: list[int]) -> SimpleNamespace:
    return SimpleNamespace(
        num_requests=len(slots),
        req_slots=torch.tensor(slots, dtype=torch.int32),
        req_generations=torch.tensor(gens, dtype=torch.int32),
    )


def test_dspark_runner_history_and_budget_lag() -> None:
    draft = _RecordingDraft(torch.zeros((2, 2), dtype=torch.long))
    target = _RecordingTarget(torch.zeros(1), torch.zeros(1))
    planner = FixedBudgetPlanner(5)
    runner, _, _ = _runner(draft, target, budget_planner=planner)
    assert runner.verify_mode == "compact"
    assert runner.last_verify_lens == []
    assert runner.last_total_verify_rows == 0

    assert runner.plan_budget(_history_plan([], [])) == 0
    assert planner.calls == []

    plan = _history_plan([0, 1], [1, 1])
    assert runner.plan_budget(plan) == 5
    assert planner.calls[-1] == [None, None]

    planner.budget = 100
    assert runner.plan_budget(plan) == 6
    planner.budget = -4
    assert runner.plan_budget(plan) == 2
    planner.budget = 5

    runner.update_history([0, 1], [1, 1], [[0.9, 0.8], [0.2, 0.1]])
    assert runner.plan_budget(plan) == 5
    assert planner.calls[-1] == [(0.9, 0.8), (0.2, 0.1)]

    # Slot/generation keys are isolated.
    runner.update_history([0], [2], [[0.4, 0.3]])
    plan_gen2 = _history_plan([0, 1], [2, 1])
    assert runner.plan_budget(plan_gen2) == 5
    assert planner.calls[-1] == [(0.4, 0.3), (0.2, 0.1)]

    with pytest.raises(ValueError):
        runner.update_history([0], [1], [[0.5]])
    with pytest.raises(ValueError):
        runner.update_history([0, 1], [1], [[0.5, 0.5]])
    with pytest.raises(ValueError, match="num_requests"):
        runner.plan_budget(
            SimpleNamespace(
                num_requests=1,
                req_slots=torch.tensor([0, 1], dtype=torch.int32),
                req_generations=torch.tensor([1, 1], dtype=torch.int32),
            )
        )
    with pytest.raises(ValueError, match="verify_mode"):
        _runner(draft, target, verify_mode="bogus")
    with pytest.raises(ValueError, match="plan_batch_budget"):
        _runner(draft, target, budget_planner=object())

    prefill_plan = _plan_view(
        token_ids=[1, 2],
        q_lens=[2],
        seq_lens=[2],
        req_slots=[0],
        req_generations=[3],
    )
    runner.reset_history(prefill_plan)
    assert (0, 1) not in runner._confidence_history
    assert (0, 2) not in runner._confidence_history
    assert runner._confidence_history[(1, 1)] == (0.2, 0.1)

    runner.update_history([1], [2], [[0.7, 0.6]])
    assert (1, 2) in runner._confidence_history
    aux = torch.arange(2 * 4, dtype=torch.float32).reshape(2, 4)
    runner.inject_prefill(prefill_plan, aux)
    assert (0, 1) not in runner._confidence_history
    assert (1, 1) in runner._confidence_history
    assert (1, 2) in runner._confidence_history

    # Default planner is flat verify-all even when history exists.
    default_runner, _, _ = _runner(draft, target)
    assert isinstance(default_runner.budget_planner, DSparkBudgetPlanner)
    assert default_runner.verify_mode == "compact"
    default_runner.update_history([0, 1], [1, 1], [[0.9, 0.9], [0.1, 0.1]])
    assert default_runner.plan_budget(plan) == 6


@pytest.mark.skipif(not Path(_QWEN3_06B).is_dir(), reason="Qwen3-0.6B required")
def test_builder_rejects_incompatible_draft_target(tmp_path: Path) -> None:
    path = write_tiny_dspark_checkpoint(tmp_path)
    draft = DSparkDraftModel(path, device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match="hidden_size|vocab|draft"):
        EngineBuilder(
            model=Qwen3(_QWEN3_06B, device="cpu"),
            draft_model=draft,
            attention=TorchRefAttention(),
        ).build()


class _HugeDraftStub:
    verify_width = 2
    target_layer_ids = (0,)

    class config:
        hidden_size = 1024
        vocab_size = 151936
        num_hidden_layers = 1
        num_attention_heads = 16
        num_key_value_heads = 8
        head_dim = 128
        rms_norm_eps = 1e-6
        rope_theta = 1_000_000.0

    load_called = False

    def estimate_weight_bytes(self) -> int:
        return 4 * 1024**3

    def kv_bytes_per_token(self) -> int:
        return 8 * 128 * 2

    def load_weights(self, *args, **kwargs) -> None:
        type(self).load_called = True

    def attach_shared_modules(self, *args, **kwargs) -> None:
        pass


@pytest.mark.skipif(not Path(_QWEN3_06B).is_dir(), reason="Qwen3-0.6B required")
def test_builder_counts_draft_weight_in_vram_budget() -> None:
    _HugeDraftStub.load_called = False
    with pytest.raises(ValueError, match="VRAM|budget"):
        EngineBuilder(
            model=Qwen3(_QWEN3_06B, device="cpu"),
            draft_model=_HugeDraftStub(),
            attention=TorchRefAttention(),
            enable_overlap=False,
        ).build()
    assert _HugeDraftStub.load_called is False


def _matching_draft_config(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = dict(
        hidden_size=1024,
        vocab_size=151936,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class _SmallDraftStub:
    verify_width = 8
    target_layer_ids = (0,)
    config = _matching_draft_config()

    def estimate_weight_bytes(self) -> int:
        return 1024 * 1024

    def kv_bytes_per_token(self) -> int:
        return 2 * 8 * 128 * 2

    def load_weights(self, *args, **kwargs) -> None:
        pass

    def attach_shared_modules(self, *args, **kwargs) -> None:
        pass


@pytest.mark.skipif(not Path(_QWEN3_06B).is_dir(), reason="Qwen3-0.6B required")
def test_builder_draft_page_table_includes_verify_window_slack(monkeypatch) -> None:
    model = Qwen3(_QWEN3_06B, device="cpu")
    monkeypatch.setattr(model, "load_weights", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *args, **kwargs: 0)
    engine = EngineBuilder(
        model=model,
        draft_model=_SmallDraftStub(),
        attention=TorchRefAttention(),
        max_batch=2,
        max_seq_len=64,
        max_prefill_tokens=32,
        page_size=16,
        enable_overlap=False,
    ).build()
    try:
        ex = engine.executor
        expected_pages = (64 + 8 - 1 + 16 - 1) // 16
        assert expected_pages == 5
        assert ex.kv_pool.max_pages_per_req == expected_pages
        assert ex.spec_runner.draft_kv_pool.max_pages_per_req == expected_pages
        assert tuple(ex.kv_pool.page_table_gpu.shape) == (2, expected_pages)
        assert tuple(ex.spec_runner.draft_kv_pool.page_table_gpu.shape) == (
            2,
            expected_pages,
        )
        assert ex.runtime_config.layout.max_page_updates == 2 * expected_pages
        assert ex._max_seq_len == 64
        ex.submit([1, 2, 3], max_new_tokens=61, temperature=0.0)
        with pytest.raises(ValueError, match="max_seq_len"):
            ex.submit([1, 2, 3], max_new_tokens=62, temperature=0.0)
    finally:
        engine.close()


class _OverlapAttention(TorchRefAttention):
    def prepare_verify_device(self, batch: int, max_q_len: int = 8) -> None:
        pass


@pytest.mark.skipif(not Path(_QWEN3_06B).is_dir(), reason="Qwen3-0.6B required")
def test_builder_dspark_overlap_requires_device_metadata_attention() -> None:
    model = Qwen3(_QWEN3_06B, device="cpu")
    with pytest.raises(
        ValueError,
        match="DSpark overlap requires attention adapter with device metadata support",
    ):
        EngineBuilder(
            model=model,
            draft_model=_SmallDraftStub(),
            attention=TorchRefAttention(),
            enable_overlap=True,
        ).build()


@pytest.mark.skipif(not Path(_QWEN3_06B).is_dir(), reason="Qwen3-0.6B required")
def test_builder_draft_overlap_page_table_slack(monkeypatch) -> None:
    assert (56 + 2 * 8 - 1 + 16 - 1) // 16 == 5
    assert (56 + 8 - 1 + 16 - 1) // 16 == 4
    for enable_overlap, expected_pages in ((True, 5), (False, 4)):
        model = Qwen3(_QWEN3_06B, device="cpu")
        monkeypatch.setattr(model, "load_weights", lambda *args, **kwargs: None)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *args, **kwargs: 0)
        attention = _OverlapAttention() if enable_overlap else TorchRefAttention()
        engine = EngineBuilder(
            model=model,
            draft_model=_SmallDraftStub(),
            attention=attention,
            max_batch=2,
            max_seq_len=56,
            max_prefill_tokens=32,
            page_size=16,
            enable_overlap=enable_overlap,
        ).build()
        try:
            ex = engine.executor
            assert ex.kv_pool.max_pages_per_req == expected_pages
            assert ex.spec_runner.draft_kv_pool.max_pages_per_req == expected_pages
            assert tuple(ex.kv_pool.page_table_gpu.shape) == (2, expected_pages)
            assert tuple(ex.spec_runner.draft_kv_pool.page_table_gpu.shape) == (
                2,
                expected_pages,
            )
            assert ex.runtime_config.layout.max_page_updates == 2 * expected_pages
            assert ex._max_seq_len == 56
            ex.submit([1, 2, 3], max_new_tokens=53, temperature=0.0)
            with pytest.raises(ValueError, match="max_seq_len"):
                ex.submit([1, 2, 3], max_new_tokens=54, temperature=0.0)
        finally:
            engine.close()


@pytest.mark.skipif(not Path(_QWEN3_06B).is_dir(), reason="Qwen3-0.6B required")
def test_builder_loads_target_weights_kv_before_draft(monkeypatch) -> None:
    import finfer.builder as builder_module

    events: list[str] = []
    target_pools: list[KVPool] = []
    draft_pools: list[KVPool] = []
    model = Qwen3(_QWEN3_06B, device="cpu")
    monkeypatch.setattr(
        model, "load_weights", lambda *args, **kwargs: events.append("target_load")
    )

    class _LoggingDraft(_SmallDraftStub):
        def load_weights(self, *args, **kwargs) -> None:
            events.append("draft_load")

        def attach_shared_modules(self, *args, **kwargs) -> None:
            events.append("draft_attach")

    real_kvpool = builder_module.KVPool

    class _LoggingKVPool(real_kvpool):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            num_layers = kwargs.get("num_layers", args[0] if args else None)
            if num_layers == model.config.num_hidden_layers:
                events.append("target_kv")
                target_pools.append(self)
            else:
                events.append("draft_kv")
                draft_pools.append(self)

    monkeypatch.setattr(builder_module, "KVPool", _LoggingKVPool)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *args, **kwargs: 0)
    engine = EngineBuilder(
        model=model,
        draft_model=_LoggingDraft(),
        attention=TorchRefAttention(),
        max_batch=2,
        max_seq_len=64,
        max_prefill_tokens=32,
        page_size=16,
        enable_overlap=False,
    ).build()
    try:
        assert events == [
            "target_load",
            "target_kv",
            "draft_load",
            "draft_attach",
            "draft_kv",
        ]
        assert len(target_pools) == 1 and len(draft_pools) == 1
        ex = engine.executor
        assert ex.kv_pool is target_pools[0]
        assert ex.spec_runner.draft_kv_pool is draft_pools[0]
        assert ex.spec_runner.draft_kv_pool.page_table_gpu is ex.kv_pool.page_table_gpu
    finally:
        engine.close()


@pytest.mark.skipif(not Path(_QWEN3_06B).is_dir(), reason="Qwen3-0.6B required")
def test_builder_rejects_draft_missing_or_zero_num_hidden_layers() -> None:
    model = Qwen3(_QWEN3_06B, device="cpu")
    missing_cfg = _matching_draft_config()
    del missing_cfg.num_hidden_layers
    for bad_cfg in (missing_cfg, _matching_draft_config(num_hidden_layers=0)):
        bad_draft = _SmallDraftStub()
        bad_draft.config = bad_cfg
        with pytest.raises(ValueError, match="num_hidden_layers"):
            EngineBuilder(
                model=model,
                draft_model=bad_draft,
                attention=TorchRefAttention(),
            ).build()


@pytest.mark.skipif(not Path(_QWEN3_06B).is_dir(), reason="Qwen3-0.6B required")
def test_builder_rejects_multi_gpu_draft_model() -> None:
    model = Qwen3(_QWEN3_06B, device="cpu")
    with pytest.raises(ValueError, match="single-GPU|world_size"):
        EngineBuilder(
            model=model,
            draft_model=_SmallDraftStub(),
            parallel=TensorParallel(tp=2, rank=0),
            attention=TorchRefAttention(),
        ).build()


def test_builder_rejects_invalid_verify_mode_and_planner() -> None:
    base = dict(model=object(), attention=TorchRefAttention())
    with pytest.raises(ValueError, match="verify_mode"):
        EngineBuilder(**base, draft_verify_mode="bogus")
    with pytest.raises(ValueError, match="plan_batch_budget"):
        EngineBuilder(**base, draft_budget_planner=object())
    with pytest.raises(ValueError, match="plan_batch_budget"):
        EngineBuilder(
            **base,
            draft_model=_SmallDraftStub(),
            draft_budget_planner=object(),
        )
    with pytest.raises(ValueError, match="draft_model"):
        EngineBuilder(**base, draft_budget_planner=FixedBudgetPlanner(1))
    with pytest.raises(ValueError, match="draft_model"):
        EngineBuilder(**base, draft_verify_mode="cap-accept")
    # Defaults stay accepted without a draft model.
    default = EngineBuilder(**base)
    assert default.draft_budget_planner is None
    assert default.draft_verify_mode == "compact"


@pytest.mark.skipif(not Path(_QWEN3_06B).is_dir(), reason="Qwen3-0.6B required")
def test_builder_wires_dspark_budget_planner_and_verify_mode(monkeypatch) -> None:
    model = Qwen3(_QWEN3_06B, device="cpu")
    monkeypatch.setattr(model, "load_weights", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *args, **kwargs: 0)
    planner = FixedBudgetPlanner(4)
    engine = EngineBuilder(
        model=model,
        draft_model=_SmallDraftStub(),
        attention=TorchRefAttention(),
        max_batch=1,
        max_seq_len=64,
        max_prefill_tokens=32,
        page_size=16,
        enable_overlap=False,
        draft_budget_planner=planner,
        draft_verify_mode="cap-accept",
    ).build()
    try:
        runner = engine.executor.spec_runner
        assert runner.budget_planner is planner
        assert runner.verify_mode == "cap-accept"
    finally:
        engine.close()


def test_executor_spec_runner_requires_mixed_batch_false_and_device_metadata() -> None:
    dummy = object()
    base = dict(
        runtime_config=dummy,
        plan_ring=dummy,
        kv_pool=dummy,
        model=dummy,
        attention=dummy,
        kv_store=dummy,
        sampler=dummy,
        spec_runner=dummy,
    )
    with pytest.raises(
        ValueError,
        match="DSpark overlap requires attention adapter with device metadata support",
    ):
        Executor(**base, enable_overlap=True, enable_mixed_batch=False)
    with pytest.raises(
        ValueError,
        match="DSpark overlap requires attention adapter with device metadata support",
    ):
        Executor(**base, enable_overlap=True, enable_mixed_batch=True)


def test_executor_spec_sync_selects_device_path_only_with_attention_metadata() -> None:
    calls: list[tuple] = []

    class _Runner:
        target_layer_ids = (0,)
        verify_mode = "compact"

        def decode_step(self, plan_view, remaining, ignore_eos=None):
            calls.append(("decode_step", remaining, ignore_eos))
            return [TokenBlock(tokens=[7], stop=False)]

        def decode_step_device_sync(self, plan_view, remaining, ignore_eos=None):
            calls.append(("device_sync", remaining, ignore_eos))
            return [TokenBlock(tokens=[8], stop=False)]

    class _Attention:
        def prepare_verify_device(self, batch, max_q_len=8):
            pass

    class _FullKVStore:
        def prepare_verify_device(self, plan_view, kv_pool, context_lens_gpu, q_len=8):
            pass

    class _PackedKVStore:
        def prepare_verify_device_packed(
            self, plan_view, kv_pool, context_lens_gpu, verify_lens_gpu, total_rows
        ):
            pass

    class _BothKVStore(_FullKVStore, _PackedKVStore):
        pass

    rec = SimpleNamespace(max_new_tokens=5, token_ids=[1, 2], ignore_eos=True)
    plan = SimpleNamespace(is_prefill=False, step_id=3, num_requests=1, num_tokens=2)

    def run(attention, kv_store, *, mode: str = "compact", expect: str):
        calls.clear()
        runner = _Runner()
        runner.verify_mode = mode
        fake = SimpleNamespace(
            spec_runner=runner,
            attention=attention,
            kv_store=kv_store,
            _complete_decode_blocks=lambda step_id, blocks: (
                calls.append(("complete", step_id, blocks)) or []
            ),
        )
        assert Executor._execute_spec_sync(fake, plan, [rec], [2]) == []
        assert calls[0] == (expect, [3], [True])
        assert calls[1][0] == "complete" and calls[1][1] == 3

    run(None, None, expect="decode_step")
    run(_Attention(), None, expect="decode_step")
    run(_Attention(), _FullKVStore(), expect="decode_step")
    run(_Attention(), _PackedKVStore(), expect="device_sync")
    run(_Attention(), _BothKVStore(), expect="device_sync")
    run(_Attention(), _FullKVStore(), mode="cap-accept", expect="device_sync")
    run(_Attention(), _PackedKVStore(), mode="cap-accept", expect="decode_step")


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not Path(_TARGET_DIR).is_dir()
    or not Path(_DRAFT_DIR).is_dir(),
    reason="CUDA and Qwen3-4B target/draft checkpoints required",
)
def test_dspark_qwen3_4b_greedy_matches_non_speculative() -> None:
    prompt = [11, 22, 33, 44, 55, 66, 77, 88]

    def build(draft_model):
        kwargs = dict(
            model=Qwen3(_TARGET_DIR, device="cuda"),
            draft_model=draft_model,
            max_batch=1,
            max_seq_len=64,
            max_prefill_tokens=32,
            vram_budget_gb=5.5,
        )
        if draft_model is None:
            kwargs.update(
                enable_cuda_graph=False,
                enable_overlap=False,
                enable_mixed_batch=False,
            )
        else:
            # Phase 1 greedy gate: explicit non-overlap spec path (Phase 2 overlap
            # parity is covered by the dedicated overlap tests below).
            kwargs.update(enable_overlap=False, enable_mixed_batch=False)
        engine = EngineBuilder(**kwargs).build()
        return engine

    baseline_engine = build(None)
    rid, _, _ = baseline_engine.submit(
        prompt, max_new_tokens=8, temperature=0.0, top_k=1, ignore_eos=True
    )
    baseline_engine.run_until_done(overlap=False)
    baseline = baseline_engine.outputs(rid).token_ids
    baseline_engine.close()

    draft = DSparkDraftModel(_DRAFT_DIR)
    spec_engine = build(draft)
    ex = spec_engine.executor
    assert ex.runtime_config.decode_verify_width == 8
    assert ex.enable_overlap is False
    assert ex.enable_cuda_graph is True
    assert ex._spec_graph_buckets == (1,)
    assert ex.enable_mixed_batch is False
    assert ex.spec_runner.verify_width == 8
    _srid, sslot, sgen = spec_engine.submit(prompt, max_new_tokens=4, temperature=0.7)
    spec_engine.cancel(sslot, sgen)
    rid, _, _ = spec_engine.submit(
        prompt, max_new_tokens=8, temperature=0.0, top_k=1, ignore_eos=True
    )
    tokens, _observed, events = _drive_4b_engine(spec_engine, [rid], overlap=False)
    spec = tokens[0]
    spec_engine.close()
    _assert_tokens_match(0, spec, baseline, events, "greedy sync")
    _assert_margins_recorded(events, "greedy sync")


def _dspark_4b_engine(
    *,
    max_batch: int = 2,
    max_seq_len: int = 64,
    max_prefill_tokens: int = 32,
    draft_model: bool = True,
    draft_budget_planner=None,
    draft_verify_mode: str = "compact",
    enable_cuda_graph: bool | None = None,
):
    kwargs = dict(
        model=Qwen3(_TARGET_DIR, device="cuda"),
        max_batch=max_batch,
        max_seq_len=max_seq_len,
        max_prefill_tokens=max_prefill_tokens,
        vram_budget_gb=5.5,
    )
    if draft_model:
        kwargs.update(
            draft_model=DSparkDraftModel(_DRAFT_DIR),
            draft_budget_planner=draft_budget_planner,
            draft_verify_mode=draft_verify_mode,
        )
        if enable_cuda_graph is not None:
            kwargs["enable_cuda_graph"] = bool(enable_cuda_graph)
    else:
        kwargs.update(
            enable_cuda_graph=False,
            enable_overlap=False,
            enable_mixed_batch=False,
        )
    return EngineBuilder(**kwargs).build()


_DSPARK_4B_SKIP = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not Path(_TARGET_DIR).is_dir()
    or not Path(_DRAFT_DIR).is_dir(),
    reason="CUDA and Qwen3-4B target/draft checkpoints required",
)


@_DSPARK_4B_SKIP
def test_dspark_overlap_matches_sync_greedy() -> None:
    import gc

    prompts = [list(range(11, 67)), list(range(12, 67))]
    assert [len(p) for p in prompts] == [56, 55]

    sync_engine = _dspark_4b_engine()
    try:
        ex = sync_engine.executor
        assert ex.enable_overlap is True
        rids = [
            sync_engine.submit(
                p, max_new_tokens=8, temperature=0.0, top_k=1, ignore_eos=True
            )[0]
            for p in prompts
        ]
        sync_engine.run_until_done(overlap=False)
        sync_tokens = [sync_engine.outputs(r).token_ids for r in rids]
        assert all(len(tokens) == 8 for tokens in sync_tokens)
    finally:
        sync_engine.close()
        del sync_engine
        gc.collect()
        torch.cuda.empty_cache()

    overlap_engine = _dspark_4b_engine()
    try:
        ex = overlap_engine.executor
        assert ex.enable_overlap is True
        expected_pages = (64 + 2 * 8 - 1 + 16 - 1) // 16
        assert expected_pages == 5
        assert ex.kv_pool.max_pages_per_req == expected_pages
        assert ex.spec_runner.draft_kv_pool.max_pages_per_req == expected_pages
        assert tuple(ex.kv_pool.page_table_gpu.shape) == (2, expected_pages)
        rids = [
            overlap_engine.submit(
                p, max_new_tokens=8, temperature=0.0, top_k=1, ignore_eos=True
            )[0]
            for p in prompts
        ]
        overlap_engine.run_until_done(overlap=True)
        overlap_tokens = [overlap_engine.outputs(r).token_ids for r in rids]
        assert overlap_tokens == sync_tokens
        assert overlap_engine.live_requests() == 0
        assert overlap_engine.active_pages() == 0
        assert overlap_engine.free_pages() == overlap_engine.total_pages()
        assert ex.core.leaked_pages() == 0
        assert ex._pending_spec_decode is None
    finally:
        overlap_engine.close()
        del overlap_engine
        gc.collect()
        torch.cuda.empty_cache()


@_DSPARK_4B_SKIP
def test_dspark_overlap_cancel_drains_finishing_pending_spec_step() -> None:
    import gc

    engine = _dspark_4b_engine(max_batch=1, max_seq_len=32, max_prefill_tokens=32)
    try:
        ex = engine.executor
        prompt = list(range(11, 19))
        rid, slot, gen = engine.submit(
            prompt, max_new_tokens=2, temperature=0.0, top_k=1, ignore_eos=True
        )
        assert engine.step_overlap_with_outputs() is not None
        assert engine.step_overlap_with_outputs() == []
        assert ex._pending_spec_decode is not None
        # Draining the pending step emits the final token and finishes the request in Rust.
        engine.cancel(slot, gen)
        assert ex._pending_spec_decode is None
        out = engine.outputs(rid)
        assert len(out.token_ids) == 2
        assert out.finished is True
        assert engine.live_requests() == 0
        assert ex._active_by_slot == {}
        assert engine.active_pages() == 0
        assert engine.free_pages() == engine.total_pages()
        assert ex.core.leaked_pages() == 0
    finally:
        engine.close()
        del engine
        gc.collect()
        torch.cuda.empty_cache()


@_DSPARK_4B_SKIP
def test_dspark_overlap_exception_aborts_chain_and_recovers(monkeypatch) -> None:
    import gc

    engine = _dspark_4b_engine(max_batch=1, max_seq_len=32, max_prefill_tokens=32)
    try:
        ex = engine.executor
        prompt = list(range(11, 19))

        def submit_and_launch(max_new_tokens: int = 8) -> tuple[int, int, int]:
            rid, slot, gen = engine.submit(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                top_k=1,
                ignore_eos=True,
            )
            assert engine.step_overlap_with_outputs() is not None
            assert engine.step_overlap_with_outputs() == []
            assert ex._pending_spec_decode is not None
            return rid, slot, gen

        # Launch failure after N was deferred and N+1 was scheduled in Rust.
        rid, _slot, _gen = submit_and_launch()
        original_launch = ex.spec_runner.launch_decode_device
        launch_calls = {"n": 0}

        def fail_launch(*args, **kwargs):
            launch_calls["n"] += 1
            if launch_calls["n"] == 1:
                raise RuntimeError("simulated launch failure")
            return original_launch(*args, **kwargs)

        monkeypatch.setattr(ex.spec_runner, "launch_decode_device", fail_launch)
        with pytest.raises(RuntimeError, match="simulated launch failure"):
            engine.step_overlap_with_outputs()
        assert launch_calls["n"] == 1
        assert ex._pending_spec_decode is None
        assert engine.live_requests() == 0
        assert ex._active_by_slot == {}
        assert engine.active_pages() == 0
        assert engine.free_pages() == engine.total_pages()
        assert ex.core.leaked_pages() == 0
        assert engine.outputs(rid).cancelled is True
        assert engine.outputs(rid).finished is True

        # Subsequent request uses the freed slot and completes normally.
        rid_ok, _, _ = engine.submit(
            prompt, max_new_tokens=4, temperature=0.0, top_k=1, ignore_eos=True
        )
        engine.run_until_done(overlap=True)
        assert len(engine.outputs(rid_ok).token_ids) == 4
        assert engine.live_requests() == 0
        assert engine.active_pages() == 0
        assert ex.core.leaked_pages() == 0

        # Patch failure after N+1 was already launched and held as pending.
        rid_patch, _slot2, _gen2 = submit_and_launch()
        original_patch = ex._patch_decode_blocks
        patch_calls = {"n": 0}

        def fail_patch(*args, **kwargs):
            patch_calls["n"] += 1
            if patch_calls["n"] == 1:
                raise RuntimeError("simulated patch failure")
            return original_patch(*args, **kwargs)

        monkeypatch.setattr(ex, "_patch_decode_blocks", fail_patch)
        with pytest.raises(RuntimeError, match="simulated patch failure"):
            engine.step_overlap_with_outputs()
        assert patch_calls["n"] == 1
        assert ex._pending_spec_decode is None
        assert engine.live_requests() == 0
        assert ex._active_by_slot == {}
        assert engine.active_pages() == 0
        assert engine.free_pages() == engine.total_pages()
        assert ex.core.leaked_pages() == 0
        assert engine.outputs(rid_patch).cancelled is True
        assert engine.outputs(rid_patch).finished is True

        rid_ok2, _, _ = engine.submit(
            prompt, max_new_tokens=4, temperature=0.0, top_k=1, ignore_eos=True
        )
        engine.run_until_done(overlap=True)
        assert len(engine.outputs(rid_ok2).token_ids) == 4
        assert engine.live_requests() == 0
        assert engine.active_pages() == 0
        assert ex.core.leaked_pages() == 0
        assert ex._pending_spec_decode is None
    finally:
        engine.close()
        del engine
        gc.collect()
        torch.cuda.empty_cache()


@_DSPARK_4B_SKIP
def test_dspark_overlap_handles_short_finish_and_cancel() -> None:
    import gc

    prompts = [list(range(11, 19)), list(range(21, 29))]

    def build():
        return _dspark_4b_engine(max_batch=2, max_seq_len=32, max_prefill_tokens=32)

    sync_engine = build()
    try:
        rids = [
            sync_engine.submit(
                p, max_new_tokens=2, temperature=0.0, top_k=1, ignore_eos=True
            )[0]
            for p in prompts
        ]
        sync_engine.run_until_done(overlap=False)
        sync_tokens = [sync_engine.outputs(r).token_ids for r in rids]
        assert all(len(tokens) == 2 for tokens in sync_tokens)
    finally:
        sync_engine.close()
        del sync_engine
        gc.collect()
        torch.cuda.empty_cache()

    overlap_engine = build()
    try:
        ex = overlap_engine.executor
        rids = [
            overlap_engine.submit(
                p, max_new_tokens=2, temperature=0.0, top_k=1, ignore_eos=True
            )[0]
            for p in prompts
        ]
        overlap_engine.run_until_done(overlap=True)
        overlap_tokens = [overlap_engine.outputs(r).token_ids for r in rids]
        assert overlap_tokens == sync_tokens
        assert overlap_engine.live_requests() == 0
        assert overlap_engine.active_pages() == 0
        assert overlap_engine.free_pages() == overlap_engine.total_pages()
        assert ex.core.leaked_pages() == 0
        assert ex._pending_spec_decode is None

        # Cancel a request while its first overlap decode step is pending.
        rid, slot, gen = overlap_engine.submit(
            prompts[0], max_new_tokens=16, temperature=0.0, top_k=1, ignore_eos=True
        )
        prefill_out = overlap_engine.step_overlap_with_outputs()
        assert prefill_out is not None
        launched = overlap_engine.step_overlap_with_outputs()
        assert launched == []
        assert ex._pending_spec_decode is not None
        overlap_engine.cancel(slot, gen)
        assert ex._pending_spec_decode is None
        out = overlap_engine.outputs(rid)
        assert out.cancelled is True
        assert overlap_engine.live_requests() == 0
        assert overlap_engine.active_pages() == 0
        assert overlap_engine.free_pages() == overlap_engine.total_pages()
        assert ex.core.leaked_pages() == 0
    finally:
        overlap_engine.close()
        del overlap_engine
        gc.collect()
        torch.cuda.empty_cache()


def _drive_4b_engine(
    engine,
    rids: list[int],
    *,
    overlap: bool,
) -> tuple[list[list[int]], list[tuple[int, int, list[int]]], list[dict]]:
    ex = engine.executor
    runner = ex.spec_runner
    observed: list[tuple[int, int, list[int]]] = []
    events: list[dict] = []
    last_margins_obj = runner.last_verify_margins if runner is not None else None
    rid_to_idx = {int(r): i for i, r in enumerate(rids)}
    while engine.live_requests() > 0 or ex._pending_spec_decode is not None:
        res = (
            engine.step_overlap_with_outputs()
            if overlap
            else engine.step_with_outputs()
        )
        assert res is not None
        emitted: dict[int, list[int]] = {}
        for req_id, token_id, _finished in res:
            idx = rid_to_idx.get(int(req_id))
            if idx is not None:
                emitted.setdefault(idx, []).append(int(token_id))
        new_read = (
            runner is not None and runner.last_verify_margins is not last_margins_obj
        )
        if new_read:
            assert runner is not None
            last_margins_obj = runner.last_verify_margins
            observed.append(
                (
                    int(runner.last_total_verify_rows),
                    int(sum(runner.last_verify_lens)),
                    list(runner.last_verify_lens),
                )
            )
        if new_read or emitted:
            events.append(
                {
                    "emitted": emitted,
                    "new_read": new_read,
                    "margin_min": (
                        runner.last_verify_margin_min
                        if new_read and runner is not None
                        else None
                    ),
                    "margins": (
                        list(runner.last_verify_margins)
                        if new_read and runner is not None
                        else []
                    ),
                    "verify_lens": (
                        list(runner.last_verify_lens)
                        if new_read and runner is not None
                        else []
                    ),
                    "verify_rows": (
                        int(runner.last_total_verify_rows)
                        if new_read and runner is not None
                        else None
                    ),
                    "counts": (
                        list(runner.last_counts)
                        if new_read and runner is not None
                        else []
                    ),
                }
            )
    tokens = [list(engine.outputs(r).token_ids) for r in rids]
    assert engine.live_requests() == 0
    assert engine.active_pages() == 0
    assert engine.free_pages() == engine.total_pages()
    assert ex.core.leaked_pages() == 0
    assert ex._pending_spec_decode is None
    return tokens, observed, events


def _assert_tokens_match(
    req_index: int,
    actual: list[int],
    expected: list[int],
    events: list[dict],
    label: str,
) -> None:
    if actual == expected:
        return
    diff = next(
        (i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
        min(len(actual), len(expected)),
    )
    position = 0
    step_index = None
    step_event = None
    for i, ev in enumerate(events):
        seq = ev["emitted"].get(req_index, [])
        if position <= diff < position + len(seq):
            step_index = i
            step_event = ev
            break
        position += len(seq)
    mins = [
        ev["margin_min"]
        for ev in events
        if ev["new_read"] and ev["margin_min"] is not None
    ]
    actual_tok = actual[diff] if diff < len(actual) else None
    expected_tok = expected[diff] if diff < len(expected) else None
    pytest.fail(
        f"{label}: greedy mismatch for request {req_index} at token {diff}: "
        f"spec={actual_tok} non_spec={expected_tok}; "
        f"matched_step={step_index}; "
        f"step_min_margin="
        f"{None if step_event is None else step_event['margin_min']}; "
        f"step_margins="
        f"{[] if step_event is None else step_event['margins'][:32]}; "
        f"step_verify_lens="
        f"{[] if step_event is None else step_event['verify_lens']}; "
        f"step_counts="
        f"{[] if step_event is None else step_event['counts']}; "
        f"all_step_min_margins={mins}; "
        f"overall_min_margin={min(mins) if mins else None}"
    )


def _assert_margins_recorded(events: list[dict], label: str) -> float:
    read_events = [ev for ev in events if ev["new_read"]]
    assert read_events, f"{label}: no verify margin readback recorded"
    all_margins: list[float] = []
    for ev in read_events:
        assert ev["margin_min"] is not None
        assert ev["verify_rows"] is not None
        assert len(ev["margins"]) == int(ev["verify_rows"])
        for margin in ev["margins"]:
            assert margin >= 0.0
        assert float(ev["margin_min"]) == pytest.approx(min(ev["margins"]))
        all_margins.extend(float(m) for m in ev["margins"])
    assert all_margins
    return min(all_margins)


def _run_4b_baseline_batch(
    requests: list[tuple[list[int], int]],
    *,
    max_batch: int | None = None,
) -> list[list[int]]:
    import gc

    batch = max_batch if max_batch is not None else len(requests)
    engine = _dspark_4b_engine(draft_model=False, max_batch=batch)
    try:
        rids = [
            engine.submit(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                top_k=1,
                ignore_eos=True,
            )[0]
            for prompt, max_new_tokens in requests
        ]
        tokens, _, _ = _drive_4b_engine(engine, rids, overlap=False)
        return tokens
    finally:
        engine.close()
        del engine
        gc.collect()
        torch.cuda.empty_cache()


def _run_4b_baseline(
    prompt: list[int],
    max_new_tokens: int,
    *,
    max_batch: int = 1,
) -> list[int]:
    return _run_4b_baseline_batch([(prompt, max_new_tokens)], max_batch=max_batch)[0]


def _run_4b_spec_batch(
    requests: list[tuple[list[int], int]],
    *,
    overlap: bool,
    planner_budget: int | None = None,
    verify_mode: str = "compact",
    max_batch: int | None = None,
) -> tuple[list[list[int]], list[tuple[int, int, list[int]]], list[dict]]:
    import gc

    batch = max_batch if max_batch is not None else len(requests)
    planner = None if planner_budget is None else FixedBudgetPlanner(planner_budget)
    engine = _dspark_4b_engine(
        max_batch=batch,
        draft_budget_planner=planner,
        draft_verify_mode=verify_mode,
    )
    try:
        ex = engine.executor
        assert ex.spec_runner is not None
        rids = [
            engine.submit(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                top_k=1,
                ignore_eos=True,
            )[0]
            for prompt, max_new_tokens in requests
        ]
        return _drive_4b_engine(engine, rids, overlap=overlap)
    finally:
        engine.close()
        del engine
        gc.collect()
        torch.cuda.empty_cache()


def _run_4b_spec_request(
    prompt: list[int],
    max_new_tokens: int,
    *,
    overlap: bool,
    planner_budget: int | None = None,
    verify_mode: str = "compact",
    max_batch: int = 1,
) -> tuple[list[int], list[tuple[int, int, list[int]]], list[dict]]:
    tokens, observed, events = _run_4b_spec_batch(
        [(prompt, max_new_tokens)],
        overlap=overlap,
        planner_budget=planner_budget,
        verify_mode=verify_mode,
        max_batch=max_batch,
    )
    return tokens[0], observed, events


@_DSPARK_4B_SKIP
def test_dspark_compact_dynamic_budget_parity() -> None:
    # Non-tied greedy logits; verify row count changes attention Q-block scale.
    prompt = [785, 6722, 315, 9625, 374]
    max_new_tokens = 16
    baseline = _run_4b_baseline(prompt, max_new_tokens)
    sync_tokens, sync_metrics, sync_events = _run_4b_spec_request(
        prompt,
        max_new_tokens,
        overlap=False,
        planner_budget=4,
        verify_mode="compact",
    )
    overlap_tokens, overlap_metrics, overlap_events = _run_4b_spec_request(
        prompt,
        max_new_tokens,
        overlap=True,
        planner_budget=4,
        verify_mode="compact",
    )
    assert len(baseline) == max_new_tokens
    _assert_tokens_match(0, sync_tokens, baseline, sync_events, "compact sync")
    _assert_tokens_match(0, overlap_tokens, baseline, overlap_events, "compact overlap")
    _assert_margins_recorded(sync_events, "compact sync")
    _assert_margins_recorded(overlap_events, "compact overlap")
    assert sync_metrics and overlap_metrics
    for observed in sync_metrics + overlap_metrics:
        assert observed == (4, 4, [4])
    assert len(sync_metrics) >= 4
    assert len(overlap_metrics) >= 4


@_DSPARK_4B_SKIP
def test_dspark_compact_budget_one_parity() -> None:
    # Non-tied greedy logits; verify row count changes attention Q-block scale.
    prompt = [785, 6722, 315, 9625, 374]
    max_new_tokens = 8
    baseline = _run_4b_baseline(prompt, max_new_tokens)
    sync_tokens, sync_metrics, sync_events = _run_4b_spec_request(
        prompt,
        max_new_tokens,
        overlap=False,
        planner_budget=1,
        verify_mode="compact",
    )
    overlap_tokens, overlap_metrics, overlap_events = _run_4b_spec_request(
        prompt,
        max_new_tokens,
        overlap=True,
        planner_budget=1,
        verify_mode="compact",
    )
    assert len(baseline) == max_new_tokens
    _assert_tokens_match(0, sync_tokens, baseline, sync_events, "compact budget1 sync")
    _assert_tokens_match(
        0, overlap_tokens, baseline, overlap_events, "compact budget1 overlap"
    )
    _assert_margins_recorded(sync_events, "compact budget1 sync")
    _assert_margins_recorded(overlap_events, "compact budget1 overlap")
    assert sync_metrics and overlap_metrics
    for observed in sync_metrics + overlap_metrics:
        assert observed == (1, 1, [1])
    assert len(sync_metrics) >= max_new_tokens - 1
    assert len(overlap_metrics) >= max_new_tokens - 1


@_DSPARK_4B_SKIP
def test_dspark_cap_accept_dynamic_budget_parity() -> None:
    # Non-tied greedy logits; verify row count changes attention Q-block scale.
    prompt = [785, 6722, 315, 9625, 374]
    max_new_tokens = 16
    baseline = _run_4b_baseline(prompt, max_new_tokens)
    assert len(baseline) == max_new_tokens
    for budget in (4, 1):
        for overlap in (False, True):
            tokens, metrics, events = _run_4b_spec_request(
                prompt,
                max_new_tokens,
                overlap=overlap,
                planner_budget=budget,
                verify_mode="cap-accept",
            )
            label = f"cap-accept budget={budget} overlap={overlap}"
            _assert_tokens_match(0, tokens, baseline, events, label)
            _assert_margins_recorded(events, label)
            assert metrics
            # cap-accept allocates the budget but still computes full batch*W rows.
            for observed in metrics:
                assert observed == (8, budget, [budget])


@_DSPARK_4B_SKIP
def test_dspark_budget_planner_default_verify_all_parity() -> None:
    # Non-tied greedy logits; verify row count changes attention Q-block scale.
    prompt = [785, 6722, 315, 9625, 374]
    max_new_tokens = 8
    baseline = _run_4b_baseline(prompt, max_new_tokens)
    sync_tokens, sync_metrics, sync_events = _run_4b_spec_request(
        prompt, max_new_tokens, overlap=False
    )
    overlap_tokens, overlap_metrics, overlap_events = _run_4b_spec_request(
        prompt, max_new_tokens, overlap=True
    )
    _assert_tokens_match(0, sync_tokens, baseline, sync_events, "verify-all sync")
    _assert_tokens_match(
        0, overlap_tokens, baseline, overlap_events, "verify-all overlap"
    )
    _assert_margins_recorded(sync_events, "verify-all sync")
    _assert_margins_recorded(overlap_events, "verify-all overlap")
    assert sync_metrics and overlap_metrics
    for observed in sync_metrics + overlap_metrics:
        assert observed == (8, 8, [8])


@_DSPARK_4B_SKIP
def test_dspark_batch2_variable_verify_lens_parity() -> None:
    prompts = [
        [785, 6722, 315, 9625, 374],
        [42, 100, 999, 12345, 54321, 777],
    ]
    max_new_tokens = 10
    requests = [(p, max_new_tokens) for p in prompts]
    baseline = _run_4b_baseline_batch(requests, max_batch=2)
    assert all(len(tokens) == max_new_tokens for tokens in baseline)
    for verify_mode in ("compact", "cap-accept"):
        for overlap in (False, True):
            tokens, metrics, events = _run_4b_spec_batch(
                requests,
                overlap=overlap,
                planner_budget=3,
                verify_mode=verify_mode,
                max_batch=2,
            )
            label = f"batch2 {verify_mode} overlap={overlap}"
            for req_index, expected in enumerate(baseline):
                _assert_tokens_match(
                    req_index, tokens[req_index], expected, events, label
                )
            _assert_margins_recorded(events, label)
            assert metrics
            saw_variable = False
            for rows, total, lens in metrics:
                assert total == 3
                if verify_mode == "compact":
                    assert rows == 3
                else:
                    assert rows == 8 * len(lens)
                if len(lens) == 2:
                    assert sorted(lens) == [1, 2]
                    assert lens[0] != lens[1]
                    saw_variable = True
                else:
                    assert lens == [3]
            assert saw_variable, f"{label}: verify_lens never differed across batch2"


@_DSPARK_4B_SKIP
def test_dspark_dynamic_budget_length_truncation_parity() -> None:
    prompt = [785, 6722, 315, 9625, 374]
    max_new_tokens = 2
    baseline = _run_4b_baseline(prompt, max_new_tokens)
    assert len(baseline) == max_new_tokens
    for verify_mode in ("compact", "cap-accept"):
        for overlap in (False, True):
            tokens, metrics, events = _run_4b_spec_request(
                prompt,
                max_new_tokens,
                overlap=overlap,
                planner_budget=4,
                verify_mode=verify_mode,
            )
            label = f"trunc {verify_mode} overlap={overlap}"
            _assert_tokens_match(0, tokens, baseline, events, label)
            _assert_margins_recorded(events, label)
            assert metrics
            # Prefill consumes one token, leaving remaining=1 at the decode step;
            # a counts>1 read proves the block was truncated before draft-KV commit.
            assert any(
                ev["new_read"] and ev["counts"] and ev["counts"][0] > 1 for ev in events
            ), f"{label}: decode block was not length-truncated"


@_DSPARK_4B_SKIP
def test_dspark_overlap_history_lag() -> None:
    import gc

    # Non-tied greedy logits; verify row count changes attention Q-block scale.
    prompt = [785, 6722, 315, 9625, 374]
    planner = RecordingPlanner(4)
    engine = _dspark_4b_engine(max_batch=1, draft_budget_planner=planner)
    try:
        ex = engine.executor
        runner = ex.spec_runner
        assert runner is not None
        rid, slot, gen = engine.submit(
            prompt,
            max_new_tokens=24,
            temperature=0.0,
            top_k=1,
            ignore_eos=True,
        )
        # Prefill emits the first token and resets confidence history.
        assert engine.step_overlap_with_outputs() is not None
        assert ex._pending_spec_decode is None
        assert planner.calls == []
        assert (slot, gen) not in runner._confidence_history
        # Launch N from empty history.
        assert engine.step_overlap_with_outputs() == []
        assert ex._pending_spec_decode is not None
        assert planner.calls == [[None]]
        # Launch N+1 before reading N: its budget still sees no confidence.
        emitted_n = engine.step_overlap_with_outputs()
        assert emitted_n
        assert len(planner.calls) == 2
        assert planner.calls[-1] == [None]
        hist_n = runner._confidence_history[(slot, gen)]
        assert hist_n is not None and len(hist_n) == runner.verify_width - 1
        # Launch N+2 before reading N+1: budget sees N's history only.
        emitted_n1 = engine.step_overlap_with_outputs()
        assert emitted_n1
        assert len(planner.calls) >= 3
        assert planner.calls[2] == [hist_n]
        hist_n1 = runner._confidence_history[(slot, gen)]
        assert hist_n1 is not None
        assert hist_n1 != hist_n
        assert ex._pending_spec_decode is not None
        engine.run_until_done(overlap=True)
        assert runner.last_verify_margin_min is not None
        assert runner.last_verify_margin_min >= 0.0
        assert len(engine.outputs(rid).token_ids) == 24
        assert engine.live_requests() == 0
        assert engine.active_pages() == 0
        assert ex.core.leaked_pages() == 0
    finally:
        engine.close()
        del engine
        gc.collect()
        torch.cuda.empty_cache()


def test_sps_cost_table_and_planner(tmp_path) -> None:
    path = tmp_path / "sps.json"
    tbl = SpsCostTable(
        sample_batch_tokens=(1, 4, 8),
        sample_steps_per_sec=(40.0, 38.0, 34.0),
        max_batch_tokens=8,
    )
    tbl.to_json(path)
    loaded = SpsCostTable.from_json(path)
    assert loaded == tbl
    assert not loaded.is_flat
    assert loaded.lookup(1) == pytest.approx(40.0)
    assert loaded.lookup(6) == pytest.approx(36.0)

    flat = SpsCostTable(
        sample_batch_tokens=(1, 8),
        sample_steps_per_sec=(30.0, 30.0),
        max_batch_tokens=8,
    )
    assert flat.is_flat
    flat_planner = DSparkBudgetPlanner(gamma=7, sps_table=flat)
    assert flat_planner.plan_batch_budget([[0.5] * 7]) == 8

    # Steep SPS drop at row 4..8 should pick a smaller verify budget and snap to tiers.
    steep = SpsCostTable(
        sample_batch_tokens=(1, 2, 4, 8),
        sample_steps_per_sec=(100.0, 95.0, 50.0, 10.0),
        max_batch_tokens=8,
    )
    steep_planner = DSparkBudgetPlanner(gamma=7, sps_table=steep, tiers=(1, 2, 4, 6, 8))
    budget = steep_planner.plan_batch_budget([[0.99, 0.99, 0.99, 0.1, 0.1, 0.1, 0.1]])
    assert budget in {1, 2, 4, 6, 8}
    assert budget < 8


def test_dspark_overlap_truncates_uncommitted_draft_kv() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eos_id = 9
    width = 4
    gamma = width - 1

    class _MockDraft:
        verify_width = width
        target_layer_ids = (0,)
        config = SimpleNamespace(gamma=gamma)

        def forward_block_hidden_device(
            self, anchors, ctx, req, pt, dpool, stopped=None
        ):
            return torch.zeros(
                (int(anchors.shape[0]), gamma, 4), dtype=torch.bfloat16, device=device
            )

        def compute_base_logits(self, hidden):
            return torch.zeros(
                (int(hidden.shape[0]), gamma, 16), dtype=torch.bfloat16, device=device
            )

        def sample_markov_greedy(self, anchors, base_logits):
            bs = int(anchors.shape[0])
            return torch.tensor([[5, eos_id, 6]] * bs, dtype=torch.long, device=device)

        def write_context_kv_device(self, aux, ctx, cnt, req, pt, dpool):
            dpool._writes.append((ctx.tolist(), cnt.tolist(), req.tolist()))

    class _MockTarget:
        def forward_step_with_hidden(
            self,
            plan,
            tpool,
            attn,
            kvs,
            layer_ids,
            *,
            input_ids,
            return_all_logits=True,
        ):
            n = int(input_ids.shape[0])
            logits = torch.full((n, 16), -10.0, dtype=torch.bfloat16, device=device)
            expected_tokens = [5, eos_id, 6, 7]
            for i in range(n):
                logits[i, expected_tokens[i % width]] = 10.0
            aux = torch.ones((n, 4), dtype=torch.bfloat16, device=device)
            return logits, aux

    class _MockPool:
        def __init__(self) -> None:
            self.max_batch = 2
            self.device = device
            self.page_table_gpu = torch.zeros((2, 4), dtype=torch.int32, device=device)
            self._writes: list[tuple[list[int], list[int], list[int]]] = []

    class _MockKVStore:
        def prepare_verify_device(self, plan, pool, ctx, q_len=width):
            pass

    class _MockAttn:
        def prepare_verify_device(self, batch, max_q_len=width):
            pass

    draft = _MockDraft()
    dpool = _MockPool()
    runner = DSparkRunner(
        target_model=_MockTarget(),
        draft_model=draft,
        target_kv_pool=_MockPool(),
        draft_kv_pool=dpool,
        target_attention=_MockAttn(),
        target_kv_store=_MockKVStore(),
        eos_token_ids=frozenset({eos_id}),
    )

    plan = SimpleNamespace(
        step_id=1,
        num_requests=1,
        num_tokens=width,
        req_slots=torch.tensor([0], dtype=torch.int64),
        req_generations=torch.tensor([0], dtype=torch.int64),
        req_ids=torch.tensor([1], dtype=torch.int64),
        seq_lens=torch.tensor([10 + width], dtype=torch.int64),
        token_ids=torch.tensor([3, 0, 0, 0], dtype=torch.int64),
    )

    # Case 1: EOS at index 1 inside block -> eff_counts must be 2 (not raw 4).
    runner.configure_slot_limits([0], [50], [False], reset_stopped=True)
    runner.launch_decode_device(plan, initial_state=True, buf_idx=0)
    assert dpool._writes[-1] == ([10], [2], [0])
    assert int(runner.device_state.stopped[0].item()) == 1
    assert int(runner.device_state.context_len[0].item()) == 12

    # Overlapped N+1 after stop: eff_counts must be 0, zero KV advancement.
    runner.launch_decode_device(plan, initial_state=False, buf_idx=1)
    assert dpool._writes[-1] == ([12], [0], [0])
    assert int(runner.device_state.context_len[0].item()) == 12

    # Case 2: max_committed_len mid-block truncation (ignore_eos=True, rem=2).
    runner.configure_slot_limits([0], [12], [True], reset_stopped=True)
    runner.launch_decode_device(plan, initial_state=True, buf_idx=0)
    assert dpool._writes[-1] == ([10], [2], [0])
    assert int(runner.device_state.stopped[0].item()) == 1
    assert int(runner.device_state.context_len[0].item()) == 12


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dspark_stochastic_sampling_unbiased_and_deterministic() -> None:
    vocab = 8
    trials = 4000
    device = torch.device("cuda")
    draft_logits = (
        torch.linspace(-0.5, 1.0, vocab, device=device, dtype=torch.float32)[None, :]
        .expand(trials, vocab)
        .contiguous()
    )
    target_logits_row = torch.tensor(
        [2.0, 1.2, 0.4, -0.3, 1.6, -1.1, 0.8, 0.1], device=device, dtype=torch.float32
    )
    target_logits = (
        target_logits_row[None, None, :].expand(trials, 2, vocab).contiguous()
    )

    for temp, tk, tp in (
        (0.8, -1, 1.0),
        (0.8, 3, 1.0),
        (0.8, -1, 0.7),
    ):
        temps = torch.full((trials,), temp, dtype=torch.float32, device=device)
        tks = torch.full((trials,), tk, dtype=torch.int32, device=device)
        tps = torch.full((trials,), tp, dtype=torch.float32, device=device)
        q_probs = logits_to_probs(draft_logits, temps, tks, tps)
        p_probs = logits_to_probs(
            target_logits_row[None, :],
            torch.tensor([temp], dtype=torch.float32, device=device),
            torch.tensor([tk], dtype=torch.int32, device=device),
            torch.tensor([tp], dtype=torch.float32, device=device),
        )[0].cpu()

        import flashinfer

        seeds = torch.full((trials,), 4242, dtype=torch.int64, device=device)
        offsets = torch.arange(trials, dtype=torch.int64, device=device)
        draft_toks = flashinfer.sampling.sampling_from_probs(
            q_probs, deterministic=True, seed=seeds, offset=offsets
        ).to(torch.long)[:, None]
        toks, _cnts = stochastic_accept_tokens_gpu(
            draft_toks,
            q_probs[:, None, :],
            target_logits,
            temperatures=temps,
            top_ks=tks,
            top_ps=tps,
            seeds=seeds,
            offsets=offsets,
            verify_lens=torch.full((trials,), 2, dtype=torch.int32, device=device),
        )
        # Verify exact fixed-seed determinism.
        toks2, _ = stochastic_accept_tokens_gpu(
            draft_toks,
            q_probs[:, None, :],
            target_logits,
            temperatures=temps,
            top_ks=tks,
            top_ps=tps,
            seeds=seeds,
            offsets=offsets,
            verify_lens=torch.full((trials,), 2, dtype=torch.int32, device=device),
        )
        assert torch.equal(toks, toks2)
        first_toks = toks[:, 0].cpu()
        emp = torch.bincount(first_toks, minlength=vocab).float() / float(trials)
        tvd = 0.5 * float((emp - p_probs).abs().sum().item())
        assert tvd < 0.035, (
            f"TVD={tvd:.4f} too large for temp={temp}, top_k={tk}, top_p={tp}"
        )

    # Verify packed stochastic matches full-width when verify_len=1 (only bonus token).
    qo = torch.arange(trials + 1, dtype=torch.int32, device=device)
    vl = torch.ones((trials,), dtype=torch.int32, device=device)
    temps = torch.full((trials,), 0.8, dtype=torch.float32, device=device)
    tks = torch.full((trials,), 4, dtype=torch.int32, device=device)
    tps = torch.full((trials,), 0.9, dtype=torch.float32, device=device)
    seeds = torch.full((trials,), 77, dtype=torch.int64, device=device)
    offsets = torch.arange(trials, dtype=torch.int64, device=device)
    q_dummy = torch.full(
        (trials, 1, vocab), 1.0 / vocab, dtype=torch.float32, device=device
    )
    d_dummy = torch.zeros((trials, 1), dtype=torch.long, device=device)
    ptoks, pcnts = stochastic_accept_tokens_packed_gpu(
        d_dummy,
        q_dummy,
        target_logits[:, 0, :].contiguous(),
        qo,
        vl,
        temperatures=temps,
        top_ks=tks,
        top_ps=tps,
        seeds=seeds,
        offsets=offsets,
    )
    assert torch.all(pcnts == 1)
    assert int(ptoks.shape[1]) == 2


@_DSPARK_4B_SKIP
def test_dspark_qwen3_4b_cuda_graph_and_stochastic_e2e() -> None:
    import gc

    prompt = [785, 6722, 315, 9625, 374]
    max_new_tokens = 24
    eager_tokens, _, eager_events = _run_4b_spec_request(
        prompt, max_new_tokens, overlap=False, planner_budget=None
    )
    # _run_4b_spec_request uses graphs by default; explicitly compare graph=False vs graph=True.
    eng_eager = _dspark_4b_engine(max_batch=1, enable_cuda_graph=False)
    try:
        assert eng_eager.executor.enable_cuda_graph is False
        rid, _, _ = eng_eager.submit(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=1,
            ignore_eos=True,
        )
        t_eager, _, _ = _drive_4b_engine(eng_eager, [rid], overlap=False)
    finally:
        eng_eager.close()
        del eng_eager
        gc.collect()
        torch.cuda.empty_cache()

    eng_graph = _dspark_4b_engine(max_batch=2, enable_cuda_graph=True)
    try:
        ex = eng_graph.executor
        assert ex.enable_cuda_graph is True
        assert 1 in ex._spec_graph_buckets and 2 in ex._spec_graph_buckets
        assert torch.cuda.memory_allocated() <= 5.5 * (1024**3)
        rid_sync, _, _ = eng_graph.submit(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=1,
            ignore_eos=True,
        )
        t_sync, _, _ = _drive_4b_engine(eng_graph, [rid_sync], overlap=False)
        rid_ov, _, _ = eng_graph.submit(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=1,
            ignore_eos=True,
        )
        t_ov, _, _ = _drive_4b_engine(eng_graph, [rid_ov], overlap=True)
        assert t_sync[0] == t_eager[0] == eager_tokens
        assert t_ov[0] == t_eager[0]

        # Stochastic deterministic reproducibility: sync == overlap for same seed.
        rid_st1, _, _ = eng_graph.submit(
            prompt,
            max_new_tokens=16,
            temperature=0.8,
            top_k=20,
            top_p=0.95,
            seed=1234,
            ignore_eos=True,
        )
        st_sync, _, _ = _drive_4b_engine(eng_graph, [rid_st1], overlap=False)
        rid_st2, _, _ = eng_graph.submit(
            prompt,
            max_new_tokens=16,
            temperature=0.8,
            top_k=20,
            top_p=0.95,
            seed=1234,
            ignore_eos=True,
        )
        st_ov, _, _ = _drive_4b_engine(eng_graph, [rid_st2], overlap=True)
        assert st_sync[0] == st_ov[0]

        rid_st3, _, _ = eng_graph.submit(
            prompt,
            max_new_tokens=16,
            temperature=0.8,
            top_k=20,
            top_p=0.95,
            seed=5678,
            ignore_eos=True,
        )
        st_diff, _, _ = _drive_4b_engine(eng_graph, [rid_st3], overlap=True)
        assert st_diff[0] != st_sync[0]

        # Mixed greedy + stochastic batch=2 in overlap mode.
        rm1, _, _ = eng_graph.submit(
            prompt, max_new_tokens=12, temperature=0.0, top_k=1, ignore_eos=True
        )
        rm2, _, _ = eng_graph.submit(
            prompt,
            max_new_tokens=12,
            temperature=0.8,
            top_k=20,
            top_p=0.95,
            seed=99,
            ignore_eos=True,
        )
        mixed_out, _, _ = _drive_4b_engine(eng_graph, [rm1, rm2], overlap=True)
        assert len(mixed_out[0]) == 12 and len(mixed_out[1]) == 12
        assert eng_graph.live_requests() == 0
        assert eng_graph.active_pages() == 0
        assert ex.core.leaked_pages() == 0
    finally:
        eng_graph.close()
        del eng_graph
        gc.collect()
        torch.cuda.empty_cache()


@_DSPARK_4B_SKIP
def test_dspark_qwen3_4b_persistent_while_switch_graph_e2e() -> None:
    import gc

    prompt = [785, 6722, 315, 9625, 374]
    max_new_tokens = 24

    eng_flat = _dspark_4b_engine(max_batch=1, max_seq_len=128, enable_cuda_graph=True)
    try:
        ex = eng_flat.executor
        assert 1 in ex.spec_runner._persistent_graphs
        assert torch.cuda.max_memory_allocated() <= 5.5 * (1024**3)

        rid_ref, _, _ = eng_flat.submit(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=1,
            ignore_eos=True,
        )
        eng_flat.run_until_done(overlap=False)
        ref_tokens = list(eng_flat.outputs(rid_ref).token_ids)
        assert len(ref_tokens) == max_new_tokens

        for burst in (1, 4, 8):
            rid_b, _, _ = eng_flat.submit(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                top_k=1,
                ignore_eos=True,
            )
            streamed: list[tuple[int, dict]] = []
            while eng_flat.live_requests() > 0:
                eng_flat.step_persistent_with_outputs(
                    burst_steps=burst,
                    on_step_tokens=lambda idx, info, log=streamed: log.append(
                        (idx, info)
                    ),
                )
            out_b = list(eng_flat.outputs(rid_b).token_ids)
            assert out_b == ref_tokens
            if burst >= 4:
                assert len(streamed) >= 2
            assert eng_flat.active_pages() == 0
            assert ex.core.leaked_pages() == 0

        # Non-block-aligned max_new_tokens termination across WHILE burst.
        rid_short, _, _ = eng_flat.submit(
            prompt, max_new_tokens=9, temperature=0.0, top_k=1, ignore_eos=True
        )
        eng_flat.run_until_done(persistent_burst_steps=8)
        assert list(eng_flat.outputs(rid_short).token_ids) == ref_tokens[:9]
        assert eng_flat.active_pages() == 0
        assert ex.core.leaked_pages() == 0
    finally:
        eng_flat.close()
        del eng_flat
        gc.collect()
        torch.cuda.empty_cache()

    sps = SpsCostTable(
        sample_batch_tokens=(1, 2, 4, 6, 8),
        sample_steps_per_sec=(39.638, 39.299, 39.027, 39.261, 32.887),
        max_batch_tokens=8,
    )
    planner = DSparkBudgetPlanner(gamma=7, sps_table=sps, tiers=(2, 4, 6, 8))
    eng_dyn = _dspark_4b_engine(
        max_batch=1,
        max_seq_len=128,
        enable_cuda_graph=True,
        draft_budget_planner=planner,
    )
    try:
        ex_dyn = eng_dyn.executor
        assert 1 in ex_dyn.spec_runner._persistent_graphs
        assert torch.cuda.max_memory_allocated() <= 5.5 * (1024**3)
        rid_dyn, _, _ = eng_dyn.submit(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=1,
            ignore_eos=True,
        )
        seen_rows: list[int] = []
        while eng_dyn.live_requests() > 0:
            eng_dyn.step_persistent_with_outputs(
                burst_steps=8,
                on_step_tokens=lambda _idx, info, log=seen_rows: log.append(
                    int(info["verify_rows"])
                ),
            )
        assert list(eng_dyn.outputs(rid_dyn).token_ids) == ref_tokens
        assert seen_rows and all(r in (2, 4, 6, 8) for r in seen_rows)
        assert eng_dyn.active_pages() == 0
        assert ex_dyn.core.leaked_pages() == 0
    finally:
        eng_dyn.close()
        del eng_dyn
        gc.collect()
        torch.cuda.empty_cache()


@_DSPARK_4B_SKIP
def test_dspark_qwen3_4b_mixed_batch_parity_e2e() -> None:
    import gc

    p1 = [785, 6722, 315, 9625, 374]
    p2 = [785, 1695, 315, 279, 1495, 374]

    # Standalone greedy references.
    refs: list[list[int]] = []
    eng_ref = _dspark_4b_engine(max_batch=1, max_seq_len=128, enable_cuda_graph=True)
    try:
        for p in (p1, p2):
            rid, _, _ = eng_ref.submit(
                p, max_new_tokens=16, temperature=0.0, top_k=1, ignore_eos=True
            )
            eng_ref.run_until_done(overlap=False)
            refs.append(list(eng_ref.outputs(rid).token_ids))
    finally:
        eng_ref.close()
        del eng_ref
        gc.collect()
        torch.cuda.empty_cache()

    eng_mix = EngineBuilder(
        model=Qwen3(_TARGET_DIR, device="cuda"),
        draft_model=DSparkDraftModel(_DRAFT_DIR),
        max_batch=2,
        max_seq_len=128,
        max_prefill_tokens=64,
        vram_budget_gb=5.5,
        enable_cuda_graph=True,
        cuda_graph_buckets=(1, 2),
        enable_mixed_batch=True,
        prefill_graph_buckets=(7, 16),
        spec_burst_steps=4,
    ).build()
    try:
        ex = eng_mix.executor
        assert ex.enable_mixed_batch is True
        replay_modes = []
        replay = ex.model.forward_step_prefill_graph

        def record(graph, plan, *args):
            replay_modes.append(plan.is_decode)
            return replay(graph, plan, *args)

        ex.model.forward_step_prefill_graph = record
        seen_mixed = False
        orig_view = ex.plan_ring.view

        def _spy_view(slot_idx: int, hdr):
            nonlocal seen_mixed
            pv = orig_view(slot_idx, hdr)
            if pv.is_prefill and pv.is_decode:
                seen_mixed = True
            return pv

        ex.plan_ring.view = _spy_view

        r1, _, _ = eng_mix.submit(
            p1, max_new_tokens=16, temperature=0.0, top_k=1, ignore_eos=True
        )
        # Step 1: prefill r1 (emits token 0).
        eng_mix.step_persistent_with_outputs(burst_steps=4)
        # Run 1 burst so r1 advances mid-decode, wait — trigger burst=1 then inject r2.
        eng_mix.step_persistent_with_outputs(burst_steps=1)
        assert not eng_mix.outputs(r1).finished

        # Submit r2 while r1 is decoding -> forces StepMode::Mixed.
        r2, _, _ = eng_mix.submit(
            p2, max_new_tokens=16, temperature=0.0, top_k=1, ignore_eos=True
        )
        while eng_mix.live_requests() > 0:
            eng_mix.step_persistent_with_outputs(burst_steps=4)

        assert seen_mixed is True
        assert replay_modes == [False, True]
        assert list(eng_mix.outputs(r1).token_ids) == refs[0]
        assert list(eng_mix.outputs(r2).token_ids) == refs[1]
        assert eng_mix.active_pages() == 0
        assert ex.core.leaked_pages() == 0
    finally:
        eng_mix.close()
        del eng_mix
        gc.collect()
        torch.cuda.empty_cache()


def test_dspark_write_context_kv_last_only_updates_only_last_position(
    tmp_path: Path,
) -> None:
    device = torch.device("cpu")
    draft = _tiny_draft_with_shared(tmp_path / "dspark", device=device)
    pool_all = _tiny_kv_pool(device=device, dtype=torch.float32, head_dim=8)
    pool_last = _tiny_kv_pool(device=device, dtype=torch.float32, head_dim=8)
    pool_packed_last = _tiny_kv_pool(device=device, dtype=torch.float32, head_dim=8)

    g = torch.Generator().manual_seed(91)
    sentinel = torch.randn(pool_all.kv_cache.shape, generator=g, dtype=torch.float32)
    pool_all.kv_cache.copy_(sentinel)
    pool_last.kv_cache.copy_(sentinel)
    pool_packed_last.kv_cache.copy_(sentinel)

    width = 4
    verify_lens = [4, 2]
    qo = [0, 4, 6]
    packed_aux = torch.randn(sum(verify_lens), 32, generator=g, dtype=torch.float32)
    full_aux = torch.randn(2 * width, 32, generator=g, dtype=torch.float32)
    for i, vl in enumerate(verify_lens):
        for col in range(vl):
            full_aux[i * width + col].copy_(packed_aux[qo[i] + col])

    ctx = torch.tensor([1, 2], dtype=torch.long)
    cnt = torch.tensor([3, 0], dtype=torch.int32)
    slots = torch.tensor([0, 1], dtype=torch.long)
    qo_indptr = torch.tensor(qo, dtype=torch.int32)

    draft.write_context_kv_device(
        full_aux, ctx, cnt, slots, pool_all.page_table_gpu, pool_all, last_only=False
    )
    draft.write_context_kv_device(
        full_aux, ctx, cnt, slots, pool_last.page_table_gpu, pool_last, last_only=True
    )
    draft.write_context_kv_device_packed(
        packed_aux,
        qo_indptr,
        ctx,
        cnt,
        slots,
        pool_packed_last.page_table_gpu,
        pool_packed_last,
        width=width,
        last_only=True,
    )

    ps = int(pool_all.page_size)
    # Req 0 positions 1, 2 untouched in last_only; position 3 (ctx=1 + cnt=3 - 1) matches pool_all.
    for pos in (1, 2):
        page = int(pool_all.page_table_gpu[0, pos // ps].item())
        off = pos % ps
        assert not torch.allclose(
            pool_all.kv_cache[:, page, :, off], sentinel[:, page, :, off]
        )
        assert torch.equal(
            pool_last.kv_cache[:, page, :, off], sentinel[:, page, :, off]
        )
        assert torch.equal(
            pool_packed_last.kv_cache[:, page, :, off], sentinel[:, page, :, off]
        )

    last_pos = 3
    p_last = int(pool_all.page_table_gpu[0, last_pos // ps].item())
    o_last = last_pos % ps
    assert torch.allclose(
        pool_last.kv_cache[:, p_last, :, o_last],
        pool_all.kv_cache[:, p_last, :, o_last],
        atol=1e-4,
        rtol=1e-4,
    )
    assert torch.allclose(
        pool_packed_last.kv_cache[:, p_last, :, o_last],
        pool_all.kv_cache[:, p_last, :, o_last],
        atol=1e-4,
        rtol=1e-4,
    )
    # Req 1 had cnt=0 (no-op on live pages; scratch page absorbs masked writes).
    for pos in range(2, 6):
        page = int(pool_all.page_table_gpu[1, pos // ps].item())
        off = pos % ps
        assert torch.equal(
            pool_last.kv_cache[:, page, :, off], sentinel[:, page, :, off]
        )
        assert torch.equal(
            pool_packed_last.kv_cache[:, page, :, off], sentinel[:, page, :, off]
        )


# @_DSPARK_4B_SKIP
# def test_dspark_qwen3_4b_draft_kv_update_last_parity() -> None:
#     import gc

#     prompt = [785, 6722, 315, 9625, 374]
#     max_new_tokens = 24

#     outs: dict[str, list[int]] = {}
#     for mode in ("all", "last"):
#         eng = EngineBuilder(
#             model=Qwen3(_TARGET_DIR, device="cuda"),
#             draft_model=DSparkDraftModel(_DRAFT_DIR),
#             max_batch=1,
#             max_seq_len=128,
#             max_prefill_tokens=64,
#             vram_budget_gb=5.5,
#             enable_cuda_graph=True,
#             cuda_graph_buckets=(1,),
#             draft_kv_update=mode,
#             spec_burst_steps=8,
#         ).build()
#         try:
#             assert eng.executor.spec_runner.draft_kv_update == mode
#             rid, _, _ = eng.submit(
#                 prompt,
#                 max_new_tokens=max_new_tokens,
#                 temperature=0.0,
#                 top_k=1,
#                 ignore_eos=True,
#             )
#             eng.run_until_done(persistent_burst_steps=8)
#             outs[mode] = list(eng.outputs(rid).token_ids)
#             assert eng.active_pages() == 0
#             assert eng.executor.core.leaked_pages() == 0
#         finally:
#             eng.close()
#             del eng
#             gc.collect()
#             torch.cuda.empty_cache()

#     assert outs["last"] == outs["all"]
