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

from finfer import DSparkConfig, DSparkDraftModel, EngineBuilder, Qwen3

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


@pytest.mark.skipif(not Path(_DSPARK_4B).is_dir(), reason="Qwen3-4B DSpark checkpoint missing")
def test_dspark_real_config() -> None:
    cfg = DSparkConfig.from_json(Path(_DSPARK_4B) / "config.json")
    assert cfg.gamma == 7
    assert cfg.verify_width == 8
    assert cfg.target_layer_ids == (1, 9, 17, 25, 33)
    assert cfg.markov_rank == 256
    assert cfg.mask_token_id == 151669
