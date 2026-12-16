from __future__ import annotations

from pathlib import Path
import sys

_PYTHON_ROOT = str(Path(__file__).resolve().parents[1] / "python")
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

import pytest
import torch
import torch.nn.functional as F

from finfer import EngineBuilder, Qwen3

_QWEN3_06B = "/home/lzy/models/Qwen3-0.6B"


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
