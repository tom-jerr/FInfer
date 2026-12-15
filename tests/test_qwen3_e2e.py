from __future__ import annotations

import gc
import math
from pathlib import Path
import sys

_PYTHON_ROOT = str(Path(__file__).resolve().parents[1] / "python")
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

import pytest
import torch
import torch.nn.functional as F

from finfer import (
    EngineBuilder,
    FlashInferAttention,
    Qwen3,
    SingleGPU,
    TorchRefAttention,
)
from finfer.specs import StepMode

_MODEL_DIR = "/home/lzy/models/Qwen3-0.6B"
_PAGE_SIZE = 16
_MAX_NEW_TOKENS = 64


@pytest.mark.skipif(
    not torch.cuda.is_available() or not Path(_MODEL_DIR).is_dir(),
    reason="CUDA and local Qwen3-0.6B required",
)
def test_breakable_prefill_graph_and_colocated_decode(monkeypatch) -> None:
    def build(buckets):
        return EngineBuilder(
            model=Qwen3(_MODEL_DIR, device="cuda"),
            max_batch=2,
            max_seq_len=112,
            max_prefill_tokens=32,
            prefill_graph_buckets=buckets,
        ).build()

    engine = build((16, 32))
    ex = engine.executor
    modes = []
    q_lens = []
    cap = []
    run_graph = ex.model.forward_step_prefill_graph

    def record_graph(graph, plan, *args):
        modes.append(plan.step_mode)
        q_lens.append(plan.q_lens.tolist())
        cap.append(graph.input_ids.numel())
        return run_graph(graph, plan, *args)

    a, b = list(range(10, 26)), list(range(120, 152))

    def run(engine):
        first, _, _ = engine.submit(a, max_new_tokens=5, ignore_eos=True)
        assert [row[0] for row in engine.step_overlap_with_outputs()] == [first]
        assert engine.step_overlap_with_outputs() == []
        second, _, _ = engine.submit(b, max_new_tokens=3, ignore_eos=True)
        assert [row[0] for row in engine.step_overlap_with_outputs()] == [first]
        assert [row[0] for row in engine.step_overlap_with_outputs()] == [first]
        assert [row[0] for row in engine.step_overlap_with_outputs()] == [first, second]
        while engine.step_overlap_with_outputs() is not None:
            pass
        return [engine.outputs(rid).token_ids for rid in (first, second)]

    with monkeypatch.context() as patch:
        patch.setattr(ex.model, "forward_step_prefill_graph", record_graph)
        captured = run(engine)
        assert modes == [StepMode.PREFILL, StepMode.MIXED, StepMode.MIXED]
        assert q_lens == [[16], [1, 31], [1, 1]]
        assert cap == [16, 32, 16]
    long_prompt = list(range(800, 847))
    captured_logits = engine.forward_first_logits(long_prompt).float().cpu()
    del run_graph, ex, engine
    _clear_cuda()
    eager = build(())
    assert run(eager) == captured
    eager_logits = eager.forward_first_logits(long_prompt).float().cpu()
    assert _cosine_similarity(captured_logits, eager_logits) >= 0.999


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item())


def _committed_len(prompt_ids: list[int], emitted_ids: list[int]) -> int:
    # Rust scheduler/cache only reserves KV slots up to committed_len; the newest sampled token
    # is reserved on the subsequent decode step.
    return len(prompt_ids) + max(len(emitted_ids) - 1, 0)


def _committed_pages(prompt_ids: list[int], emitted_ids: list[int], page_size: int) -> int:
    return math.ceil(_committed_len(prompt_ids, emitted_ids) / page_size)


def _encode_chat(tokenizer: object, messages: list[dict[str, str]]) -> tuple[str, list[int]]:
    rendered = tokenizer.apply_chat_template(  # type: ignore[attr-defined]
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = [int(t) for t in tokenizer.encode(rendered, add_special_tokens=False)]  # type: ignore[attr-defined]
    return str(rendered), ids


@pytest.fixture(scope="module")
def hf_reference() -> dict[str, object]:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Qwen3-0.6B RTX 4060 E2E tests")
    if not Path(_MODEL_DIR).is_dir():
        pytest.skip(f"Qwen3-0.6B model directory not found at {_MODEL_DIR}")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(_MODEL_DIR)

    short_text, short_ids = _encode_chat(
        tokenizer,
        [
            {
                "role": "user",
                "content": "List the numbers from 1 to 20 separated by commas, with no extra commentary.",
            }
        ],
    )
    _, long_ids = _encode_chat(
        tokenizer,
        [
            {
                "role": "user",
                "content": (
                    "Write a clear, numbered step-by-step explanation of how binary search works on a sorted integer array. "
                    "Include: (1) the exact loop invariants for left and right bounds, "
                    "(2) how to compute the midpoint without integer overflow, "
                    "(3) the termination condition, (4) the O(log n) time complexity derivation, and "
                    "(5) a small concrete traced example with target 7 in [1, 3, 5, 7, 9, 11]."
                ),
            }
        ],
    )
    assert len(long_ids) > 80, f"expected long prompt > 80 tokens, got {len(long_ids)}"

    sys_prompt = (
        "You are a deterministic numeric sequence generator and code formatting assistant. "
        "Follow instructions literally: output only the requested comma-separated integers or exact Python function code, "
        "starting immediately on the first line without any greeting, bullet points, or trailing commentary. "
        "Keep formatting strictly uniform across every item."
    )
    _, prefix_a_ids = _encode_chat(
        tokenizer,
        [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": "Output the integers from 1 to 25 inclusive, separated by a comma and a single space.",
            },
        ],
    )
    _, prefix_b_ids = _encode_chat(
        tokenizer,
        [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": "Output the integers from 100 to 125 inclusive, separated by a comma and a single space.",
            },
        ],
    )
    common_prefix_len = 0
    for tok_a, tok_b in zip(prefix_a_ids, prefix_b_ids):
        if tok_a != tok_b:
            break
        common_prefix_len += 1
    assert common_prefix_len >= 64
    assert common_prefix_len % _PAGE_SIZE != 0, (
        f"expected mid-page prefix overlap across page_size={_PAGE_SIZE}, got {common_prefix_len}"
    )

    _, cancel_c_ids = _encode_chat(
        tokenizer,
        [
            {
                "role": "user",
                "content": "Write a comprehensive guide to TCP congestion control algorithms.",
            }
        ],
    )

    prompt_map: dict[str, list[int]] = {
        "short": short_ids,
        "long": long_ids,
        "prefix_a": prefix_a_ids,
        "prefix_b": prefix_b_ids,
        "cancel_c": cancel_c_ids,
    }

    hf_model = (
        AutoModelForCausalLM.from_pretrained(_MODEL_DIR, dtype=torch.bfloat16)
        .to("cuda")
        .eval()
    )
    hf_logits: dict[str, torch.Tensor] = {}
    hf_tokens: dict[str, list[int]] = {}
    try:
        with torch.inference_mode():
            for name, ids in prompt_map.items():
                input_ids = torch.tensor([ids], dtype=torch.long, device="cuda")
                attn_mask = torch.ones_like(input_ids)
                out = hf_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                hf_logits[name] = out.logits[0, -1].detach().float().cpu()

                gen = hf_model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=_MAX_NEW_TOKENS,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    use_cache=True,
                )
                hf_tokens[name] = [int(t) for t in gen[0, len(ids) :].tolist()]
    finally:
        del hf_model
        _clear_cuda()

    return {
        "short_text": short_text,
        "common_prefix_len": common_prefix_len,
        "prompts": prompt_map,
        "logits": hf_logits,
        "tokens": hf_tokens,
    }


def test_qwen3_single_request_parity_and_chunked_prefill(
    hf_reference: dict[str, object],
) -> None:
    prompts: dict[str, list[int]] = hf_reference["prompts"]  # type: ignore[assignment]
    hf_logits: dict[str, torch.Tensor] = hf_reference["logits"]  # type: ignore[assignment]
    hf_tokens: dict[str, list[int]] = hf_reference["tokens"]  # type: ignore[assignment]
    short_text: str = hf_reference["short_text"]  # type: ignore[assignment]

    engine = EngineBuilder(
        model=Qwen3(_MODEL_DIR, device="cuda"),
        parallel=SingleGPU(),
        attention=FlashInferAttention(),
        max_batch=4,
        max_seq_len=512,
        max_prefill_tokens=64,  # Forces multi-chunk prefill across page_size=16 on long prompt (>80 toks).
        page_size=_PAGE_SIZE,
        vram_budget_gb=4.5,
    ).build()
    try:
        for name in ("short", "long"):
            ids = prompts[name]
            step0_logits = engine.forward_first_logits(ids).float().cpu()
            cos = _cosine_similarity(step0_logits, hf_logits[name])
            print(f"[FlashInfer] {name} step-0 cosine_similarity={cos:.6f}")
            assert cos >= 0.999, f"{name} step-0 logits cosine={cos:.6f} < 0.999"

            outs = engine.generate([ids], max_new_tokens=_MAX_NEW_TOKENS, temperature=0.0)
            assert len(outs) == 1
            out = outs[0]
            assert out.finished is True
            assert out.cancelled is False
            assert out.token_ids == out.output_ids
            assert len(out.token_ids) == _MAX_NEW_TOKENS
            assert out.token_ids == hf_tokens[name], (
                f"{name} 64-token greedy mismatch vs HF:\n"
                f"  finfer={out.token_ids}\n"
                f"  hf    ={hf_tokens[name]}"
            )

        # Verify string-prompt tokenization and decoding through Engine.generate.
        text_outs = engine.generate([short_text], max_new_tokens=_MAX_NEW_TOKENS, temperature=0.0)
        assert len(text_outs) == 1
        assert text_outs[0].token_ids == hf_tokens["short"]
        assert len(text_outs[0].text.strip()) > 0

        assert engine.live_requests() == 0
        assert engine.active_pages() == 0
        assert engine.free_pages() == engine.total_pages()
    finally:
        engine.close()
        del engine
        _clear_cuda()


def test_qwen3_overlap_decode_exact_hf_parity(
    hf_reference: dict[str, object],
) -> None:
    prompts: dict[str, list[int]] = hf_reference["prompts"]  # type: ignore[assignment]
    hf_tokens: dict[str, list[int]] = hf_reference["tokens"]  # type: ignore[assignment]

    engine = EngineBuilder(
        model=Qwen3(_MODEL_DIR, device="cuda"),
        parallel=SingleGPU(),
        attention=FlashInferAttention(),
        max_batch=4,
        max_seq_len=512,
        max_prefill_tokens=128,
        page_size=_PAGE_SIZE,
        vram_budget_gb=4.5,
        enable_cuda_graph=True,
        enable_overlap=True,
    ).build()
    try:
        req_a, _, _ = engine.submit(prompts["prefix_a"], max_new_tokens=_MAX_NEW_TOKENS)
        req_b, _, _ = engine.submit(prompts["prefix_b"], max_new_tokens=_MAX_NEW_TOKENS)
        engine.run_until_done(overlap=True)

        out_a = engine.outputs(req_a)
        out_b = engine.outputs(req_b)
        assert out_a.finished is True  # type: ignore[union-attr]
        assert out_b.finished is True  # type: ignore[union-attr]
        assert out_a.token_ids == hf_tokens["prefix_a"]  # type: ignore[union-attr]
        assert out_b.token_ids == hf_tokens["prefix_b"]  # type: ignore[union-attr]
        assert engine.live_requests() == 0
        assert engine.active_pages() == 0
        assert engine.free_pages() == engine.total_pages()
        assert engine.evictable_pages() > 0
        assert engine.executor.core.leaked_pages() == 0

        # Re-submit same prompt to confirm RadixCache committed real (non-placeholder) tokens.
        req_a2, _, _ = engine.submit(prompts["prefix_a"], max_new_tokens=8)
        engine.run_until_done(overlap=True)
        out_a2 = engine.outputs(req_a2)
        assert out_a2.token_ids == hf_tokens["prefix_a"][:8]  # type: ignore[union-attr]
        assert engine.executor.core.leaked_pages() == 0
    finally:
        engine.close()
        del engine
        _clear_cuda()


def test_qwen3_radix_prefix_reuse_continuous_batch_and_cancel(
    hf_reference: dict[str, object],
) -> None:
    prompts: dict[str, list[int]] = hf_reference["prompts"]  # type: ignore[assignment]
    hf_tokens: dict[str, list[int]] = hf_reference["tokens"]  # type: ignore[assignment]
    common_prefix_len: int = hf_reference["common_prefix_len"]  # type: ignore[assignment]
    shared_aligned_pages = common_prefix_len // _PAGE_SIZE

    p_a = prompts["prefix_a"]
    p_b = prompts["prefix_b"]
    p_c = prompts["cancel_c"]

    engine = EngineBuilder(
        model=Qwen3(_MODEL_DIR, device="cuda"),
        parallel=SingleGPU(),
        attention=FlashInferAttention(),
        max_batch=4,
        max_seq_len=512,
        max_prefill_tokens=128,
        page_size=_PAGE_SIZE,
        vram_budget_gb=4.5,
    ).build()
    try:
        # 1. Submit request A and step through prefill so aligned pages commit to RadixTree.
        req_a, _slot_a, _gen_a = engine.submit(p_a, max_new_tokens=_MAX_NEW_TOKENS, temperature=0.0)
        while len(engine.outputs(req_a).token_ids) == 0:  # type: ignore[union-attr]
            assert engine.step()

        # 2. Submit request B (shares >=64 aligned tokens + mid-page overlap) & concurrent request C.
        req_b, _slot_b, _gen_b = engine.submit(p_b, max_new_tokens=_MAX_NEW_TOKENS, temperature=0.0)
        req_c, slot_c, gen_c = engine.submit(p_c, max_new_tokens=_MAX_NEW_TOKENS, temperature=0.0)

        # Step until B and C have completed prefill and emitted at least 3 concurrent decode tokens.
        verified_prefix_sharing = False
        saw_page_boundary = False
        while len(engine.outputs(req_c).token_ids) < 3:  # type: ignore[union-attr]
            assert engine.step()
            out_a = engine.outputs(req_a)
            out_b = engine.outputs(req_b)
            out_c = engine.outputs(req_c)
            if len(out_b.token_ids) >= 1 and len(out_c.token_ids) >= 1:  # type: ignore[union-attr]
                unshared_pages = (
                    _committed_pages(p_a, out_a.token_ids, _PAGE_SIZE)  # type: ignore[union-attr]
                    + _committed_pages(p_b, out_b.token_ids, _PAGE_SIZE)  # type: ignore[union-attr]
                    + _committed_pages(p_c, out_c.token_ids, _PAGE_SIZE)  # type: ignore[union-attr]
                )
                assert engine.active_pages() == unshared_pages - shared_aligned_pages
                if _committed_len(p_b, out_b.token_ids) % _PAGE_SIZE == 0:  # type: ignore[union-attr]
                    saw_page_boundary = True
                if not verified_prefix_sharing:
                    print(
                        f"[PrefixReuse] common_prefix={common_prefix_len} toks, "
                        f"reused_pages={shared_aligned_pages}, active={engine.active_pages()}, "
                        f"unshared={unshared_pages}"
                    )
                    verified_prefix_sharing = True

        assert verified_prefix_sharing, "expected B and C to prefill and decode concurrently with A"
        assert saw_page_boundary, "expected concurrent decode check across (committed_len % page_size) == 0"

        # 3. Cancel request C mid-generation between step() calls and finish surviving requests A & B.
        pre_cancel_tokens_c = list(engine.outputs(req_c).token_ids)  # type: ignore[union-attr]
        assert len(pre_cancel_tokens_c) >= 3
        engine.cancel(slot_c, gen_c)
        engine.run_until_done()

        out_a = engine.outputs(req_a)
        out_b = engine.outputs(req_b)
        out_c = engine.outputs(req_c)

        assert out_a.finished is True and out_a.cancelled is False  # type: ignore[union-attr]
        assert out_b.finished is True and out_b.cancelled is False  # type: ignore[union-attr]
        assert out_c.finished is True and out_c.cancelled is True  # type: ignore[union-attr]

        assert out_c.token_ids == pre_cancel_tokens_c, (  # type: ignore[union-attr]
            "cancelled request emitted tokens after cancel()"
        )
        assert out_a.token_ids == hf_tokens["prefix_a"]  # type: ignore[union-attr]
        assert out_b.token_ids == hf_tokens["prefix_b"]  # type: ignore[union-attr]

        assert engine.live_requests() == 0
        assert engine.active_pages() == 0
        assert engine.free_pages() == engine.total_pages()
        assert engine.evictable_pages() > 0
        assert engine.executor.core.leaked_pages() == 0
    finally:
        engine.close()
        del engine
        _clear_cuda()


def test_qwen3_torchref_backend_swap_parity(
    hf_reference: dict[str, object],
) -> None:
    prompts: dict[str, list[int]] = hf_reference["prompts"]  # type: ignore[assignment]
    hf_logits: dict[str, torch.Tensor] = hf_reference["logits"]  # type: ignore[assignment]
    hf_tokens: dict[str, list[int]] = hf_reference["tokens"]  # type: ignore[assignment]

    engine = EngineBuilder(
        model=Qwen3(_MODEL_DIR, device="cuda"),
        parallel=SingleGPU(),
        attention=TorchRefAttention(),
        max_batch=4,
        max_seq_len=512,
        max_prefill_tokens=64,
        page_size=_PAGE_SIZE,
        vram_budget_gb=4.5,
    ).build()
    try:
        short_ids = prompts["short"]
        step0_logits = engine.forward_first_logits(short_ids).float().cpu()
        cos = _cosine_similarity(step0_logits, hf_logits["short"])
        print(f"[TorchRef] short step-0 cosine_similarity={cos:.6f}")
        assert cos >= 0.999, f"TorchRefAttention step-0 cosine={cos:.6f} < 0.999"

        outs = engine.generate([short_ids], max_new_tokens=_MAX_NEW_TOKENS, temperature=0.0)
        assert len(outs) == 1
        assert outs[0].finished is True
        assert outs[0].cancelled is False
        assert len(outs[0].token_ids) == _MAX_NEW_TOKENS
        assert outs[0].token_ids == hf_tokens["short"]

        assert engine.live_requests() == 0
        assert engine.active_pages() == 0
        assert engine.free_pages() == engine.total_pages()
    finally:
        engine.close()
        del engine
        _clear_cuda()


def test_qwen3_overlap_decode_exact_hf_parity(
    hf_reference: dict[str, object],
) -> None:
    prompts: dict[str, list[int]] = hf_reference["prompts"]  # type: ignore[assignment]
    hf_tokens: dict[str, list[int]] = hf_reference["tokens"]  # type: ignore[assignment]

    engine = EngineBuilder(
        model=Qwen3(_MODEL_DIR, device="cuda"),
        parallel=SingleGPU(),
        attention=FlashInferAttention(),
        max_batch=4,
        max_seq_len=512,
        max_prefill_tokens=128,
        page_size=_PAGE_SIZE,
        vram_budget_gb=4.5,
        enable_cuda_graph=True,
        enable_overlap=True,
    ).build()
    try:
        req_a, _, _ = engine.submit(prompts["prefix_a"], max_new_tokens=_MAX_NEW_TOKENS)
        req_b, _, _ = engine.submit(prompts["prefix_b"], max_new_tokens=_MAX_NEW_TOKENS)
        engine.run_until_done(overlap=True)

        out_a = engine.outputs(req_a)
        out_b = engine.outputs(req_b)
        assert out_a.finished is True  # type: ignore[union-attr]
        assert out_b.finished is True  # type: ignore[union-attr]
        assert out_a.token_ids == hf_tokens["prefix_a"]  # type: ignore[union-attr]
        assert out_b.token_ids == hf_tokens["prefix_b"]  # type: ignore[union-attr]
        assert engine.live_requests() == 0
        assert engine.active_pages() == 0
        assert engine.free_pages() == engine.total_pages()
        assert engine.evictable_pages() > 0
        assert engine.executor.core.leaked_pages() == 0

        # Re-submit same prompt to confirm RadixCache committed real (non-placeholder) tokens.
        req_a2, _, _ = engine.submit(prompts["prefix_a"], max_new_tokens=8)
        engine.run_until_done(overlap=True)
        out_a2 = engine.outputs(req_a2)
        assert out_a2.token_ids == hf_tokens["prefix_a"][:8]  # type: ignore[union-attr]
        assert engine.executor.core.leaked_pages() == 0
    finally:
        engine.close()
        del engine
        _clear_cuda()
