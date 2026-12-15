#!/usr/bin/env python3
"""Minimal end-to-end CLI demo for Qwen3 inference on FInfer V2."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

_PYTHON_ROOT = str(Path(__file__).resolve().parents[1] / "python")
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

import torch
from transformers import AutoTokenizer

from finfer import (
    EngineBuilder,
    FlashInferAttention,
    Qwen3,
    SingleGPU,
    TorchRefAttention,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen3 inference via FInfer V2.")
    parser.add_argument(
        "--model",
        default="/home/lzy/models/Qwen3-0.6B",
        help="Path to Qwen3 HuggingFace model directory.",
    )
    parser.add_argument(
        "--prompt",
        default="Explain why paged KV caching improves LLM serving throughput in three concise points.",
        help="Input user prompt text.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="Maximum number of tokens to generate.",
    )
    parser.add_argument(
        "--attention",
        choices=("auto", "flashinfer", "torchref"),
        default="auto",
        help="Attention backend implementation.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.max_new_tokens < 1:
        raise ValueError(f"--max-new-tokens must be >= 1, got {args.max_new_tokens}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    else:
        rendered = args.prompt
    prompt_ids = [int(t) for t in tokenizer.encode(rendered, add_special_tokens=False)]

    attention = None
    if args.attention == "flashinfer":
        attention = FlashInferAttention()
    elif args.attention == "torchref":
        attention = TorchRefAttention()
    max_seq_len = max(512, len(prompt_ids) + args.max_new_tokens + 16)
    engine = EngineBuilder(
        model=Qwen3(args.model, device="cuda"),
        parallel=SingleGPU(),
        attention=attention,
        max_batch=4,
        max_seq_len=max_seq_len,
        max_prefill_tokens=512,
        page_size=16,
        vram_budget_gb=4.5,
    ).build()

    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        req_id, _, _ = engine.submit(
            prompt_ids, max_new_tokens=args.max_new_tokens, temperature=0.0
        )
        steps = 0
        while engine.live_requests() > 0:
            if not engine.step():
                raise RuntimeError("Engine stalled with live requests remaining")
            steps += 1
        torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0

        out = engine.outputs(req_id)
        generated_tokens = len(out.token_ids)
        text = tokenizer.decode(out.token_ids, skip_special_tokens=True)
        tok_per_s = generated_tokens / elapsed_s if elapsed_s > 0 else 0.0
        step_per_s = steps / elapsed_s if elapsed_s > 0 else 0.0

        print(f"Model: {args.model} | Attention: {type(engine.executor.attention).__name__}")
        print(f"Prompt ({len(prompt_ids)} tokens): {args.prompt}")
        print("--- Output ---")
        print(text)
        print("--- Stats ---")
        print(
            f"generated_tokens={generated_tokens}, steps={steps}, "
            f"elapsed={elapsed_s:.3f}s, throughput={tok_per_s:.2f} tok/s ({step_per_s:.2f} step/s), "
            f"pages={engine.free_pages()}/{engine.total_pages()} free"
        )
    finally:
        engine.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
