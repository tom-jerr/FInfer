#!/usr/bin/env python3
"""Simulate theoretical L1/L2 ceilings for Qwen3-0.6B on MiniInfer's tau_bench_airline workload."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

DEFAULT_DATA = Path("/home/lzy/MiniInfer/benchmark/data/agent_multiturn/tau_bench_airline.jsonl")
DEFAULT_MODEL = Path("/home/lzy/models/Qwen3-0.6B")
DEFAULT_PROFILE = Path("/home/lzy/finfer-v2/profiles/rtx4060_laptop_sm89_calibrated.json")


def build_turn_messages(session: dict[str, Any], turn: int, generated_len: int) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": session.get("system", "")}]
    assistant_seen = 0
    for message in session.get("messages", []):
        role = message["role"]
        if role == "assistant":
            if assistant_seen == turn - 1:
                break
            # Placeholder of exact max_new token length approximates serialized turn context.
            messages.append({"role": "assistant", "content": " ok" * generated_len})
            assistant_seen += 1
            continue
        entry: dict[str, Any] = {"role": role, "content": message.get("content") or ""}
        if message.get("name"):
            entry["name"] = message["name"]
        if message.get("tool_calls"):
            entry["tool_calls"] = message["tool_calls"]
        messages.append(entry)
    return messages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-file", default=str(DEFAULT_DATA))
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--profile", default=str(DEFAULT_PROFILE))
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--num-pages", type=int, default=2048)
    args = ap.parse_args()

    sessions_raw = [
        json.loads(line)
        for line in Path(args.data_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    order = list(range(len(sessions_raw)))
    random.Random(args.seed).shuffle(order)
    sessions = [sessions_raw[i] for i in order[: min(args.sessions, len(sessions_raw))]]

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True, trust_remote_code=True)

    # Approximate multi-turn arrival timeline: Turn 1 bursts at t=0 across `sessions`,
    # Turn 2 arrives right after Turn 1 completes (~32 decode steps + prefill ~190ms), etc.
    # For pure throughput ceiling under full concurrency, model Turn 1 at t=0 and staggered
    # subsequent turns per session (simulating closed-loop client round-trip).
    trace: list[dict[str, Any]] = []
    req_id = 1
    for s_idx, sess in enumerate(sessions):
        for turn in range(1, args.turns + 1):
            msgs = build_turn_messages(sess, turn, args.max_new)
            if msgs and msgs[-1]["role"] == "assistant":
                break
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            prompt_ids = [int(t) for t in tok.encode(prompt, add_special_tokens=False)]
            # Stagger turns by realistic ~220ms/turn so Radix prefix cache reflects real closed-loop reuse.
            arrival_us = (turn - 1) * 220_000 + s_idx * 100
            trace.append(
                {
                    "req_id": req_id,
                    "arrival_time_us": arrival_us,
                    "prompt_tokens": prompt_ids,
                    "max_new_tokens": args.max_new,
                    "priority": 0,
                }
            )
            req_id += 1

    repo_root = Path("/home/lzy/finfer-v2")
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--offline",
            "--manifest-path",
            str(repo_root / "Cargo.toml"),
            "-p",
            "finfer-sim",
            "--bin",
            "sim_ceiling",
        ],
        check=True,
    )
    bin_path = repo_root / "target" / "release" / "sim_ceiling"

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=True) as tmp:
        json.dump(trace, tmp)
        tmp.flush()
        out = subprocess.check_output(
            [
                str(bin_path),
                args.profile,
                tmp.name,
                str(args.max_batch),
                str(args.num_pages),
                "2048",
            ],
            text=True,
        )
    print(f"Trace requests: {len(trace)}, prompt token range: "
          f"[{min(len(r['prompt_tokens']) for r in trace)}, {max(len(r['prompt_tokens']) for r in trace)}]")
    print(out)


if __name__ == "__main__":
    main()
