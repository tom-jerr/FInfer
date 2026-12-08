#!/usr/bin/env python3
"""Capture deterministic Qwen4 token IDs and micro-benchmark a vLLM-compatible server.

Subcommands:
  capture  : fixed 16 x 128-token prompts, greedy (temperature=0), 64 output tokens,
             requests return_token_ids; saves prompt/output IDs for exact comparison.
  bench    : concurrent streaming decode at B=1,8,32,48; reports TTFT/ITL/throughput.
  compare  : token-by-token diff of two capture files.

Run with the vLLM rootfs interpreter (aiohttp is installed there), e.g.:
  bash scripts/qwen4_serve_2x4090.sh ...   # server
  /root/damodel-tmp/vllm_qwen4_rootfs/usr/bin/python3.14 scripts/qwen4_compare.py capture ...
"""
import argparse
import asyncio
import json
import random
import statistics
import time

import aiohttp

MODEL = "qwen4-35b-a3b-fp8"
N_PROMPTS = 16
PROMPT_LEN = 128
GEN_TOKENS = 64


def prompt_ids(seed: int, length: int) -> list[int]:
    rng = random.Random(seed)
    # Valid Qwen4 text range; keep away from special/vision tokens.
    return [rng.randint(1000, 200000) for _ in range(length)]


def fixed_prompts() -> list[list[int]]:
    return [prompt_ids(900000 + i, PROMPT_LEN) for i in range(N_PROMPTS)]


async def capture_one(session, base_url: str, ids: list[int], max_tokens: int):
    payload = {
        "model": MODEL,
        "prompt": ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": False,
    }
    async with session.post(f"{base_url}/v1/completions", json=payload) as resp:
        body = await resp.text()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {body[:500]}")
        obj = json.loads(body)
    choice = obj["choices"][0]
    out_ids = choice.get("token_ids")
    if out_ids is None:
        raise RuntimeError(f"server did not return token_ids: {choice.keys()}")
    return {
        "prompt_ids": ids,
        "output_ids": out_ids,
        "text": choice.get("text", ""),
        "finish_reason": choice.get("finish_reason"),
    }


async def cmd_capture(args):
    timeout = aiohttp.ClientTimeout(total=900)
    conn = aiohttp.TCPConnector(limit=64)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
        results = []
        for i, ids in enumerate(fixed_prompts()):
            r = await capture_one(session, args.base_url, ids, args.max_tokens)
            results.append(r)
            print(f"capture {i + 1}/{N_PROMPTS}: {len(r['output_ids'])} tokens", flush=True)
    out = {
        "label": args.label,
        "model": MODEL,
        "prompt_len": PROMPT_LEN,
        "max_tokens": args.max_tokens,
        "results": results,
    }
    with open(args.out, "w") as f:
        json.dump(out, f)
    print(f"wrote {args.out}")


async def bench_one(session, base_url: str, ids: list[int], max_tokens: int):
    payload = {
        "model": MODEL,
        "prompt": ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    first = None
    last = None
    stamps = []
    async with session.post(f"{base_url}/v1/completions", json=payload) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:300]}")
        async for raw in resp.content:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("choices"):
                now = time.perf_counter()
                if first is None:
                    first = now
                stamps.append(now)
                last = now
    end = time.perf_counter()
    ttft_ms = ((first or end) - t0) * 1000.0
    itls = [(stamps[i] - stamps[i - 1]) * 1000.0 for i in range(1, len(stamps))]
    mid = itls[max(0, len(itls) // 4): max(1, len(itls) * 3 // 4)] if itls else []
    return {
        "ttft_ms": ttft_ms,
        "itl_p50_ms": statistics.median(mid) if mid else 0.0,
        "n_tokens": len(stamps),
        "wall_s": end - t0,
    }


async def cmd_bench(args):
    timeout = aiohttp.ClientTimeout(total=900)
    conn = aiohttp.TCPConnector(limit=128)
    rows = []
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
        for batch in args.batches:
            prompts = [prompt_ids(700000 + batch * 100 + i, args.ctx) for i in range(batch)]
            t0 = time.perf_counter()
            tasks = [bench_one(session, args.base_url, p, args.max_tokens) for p in prompts]
            res = await asyncio.gather(*tasks)
            wall = time.perf_counter() - t0
            ttfts = [r["ttft_ms"] for r in res]
            itls = [r["itl_p50_ms"] for r in res if r["itl_p50_ms"] > 0]
            gen = sum(r["n_tokens"] for r in res)
            row = {
                "batch": batch,
                "ctx": args.ctx,
                "wall_s": wall,
                "ttft_p50_ms": statistics.median(ttfts),
                "ttft_p99_ms": sorted(ttfts)[max(0, int(len(ttfts) * 0.99) - 1)],
                "itl_p50_ms": statistics.median(itls) if itls else 0.0,
                "output_tok_s": gen / wall if wall > 0 else 0.0,
                "n_tokens": gen,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    with open(args.out, "w") as f:
        json.dump({"label": args.label, "rows": rows}, f)
    print(f"wrote {args.out}")


def cmd_compare(args):
    with open(args.baseline) as f:
        a = json.load(f)
    with open(args.optimized) as f:
        b = json.load(f)
    if len(a["results"]) != len(b["results"]):
        raise SystemExit("different prompt counts")
    exact = 0
    total = 0
    div = []
    for i, (ra, rb) in enumerate(zip(a["results"], b["results"])):
        if ra["prompt_ids"] != rb["prompt_ids"]:
            raise SystemExit(f"prompt {i} mismatch")
        ta, tb = ra["output_ids"], rb["output_ids"]
        n = min(len(ta), len(tb))
        same = 0
        for j in range(n):
            if ta[j] != tb[j]:
                break
            same += 1
        total += len(ta)
        exact += same
        if same < len(ta) or same < len(tb):
            div.append({"prompt": i, "prefix": same, "baseline_len": len(ta), "optimized_len": len(tb),
                        "baseline_at": ta[same] if same < len(ta) else None,
                        "optimized_at": tb[same] if same < len(tb) else None})
    print(json.dumps({
        "baseline": a.get("label"),
        "optimized": b.get("label"),
        "prompts": len(a["results"]),
        "exact_prompts": len(a["results"]) - len(div),
        "token_prefix_match_pct": 100.0 * exact / max(1, total),
        "divergences": div,
    }, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--base-url", default="http://127.0.0.1:8100")
    c.add_argument("--label", default="run")
    c.add_argument("--max-tokens", type=int, default=GEN_TOKENS)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_capture)
    b = sub.add_parser("bench")
    b.add_argument("--base-url", default="http://127.0.0.1:8100")
    b.add_argument("--label", default="run")
    b.add_argument("--batches", default="1,8,32,48")
    b.add_argument("--ctx", type=int, default=512)
    b.add_argument("--max-tokens", type=int, default=GEN_TOKENS)
    b.add_argument("--out", required=True)
    b.set_defaults(func=cmd_bench)
    p = sub.add_parser("compare")
    p.add_argument("--baseline", required=True)
    p.add_argument("--optimized", required=True)
    p.set_defaults(func=cmd_compare)
    args = ap.parse_args()
    if args.cmd == "capture":
        asyncio.run(cmd_capture(args))
    elif args.cmd == "bench":
        args.batches = [int(x) for x in args.batches.split(",")]
        asyncio.run(cmd_bench(args))
    else:
        cmd_compare(args)


if __name__ == "__main__":
    main()
