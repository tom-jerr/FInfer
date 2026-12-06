#!/usr/bin/env python3
"""Standalone vLLM-style async HTTP/SSE serving benchmark client for AgentX workloads.

Dispatches real AgentX requests over time with configurable QPS, Gamma burstiness,
time-varying QPS load waves, or scaled trace replay against any OpenAI-compatible
streaming server (finfer-serve or vllm serve).
"""

import argparse
import asyncio
import json
import math
import random
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import aiohttp


def expand_prompt(session_idx: int, hash_ids: List[int], in_tokens: int) -> List[int]:
    """Deterministic 64-token block expansion identical to finfer-agentx.

    Shared (session_idx, hash_id) blocks map to identical token IDs so both
    finfer-serve (Hybrid Radix Cache) and vllm serve (APC) observe identical
    prefix sharing ratios.
    """
    toks: List[int] = []
    s_u = (session_idx * 1000003) & 0xFFFFFFFF
    for h in hash_ids:
        h_u = ((h & 0xFFFFFFFF) * 2654435761) & 0xFFFFFFFF
        base = s_u ^ h_u
        for k in range(64):
            seed = (base ^ ((k * 40503) & 0xFFFFFFFF)) & 0xFFFFFFFF
            toks.append(1000 + (seed % 50000))
            if len(toks) == in_tokens:
                return toks
    return toks


def load_agentx_workload(path: str, limit: int, sort_by_trace_time: bool = True) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit > 0 and len(rows) >= limit:
                break
    if sort_by_trace_time:
        rows.sort(key=lambda r: (float(r.get("t", 0.0)), int(r.get("req_idx", 0))))
    for r in rows:
        r["prompt_ids"] = expand_prompt(int(r["session_idx"]), r["hash_ids"], int(r["in_tokens"]))
    return rows


def build_arrival_schedule(
    rows: List[Dict[str, Any]],
    mode: str,
    request_rate: float,
    burstiness: float,
    wave_amp: float,
    wave_cycles: float,
    max_gap_s: float,
    time_scale: float,
    seed: int,
) -> List[float]:
    """Return target dispatch offset (seconds from t=0) for each request."""
    n = len(rows)
    if n == 0:
        return []
    if request_rate == float("inf") or (mode in ("gamma", "wave") and request_rate <= 0):
        return [0.0] * n

    rng = random.Random(seed)
    offsets = [0.0] * n

    if mode == "trace":
        cur = 0.0
        for i in range(1, n):
            raw_dt = max(0.0, float(rows[i].get("t", 0.0)) - float(rows[i - 1].get("t", 0.0)))
            dt = min(raw_dt * time_scale, max_gap_s)
            cur += dt
            offsets[i] = cur
        return offsets

    # Gamma(shape=burstiness, scale=mean/burstiness):
    # burstiness == 1.0 -> Poisson; burstiness < 1.0 -> bursty clusters (same as vLLM benchmark_serving)
    shape = max(0.05, burstiness)
    cur = 0.0
    for i in range(1, n):
        if mode == "wave":
            # Smooth multi-phase load wave: troughs (~0.35x QPS) to peaks (~1.0 + wave_amp x QPS)
            progress = i / max(1, n - 1)
            # Start at moderate-low load, surge to peak, dip into valley, surge again
            mod = 1.0 - wave_amp * math.cos(2.0 * math.pi * wave_cycles * progress)
            inst_qps = max(0.25 * request_rate, request_rate * mod)
        else:
            inst_qps = request_rate
        mean_dt = 1.0 / inst_qps
        dt = rng.gammavariate(shape, mean_dt / shape)
        cur += dt
        offsets[i] = cur
    return offsets


@dataclass
class ReqResult:
    idx: int
    req_idx: int
    session_idx: int
    scheduled_t: float
    sent_t: float = 0.0
    first_tok_t: float = 0.0
    done_t: float = 0.0
    in_tokens: int = 0
    target_out_tokens: int = 0
    out_tokens: int = 0
    cached_tokens: int = -1
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    e2el_s: float = 0.0
    itl_ms: List[float] = field(default_factory=list)
    ok: bool = False
    error: str = ""


def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * p))))
    return s[idx]


async def fetch_finfer_metrics(session: aiohttp.ClientSession, base_url: str) -> Optional[Dict[str, Any]]:
    try:
        async with session.get(f"{base_url.rstrip('/')}/v1/metrics", timeout=aiohttp.ClientTimeout(total=5)) as resp:
            if resp.status == 200:
                return await resp.json()
    except Exception:
        return None
    return None


async def send_one_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    idx: int,
    row: Dict[str, Any],
    scheduled_t: float,
    bench_t0: float,
    sem: Optional[asyncio.Semaphore],
    inflight_state: Dict[str, Any],
) -> ReqResult:
    res = ReqResult(
        idx=idx,
        req_idx=int(row["req_idx"]),
        session_idx=int(row["session_idx"]),
        scheduled_t=scheduled_t,
        in_tokens=int(row["in_tokens"]),
        target_out_tokens=int(row["out_tokens"]),
    )
    payload = {
        "model": model,
        "prompt": row["prompt_ids"],
        "max_tokens": int(row["out_tokens"]),
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": True,
        "stream_options": {"include_usage": True},
    }

    async def _run() -> ReqResult:
        res.sent_t = time.perf_counter() - bench_t0
        inflight_state["cur"] += 1
        inflight_state["max"] = max(inflight_state["max"], inflight_state["cur"])
        inflight_state["samples"].append((res.sent_t, inflight_state["cur"]))
        t_start = time.perf_counter()
        last_chunk_t: Optional[float] = None
        sse_chunks = 0
        reported_out = 0
        try:
            async with session.post(url, json=payload) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    res.error = f"HTTP {resp.status}: {body[:200]}"
                    return res

                buf = b""
                async for raw in resp.content.iter_any():
                    if not raw:
                        continue
                    buf += raw
                    while b"\n" in buf:
                        line_b, buf = buf.split(b"\n", 1)
                        line = line_b.decode("utf-8", errors="ignore").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            obj = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if "error" in obj and obj["error"]:
                            res.error = str(obj["error"])
                            return res

                        now = time.perf_counter()
                        usage = obj.get("usage")
                        if isinstance(usage, dict) and usage.get("completion_tokens"):
                            reported_out = int(usage["completion_tokens"])
                        finfer_meta = obj.get("finfer")
                        if isinstance(finfer_meta, dict):
                            if "cached_tokens" in finfer_meta:
                                res.cached_tokens = int(finfer_meta["cached_tokens"])
                            if finfer_meta.get("completion_tokens"):
                                reported_out = max(reported_out, int(finfer_meta["completion_tokens"]))

                        choices = obj.get("choices") or []
                        has_choice = len(choices) > 0
                        # Record first-token arrival on first non-usage choice frame
                        if has_choice:
                            text = choices[0].get("text")
                            if text is None and isinstance(choices[0].get("delta"), dict):
                                text = choices[0]["delta"].get("content")
                            finish_reason = choices[0].get("finish_reason")
                            is_token_event = (text is not None and (text != "" or sse_chunks == 0)) and not (
                                finish_reason is not None and text == "" and sse_chunks > 0
                            )
                            if is_token_event:
                                if last_chunk_t is None:
                                    res.first_tok_t = now - bench_t0
                                    res.ttft_ms = (now - t_start) * 1000.0
                                else:
                                    res.itl_ms.append((now - last_chunk_t) * 1000.0)
                                last_chunk_t = now
                                sse_chunks += 1

            t_end = time.perf_counter()
            res.done_t = t_end - bench_t0
            res.e2el_s = t_end - t_start
            res.out_tokens = reported_out if reported_out > 0 else max(sse_chunks, res.target_out_tokens if sse_chunks > 0 else 0)
            if last_chunk_t is None:
                res.ttft_ms = res.e2el_s * 1000.0
                res.first_tok_t = res.done_t
            if res.out_tokens > 1:
                res.tpot_ms = max(0.0, (res.e2el_s * 1000.0 - res.ttft_ms) / (res.out_tokens - 1))
            res.ok = (res.out_tokens > 0 and not res.error)
            if not res.ok and not res.error:
                res.error = "empty_stream"
            return res
        except Exception as exc:
            res.error = f"{type(exc).__name__}: {exc}"
            return res
        finally:
            inflight_state["cur"] -= 1
            inflight_state["samples"].append((time.perf_counter() - bench_t0, inflight_state["cur"]))

    if sem is not None:
        async with sem:
            return await _run()
    return await _run()


async def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    rows = load_agentx_workload(args.workload, args.num_prompts, sort_by_trace_time=not args.keep_file_order)
    offsets = build_arrival_schedule(
        rows=rows,
        mode=args.schedule,
        request_rate=args.request_rate,
        burstiness=args.burstiness,
        wave_amp=args.wave_amp,
        wave_cycles=args.wave_cycles,
        max_gap_s=args.max_gap_s,
        time_scale=args.time_scale,
        seed=args.seed,
    )

    url = f"{args.base_url.rstrip('/')}/{args.endpoint.lstrip('/')}"
    connector = aiohttp.TCPConnector(limit=0, force_close=False)
    timeout = aiohttp.ClientTimeout(total=args.timeout_s, sock_read=args.timeout_s)
    sem = asyncio.Semaphore(args.max_concurrency) if args.max_concurrency > 0 else None
    inflight_state: Dict[str, Any] = {"cur": 0, "max": 0, "samples": []}

    print(
        f"=== Online Serving Benchmark (vLLM-style HTTP/SSE client) ===\n"
        f"Target URL   : {url} (model={args.model})\n"
        f"Workload     : {args.workload} (N={len(rows)}, total_in={sum(r['in_tokens'] for r in rows)}, "
        f"total_out={sum(r['out_tokens'] for r in rows)})\n"
        f"Schedule     : mode={args.schedule}, request_rate={args.request_rate} req/s, "
        f"burstiness={args.burstiness}, wave_amp={args.wave_amp}, wave_cycles={args.wave_cycles}, "
        f"planned_span={offsets[-1]:.1f}s, seed={args.seed}"
    )

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        # Optional quick warmup (1 short request) to avoid first-kernel JIT skew if requested
        if args.warmup:
            warm_payload = {
                "model": args.model,
                "prompt": [1001, 1002, 1003, 1004],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": True,
                "ignore_eos": True,
            }
            async with session.post(url, json=warm_payload) as wr:
                await wr.read()

        m_before = await fetch_finfer_metrics(session, args.base_url)

        bench_t0 = time.perf_counter()
        tasks: List[asyncio.Task[ReqResult]] = []

        for idx, (row, off) in enumerate(zip(rows, offsets)):
            now_rel = time.perf_counter() - bench_t0
            wait_s = off - now_rel
            if wait_s > 0:
                await asyncio.sleep(wait_s)
            tasks.append(
                asyncio.create_task(
                    send_one_request(session, url, args.model, idx, row, off, bench_t0, sem, inflight_state)
                )
            )

        results = await asyncio.gather(*tasks)
        bench_duration = time.perf_counter() - bench_t0

        m_after = await fetch_finfer_metrics(session, args.base_url)

    ok_res = [r for r in results if r.ok]
    fail_res = [r for r in results if not r.ok]

    total_in = sum(r.in_tokens for r in ok_res)
    total_out = sum(r.out_tokens for r in ok_res)
    ttfts = [r.ttft_ms for r in ok_res]
    tpots = [r.tpot_ms for r in ok_res if r.out_tokens > 1]
    itls = [x for r in ok_res for x in r.itl_ms]
    e2els = [r.e2el_s for r in ok_res]

    req_tps = len(ok_res) / bench_duration if bench_duration > 0 else 0.0
    out_tps = total_out / bench_duration if bench_duration > 0 else 0.0
    tot_tps = (total_in + total_out) / bench_duration if bench_duration > 0 else 0.0

    # Time-windowed breakdown showing load waves & scheduler response
    win_s = max(1.0, args.window_s)
    n_win = max(1, int(math.ceil(bench_duration / win_s)))
    windows: List[Dict[str, Any]] = []
    for w in range(n_win):
        t_lo = w * win_s
        t_hi = min(bench_duration, (w + 1) * win_s)
        dur = max(0.1, t_hi - t_lo)
        sent_w = [r for r in results if t_lo <= r.sent_t < t_hi]
        done_w = [r for r in ok_res if t_lo <= r.done_t < t_hi]
        conc_w = [c for (ts, c) in inflight_state["samples"] if t_lo <= ts < t_hi]
        # Fallback to last known concurrency before t_lo if no transitions inside window
        if not conc_w:
            prev = [c for (ts, c) in inflight_state["samples"] if ts < t_lo]
            peak_c = prev[-1] if prev else 0
        else:
            peak_c = max(conc_w)
        ttft_w = [r.ttft_ms for r in done_w]
        tpot_w = [r.tpot_ms for r in done_w if r.out_tokens > 1]
        out_w = sum(r.out_tokens for r in done_w)
        windows.append(
            {
                "window": f"{t_lo:5.0f}-{t_hi:5.0f}s",
                "sent": len(sent_w),
                "send_qps": len(sent_w) / dur,
                "done": len(done_w),
                "peak_conc": peak_c,
                "ttft_p50_ms": percentile(ttft_w, 0.50),
                "ttft_p90_ms": percentile(ttft_w, 0.90),
                "tpot_p50_ms": percentile(tpot_w, 0.50),
                "out_tok_s": out_w / dur,
            }
        )

    print("\n================ Serving Benchmark Result ================")
    print(f"Successful requests:                     {len(ok_res)} / {len(results)}")
    if fail_res:
        print(f"Failed requests:                         {len(fail_res)} (sample: {fail_res[0].error})")
    print(f"Benchmark duration (s):                  {bench_duration:.2f}")
    print(f"Total input tokens:                      {total_in}")
    print(f"Total generated tokens:                  {total_out}")
    print(f"Peak client concurrency:                 {inflight_state['max']}")
    print(f"Request throughput (req/s):              {req_tps:.2f}")
    print(f"Output token throughput (tok/s):         {out_tps:.2f}")
    print(f"Total token throughput (tok/s):          {tot_tps:.2f}")
    print("--------------- Time to First Token (TTFT) ---------------")
    print(f"Mean TTFT (ms):                          {statistics.mean(ttfts) if ttfts else 0.0:.2f}")
    print(f"Median TTFT (ms):                        {percentile(ttfts, 0.50):.2f}")
    print(f"P90 TTFT (ms):                           {percentile(ttfts, 0.90):.2f}")
    print(f"P99 TTFT (ms):                           {percentile(ttfts, 0.99):.2f}")
    print("----- Time per Output Token (TPOT, excl. 1st token) ------")
    print(f"Mean TPOT (ms):                          {statistics.mean(tpots) if tpots else 0.0:.2f}")
    print(f"Median TPOT (ms):                        {percentile(tpots, 0.50):.2f}")
    print(f"P90 TPOT (ms):                           {percentile(tpots, 0.90):.2f}")
    print(f"P99 TPOT (ms):                           {percentile(tpots, 0.99):.2f}")
    print("--------------- Inter-token Latency (ITL) ----------------")
    print(f"Mean ITL (ms):                           {statistics.mean(itls) if itls else 0.0:.2f}")
    print(f"Median ITL (ms):                         {percentile(itls, 0.50):.2f}")
    print(f"P90 ITL (ms):                            {percentile(itls, 0.90):.2f}")
    print(f"P99 ITL (ms):                            {percentile(itls, 0.99):.2f}")
    print("---------------- End-to-End Latency (E2EL) ---------------")
    print(f"Mean E2EL (s):                           {statistics.mean(e2els) if e2els else 0.0:.2f}")
    print(f"Median E2EL (s):                         {percentile(e2els, 0.50):.2f}")
    print(f"P90 E2EL (s):                            {percentile(e2els, 0.90):.2f}")
    print(f"P99 E2EL (s):                            {percentile(e2els, 0.99):.2f}")

    # Prefix cache stats (from SSE finfer field or /v1/metrics delta)
    cached_known = [r.cached_tokens for r in ok_res if r.cached_tokens >= 0]
    prefix_summary: Optional[Dict[str, Any]] = None
    if cached_known:
        tot_cached = sum(cached_known)
        hit_reqs = sum(1 for x in cached_known if x > 0)
        hit_pct = (tot_cached / total_in * 100.0) if total_in > 0 else 0.0
        prefix_summary = {
            "cached_tokens": tot_cached,
            "prompt_tokens": total_in,
            "prefix_hit_pct": hit_pct,
            "hit_reqs": hit_reqs,
        }
        print("---------------- Hybrid Prefix Cache Stats ---------------")
        print(f"Cached prompt tokens:                    {tot_cached} / {total_in} ({hit_pct:.1f}%)")
        print(f"Prefix-hit requests:                     {hit_reqs} / {len(ok_res)}")

    if m_after is not None:
        st = m_after.get("engine_stages_us", {})
        print("-------------- Server Engine Stage Overhead --------------")
        print(
            f"KV pages used/total: {m_after.get('kv_pages_used')}/{m_after.get('kv_pages_total')} | "
            f"GDN ckpts: {m_after.get('gdn_ckpts_used')}/{m_after.get('gdn_ckpts_total')}"
        )
        print(
            f"sched={st.get('sched_radix_us', 0):.1f}us | ipc={st.get('ipc_overhead_us', 0):.1f}us | "
            f"ckpt_save={st.get('ckpt_save_us', 0)/1000:.2f}ms | ckpt_restore={st.get('ckpt_restore_us', 0)/1000:.2f}ms | "
            f"sse_flush={st.get('sse_flush_us', 0):.1f}us"
        )

    print("\n=== Time-Series Load Fluctuation Profile ===")
    print(f"{'Window':>12} | {'Sent':>4} | {'QPS':>5} | {'Done':>4} | {'Conc':>4} | {'TTFT p50':>9} | {'TTFT p90':>9} | {'TPOT p50':>9} | {'Out tok/s':>9}")
    print("-" * 88)
    for w in windows:
        print(
            f"{w['window']:>12} | {w['sent']:4d} | {w['send_qps']:5.2f} | {w['done']:4d} | "
            f"{w['peak_conc']:4d} | {w['ttft_p50_ms']:7.1f}ms | {w['ttft_p90_ms']:7.1f}ms | "
            f"{w['tpot_p50_ms']:7.2f}ms | {w['out_tok_s']:9.1f}"
        )

    summary = {
        "target_url": url,
        "model": args.model,
        "workload": args.workload,
        "schedule": {
            "mode": args.schedule,
            "request_rate": args.request_rate,
            "burstiness": args.burstiness,
            "wave_amp": args.wave_amp,
            "wave_cycles": args.wave_cycles,
            "seed": args.seed,
            "planned_span_s": offsets[-1] if offsets else 0.0,
        },
        "completed": len(ok_res),
        "failed": len(fail_res),
        "duration_s": bench_duration,
        "total_in_tokens": total_in,
        "total_out_tokens": total_out,
        "peak_concurrency": inflight_state["max"],
        "request_throughput_rps": req_tps,
        "output_throughput_tps": out_tps,
        "total_throughput_tps": tot_tps,
        "ttft_ms": {
            "mean": statistics.mean(ttfts) if ttfts else 0.0,
            "p50": percentile(ttfts, 0.50),
            "p90": percentile(ttfts, 0.90),
            "p99": percentile(ttfts, 0.99),
        },
        "tpot_ms": {
            "mean": statistics.mean(tpots) if tpots else 0.0,
            "p50": percentile(tpots, 0.50),
            "p90": percentile(tpots, 0.90),
            "p99": percentile(tpots, 0.99),
        },
        "itl_ms": {
            "mean": statistics.mean(itls) if itls else 0.0,
            "p50": percentile(itls, 0.50),
            "p90": percentile(itls, 0.90),
            "p99": percentile(itls, 0.99),
        },
        "e2el_s": {
            "mean": statistics.mean(e2els) if e2els else 0.0,
            "p50": percentile(e2els, 0.50),
            "p90": percentile(e2els, 0.90),
            "p99": percentile(e2els, 0.99),
        },
        "prefix_cache": prefix_summary,
        "server_metrics_before": m_before,
        "server_metrics_after": m_after,
        "windows": windows,
    }
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved detailed JSON report to {args.output_json}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="vLLM-style standalone online serving benchmark client for AgentX")
    p.add_argument("--base-url", default="http://127.0.0.1:18080")
    p.add_argument("--endpoint", default="/v1/completions")
    p.add_argument("--model", default="qwen35-0.8b")
    p.add_argument("--workload", default="workloads/agentx_128_ctx32k.jsonl")
    p.add_argument("--num-prompts", type=int, default=128)
    p.add_argument("--schedule", choices=["wave", "gamma", "trace"], default="wave")
    p.add_argument("--request-rate", type=float, default=1.2, help="Mean arrival QPS (inf for max burst)")
    p.add_argument("--burstiness", type=float, default=0.5, help="Gamma shape (1.0=Poisson, <1.0=bursty)")
    p.add_argument("--wave-amp", type=float, default=0.75, help="Wave amplitude (0.75 => 0.25x..1.75x QPS)")
    p.add_argument("--wave-cycles", type=float, default=2.0, help="Number of QPS surge/valley cycles")
    p.add_argument("--max-gap-s", type=float, default=3.0, help="Trace mode: clamp idle gaps to this many seconds")
    p.add_argument("--time-scale", type=float, default=0.05, help="Trace mode: timestamp scaling factor")
    p.add_argument("--max-concurrency", type=int, default=0, help="Optional client semaphore cap (0=unlimited)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--window-s", type=float, default=15.0, help="Time-series bucket size in seconds")
    p.add_argument("--timeout-s", type=float, default=600.0)
    p.add_argument("--keep-file-order", action="store_true", help="Do not sort workload by trace timestamp t")
    p.add_argument("--warmup", action="store_true", help="Send 1 tiny warmup request before timing")
    p.add_argument("--output-json", default="")
    args = p.parse_args()
    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
