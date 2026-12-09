#!/usr/bin/env python3
"""Immutable evaluation harness for sched_radix_kv using finfer-sim."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List


def run_sim(sim_bin: Path, profile: Path, trace: Path, chunk: int, max_seqs: int) -> Dict[str, Any]:
    cmd = [
        str(sim_bin),
        "--model", "qwen35-0.8b",
        "--profile", str(profile),
        "--trace", str(trace),
        "--chunk", str(chunk),
        "--max-seqs", str(max_seqs),
        "--json",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run", help="Label for output JSON")
    ap.add_argument("--sweep", action="store_true", help="Also run 24-point parameter sweep")
    ap.add_argument("--out", default="", help="Optional path to save JSON results")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--max-seqs", type=int, default=32)
    args = ap.parse_args()

    task_dir = Path(__file__).resolve().parents[1]
    repo_root = task_dir.parents[2]
    sim_bin = repo_root / "build" / "finfer-sim"
    profile = repo_root / "profiles" / "rtx4060_laptop_sm89_calibrated.json"
    wl_dir = task_dir / "workloads"

    groups = {
        "dev": [
            "dev_agentx_wave_qps2.jsonl",
            "dev_chat_burst_qps6.jsonl",
        ],
        "holdout": [
            "holdout_agentx_wave_s101.jsonl",
            "holdout_cold_0pct_qps4.jsonl",
            "holdout_mixed_30pct_qps5.jsonl",
            "holdout_hot_85pct_qps8.jsonl",
        ],
        "chaos": [
            "chaos_starvation_cold_in_hot.jsonl",
            "chaos_kv_pressure_surge.jsonl",
        ],
    }

    results: Dict[str, Any] = {"tag": args.tag, "runs": {}, "sweep": {}}
    print(f"=== finfer-sim Engine Benchmark ({args.tag}) ===")
    print(f"{'Workload':30s} | {'Comp/Rej':8s} | {'Tok/s':7s} | {'Hit%':6s} | {'Evict':5s} | {'TTFT p50/p99 (ms)':19s} | {'TPOT p50/p99 (ms)':19s}")
    print("-" * 112)

    for grp, names in groups.items():
        for name in names:
            r = run_sim(sim_bin, profile, wl_dir / name, args.chunk, args.max_seqs)
            key = name.replace(".jsonl", "")
            results["runs"][key] = {"group": grp, **r}
            print(
                f"{key:30s} | {r['completed_requests']:3d}/{r['rejected_requests']:<4d} | "
                f"{r['output_tok_per_s']:7.1f} | {100.0*r['prefix_hit_rate']:5.1f}% | "
                f"{r['evictions']:5d} | {r['ttft_p50_ms']:8.1f}/{r['ttft_p99_ms']:9.1f} | "
                f"{r['tpot_p50_ms']:8.2f}/{r['tpot_p99_ms']:9.2f}"
            )

    holdout_toks = [
        r["output_tok_per_s"]
        for r in results["runs"].values()
        if r.get("group") == "holdout" and r.get("output_tok_per_s", 0) > 0
    ]
    if holdout_toks:
        geomean = math.exp(sum(math.log(x) for x in holdout_toks) / len(holdout_toks))
        print(f"SCORE holdout_geomean_tok_s: {geomean:.3f}")

    if args.sweep:
        sweep_dir = wl_dir / "sweep"
        for p in sorted(sweep_dir.glob("*.jsonl")):
            r = run_sim(sim_bin, profile, p, args.chunk, args.max_seqs)
            results["sweep"][p.stem] = r
        print(f"Completed {len(results['sweep'])} sweep points.")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"Saved results to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
