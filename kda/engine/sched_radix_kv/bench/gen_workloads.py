#!/usr/bin/env python3
"""Generate QPS-driven Dev, Holdout, Chaos, and Sweep JSONL traces for finfer-sim.

Uses the exact Gamma / multi-phase QPS Wave arrival model from scripts/bench_serving.py.
"""

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List

PAGE_TOKENS = 16  # matches finfer-sim default page_tokens


def build_arrival_us(
    n: int,
    mode: str,
    qps: float,
    burstiness: float,
    wave_amp: float,
    wave_cycles: float,
    seed: int,
) -> List[int]:
    if n <= 0:
        return []
    rng = random.Random(seed)
    shape = max(0.05, burstiness)
    cur = 0.0
    out = [0]
    for i in range(1, n):
        if mode == "wave":
            progress = i / max(1, n - 1)
            mod = 1.0 - wave_amp * math.cos(2.0 * math.pi * wave_cycles * progress)
            inst_qps = max(0.25 * qps, qps * mod)
        else:
            inst_qps = qps
        mean_dt = 1.0 / inst_qps
        dt = rng.gammavariate(shape, mean_dt / shape)
        cur += dt
        out.append(int(round(cur * 1e6)))
    return out


def expand_agentx_to_sim_trace(
    agentx_path: Path,
    mode: str,
    qps: float,
    burstiness: float,
    wave_amp: float,
    wave_cycles: float,
    seed: int,
    limit: int = 128,
) -> List[Dict[str, Any]]:
    rows = []
    with agentx_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    rows.sort(key=lambda r: (float(r.get("t", 0.0)), int(r.get("req_idx", 0))))
    arrivals = build_arrival_us(len(rows), mode, qps, burstiness, wave_amp, wave_cycles, seed)

    # Convert 64-tok agentx hash_ids into 16-tok finfer-sim block_hashes
    # preserving exact cross-request & intra-session prefix sharing.
    out = []
    prev_session_len: Dict[int, int] = {}
    for i, r in enumerate(rows):
        sid = int(r["session_idx"])
        in_tok = max(16, int(r["in_tokens"]))
        out_tok = max(1, int(r["out_tokens"]))
        # Expand each 64-tok hash into 4 deterministic 16-tok block hashes
        hashes: List[int] = []
        for h64 in r["hash_ids"]:
            base = ((sid * 1000003) ^ (int(h64) * 2654435761)) & 0xFFFFFFFF
            for sub in range(4):
                hashes.append(((base << 4) | sub) + 1)
        need_blocks = in_tok // PAGE_TOKENS
        hashes = hashes[:need_blocks]
        prev_len = prev_session_len.get(sid, 0)
        hist_boundary = min(prev_len, (in_tok // PAGE_TOKENS) * PAGE_TOKENS)
        if hist_boundary >= in_tok:
            hist_boundary = max(0, ((in_tok - 1) // PAGE_TOKENS) * PAGE_TOKENS)
        prev_session_len[sid] = (in_tok // PAGE_TOKENS) * PAGE_TOKENS

        out.append(
            {
                "id": i + 1,
                "arrival_us": arrivals[i],
                "session_id": sid + 1,
                "prompt_tokens": in_tok,
                "output_tokens": out_tok,
                "history_boundary_tokens": hist_boundary,
                "block_hashes": hashes,
            }
        )
    return out


def gen_synthetic_workload(
    n: int,
    mode: str,
    qps: float,
    burstiness: float,
    sharing_ratio: float,
    num_shared_templates: int,
    prompt_range: tuple[int, int],
    out_range: tuple[int, int],
    seed: int,
    cold_fraction: float = 0.0,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    arrivals = build_arrival_us(n, mode, qps, burstiness, 0.65, 1.5, seed)
    # Build shared prefix block pools (templates)
    templates: List[List[int]] = []
    for t in range(max(1, num_shared_templates)):
        templates.append([(t + 1) * 100000 + b + 1 for b in range(512)])

    out = []
    unique_salt = 10_000_000 + seed * 100_000
    for i in range(n):
        in_tok = rng.randint(prompt_range[0], prompt_range[1])
        in_tok = max(32, (in_tok // PAGE_TOKENS) * PAGE_TOKENS)
        out_tok = rng.randint(out_range[0], out_range[1])
        n_blocks = in_tok // PAGE_TOKENS

        is_cold = (rng.random() < cold_fraction) or (sharing_ratio <= 0.0)
        if is_cold:
            shared_blocks = 0
            sid = 50_000 + i
            hashes = [unique_salt + i * 1000 + b for b in range(n_blocks)]
        else:
            tmpl_id = rng.randrange(len(templates))
            sid = tmpl_id + 1
            shared_blocks = min(n_blocks - 1, max(1, int(round(n_blocks * sharing_ratio))))
            hashes = templates[tmpl_id][:shared_blocks] + [
                unique_salt + i * 1000 + b for b in range(n_blocks - shared_blocks)
            ]

        hist_boundary = shared_blocks * PAGE_TOKENS
        out.append(
            {
                "id": i + 1,
                "arrival_us": arrivals[i],
                "session_id": sid,
                "prompt_tokens": in_tok,
                "output_tokens": out_tok,
                "history_boundary_tokens": hist_boundary,
                "block_hashes": hashes,
            }
        )
    return out


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    agentx = repo_root / "workloads" / "agentx_128_ctx32k.jsonl"
    out_dir = Path(__file__).resolve().parents[1] / "workloads"

    # Public Dev
    write_jsonl(
        out_dir / "dev_agentx_wave_qps2.jsonl",
        expand_agentx_to_sim_trace(agentx, "wave", 2.0, 0.5, 0.65, 1.5, seed=42),
    )
    write_jsonl(
        out_dir / "dev_chat_burst_qps6.jsonl",
        gen_synthetic_workload(
            n=96, mode="gamma", qps=6.0, burstiness=0.4, sharing_ratio=0.60,
            num_shared_templates=6, prompt_range=(256, 2048), out_range=(48, 160), seed=42,
        ),
    )

    # Hidden Holdout (different seeds, QPS, and sharing regimes: 0%, 30%, 85%, real AgentX)
    write_jsonl(
        out_dir / "holdout_agentx_wave_s101.jsonl",
        expand_agentx_to_sim_trace(agentx, "wave", 3.0, 0.35, 0.70, 2.0, seed=101),
    )
    write_jsonl(
        out_dir / "holdout_cold_0pct_qps4.jsonl",
        gen_synthetic_workload(
            n=80, mode="gamma", qps=4.0, burstiness=0.6, sharing_ratio=0.0,
            num_shared_templates=1, prompt_range=(256, 2048), out_range=(48, 160), seed=202,
        ),
    )
    write_jsonl(
        out_dir / "holdout_mixed_30pct_qps5.jsonl",
        gen_synthetic_workload(
            n=96, mode="wave", qps=5.0, burstiness=0.5, sharing_ratio=0.30,
            num_shared_templates=8, prompt_range=(128, 3072), out_range=(32, 192), seed=303,
        ),
    )
    write_jsonl(
        out_dir / "holdout_hot_85pct_qps8.jsonl",
        gen_synthetic_workload(
            n=112, mode="gamma", qps=8.0, burstiness=0.45, sharing_ratio=0.85,
            num_shared_templates=4, prompt_range=(512, 3072), out_range=(32, 128), seed=404,
        ),
    )

    # Adversarial / Chaos
    write_jsonl(
        out_dir / "chaos_starvation_cold_in_hot.jsonl",
        gen_synthetic_workload(
            n=100, mode="gamma", qps=9.0, burstiness=0.3, sharing_ratio=0.85,
            num_shared_templates=3, prompt_range=(512, 2048), out_range=(64, 160),
            seed=505, cold_fraction=0.15,
        ),
    )
    write_jsonl(
        out_dir / "chaos_kv_pressure_surge.jsonl",
        gen_synthetic_workload(
            n=96, mode="gamma", qps=12.0, burstiness=0.25, sharing_ratio=0.50,
            num_shared_templates=10, prompt_range=(512, 3072), out_range=(128, 320), seed=606,
        ),
    )

    # 24-point parameter sweep (qps x burst x sharing)
    sweep_dir = out_dir / "sweep"
    idx = 0
    for qps in (1.0, 2.0, 4.0, 8.0):
        for burst in (0.3, 1.0):
            for share in (0.0, 0.5, 0.85):
                idx += 1
                name = f"sweep_q{int(qps)}_b{int(burst*10)}_s{int(share*100)}.jsonl"
                write_jsonl(
                    sweep_dir / name,
                    gen_synthetic_workload(
                        n=64, mode="gamma", qps=qps, burstiness=burst, sharing_ratio=share,
                        num_shared_templates=5, prompt_range=(256, 2048), out_range=(48, 144),
                        seed=700 + idx,
                    ),
                )

    print(f"Generated Dev(2) + Holdout(4) + Chaos(2) + Sweep(24) traces in {out_dir}")


if __name__ == "__main__":
    main()
