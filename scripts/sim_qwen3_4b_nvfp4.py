#!/usr/bin/env python3
"""Price recorded V2 plans and replay the same closed-loop sessions in NVIDIA AISim."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
from statistics import mean, median


@dataclass(frozen=True)
class Rates:
    dram: float  # GB/s
    bf16: float  # dense TFLOP/s
    fp8: float
    fp32: float = 14.56128  # 3072 lanes × 2 FLOP/FMA × 2.37 GHz

    def time_us(self, flops: int, traffic: int, math_rate: float) -> float:
        return max(flops / (math_rate * 1e6), traffic / (self.dram * 1e3))


@dataclass(frozen=True)
class Model:
    layers: int
    hidden: int
    intermediate: int
    q_dim: int
    kv_dim: int
    vocab: int

    @classmethod
    def load(cls, config: Path) -> Model:
        c = json.loads(config.read_text())
        return cls(c["num_hidden_layers"], c["hidden_size"], c["intermediate_size"],
                   c["num_attention_heads"] * c["head_dim"],
                   c["num_key_value_heads"] * c["head_dim"], c["vocab_size"])

    def shapes(self) -> dict[str, tuple[int, int]]:
        return {
            "qkv_proj": (self.q_dim + 2 * self.kv_dim, self.hidden),
            "o_proj": (self.hidden, self.q_dim),
            "gate_up_proj": (2 * self.intermediate, self.hidden),
            "down_proj": (self.hidden, self.intermediate),
        }

    @property
    def head_weight(self) -> int:
        return 2 * self.vocab * self.hidden

    @property
    def projection_weights(self) -> int:
        return self.layers * sum(n * k * 9 // 16 + 4 for n, k in self.shapes().values())

    def kv_bytes(self, element: int) -> int:
        return self.layers * 2 * self.kv_dim * element


@dataclass(frozen=True)
class Calibration:
    rates: Rates
    linears: dict[str, dict[int, float]]
    prefill_attn_rates: dict[int, float]
    decode_attn_bw: dict[int, dict[int, float]]

    @classmethod
    def load(cls, path: Path, model: Model) -> Calibration:
        log = path.read_text()
        bw = float(re.search(r"Bandwidth Ceiling: ([\d.]+)", log)[1])
        bf16, fp8 = map(float, re.search(r"BF16=([\d.]+) TFLOPS \| FP8=([\d.]+)", log).groups())
        linears = defaultdict(dict)
        decode = {1: defaultdict(list), 2: defaultdict(list)}
        prefill = {1: [], 2: []}
        prefill_section = False
        for row in log.splitlines():
            if row.startswith("================ PREFILL"):
                prefill_section = True
            cols = row.split("|")
            shape = cols[0].split()
            if len(cols) < 3 or not shape:
                continue
            if shape[0] in model.shapes():
                linears[shape[0]][int(shape[1])] = float(cols[1].split()[1])
            elif shape[0].isdigit():
                b, q_or_kv, *kv = map(int, shape)
                bf_us, fp_us, *_ = cols[1].split()
                if prefill_section:
                    pairs = b * (q_or_kv * kv[0] - q_or_kv * (q_or_kv - 1) // 2)
                    prefill[1].append(pairs * 4 * model.q_dim / (float(fp_us) * 1e6))
                    prefill[2].append(pairs * 4 * model.q_dim / (float(bf_us) * 1e6))
                else:
                    for element, us in ((1, fp_us), (2, bf_us)):
                        decode[element][b].append(2 * model.kv_dim * element * b * q_or_kv
                                                  / (float(us) * 1e3))
        return cls(Rates(bw, bf16, fp8), dict(linears),
                   {e: median(values) for e, values in prefill.items()},
                   {e: {b: mean(values) for b, values in data.items()}
                    for e, data in decode.items()})


def interpolate(points: dict[int, float], x: int, *, linear_tail: bool = False) -> float:
    keys = sorted(points)
    if x <= keys[0]:
        return points[keys[0]]
    for lo, hi in zip(keys, keys[1:]):
        if x <= hi:
            return points[lo] + (points[hi] - points[lo]) * (x - lo) / (hi - lo)
    return points[keys[-1]] * (x / keys[-1] if linear_tail else 1)


def price(step: dict, model: Model, element: int, rates: Rates,
          calibration: Calibration | None = None) -> dict[str, float]:
    q, kv = step["q"], step["kv"]
    m, logits = step["weight_rows"], step["logits_rows"]
    decode = step["step_mode"] == 2
    pairs = sum(qi * ki - qi * (qi - 1) // 2 for qi, ki in zip(q, kv, strict=True))
    kv_read = sum(kv) * model.kv_bytes(element)
    kv_write = sum(q) * model.kv_bytes(element)
    projections = 0.0
    act_bytes = 0
    for op, (n, k) in model.shapes().items():
        weight = n * k * 9 // 16 + 4
        activation = m * (k + 2 * n)
        math_rate = 2 * rates.fp32 if m <= 4 else rates.fp8
        ideal = rates.time_us(2 * m * n * k, weight + activation, math_rate)
        projections += model.layers * (
            interpolate(calibration.linears[op], m, linear_tail=True) if calibration else ideal
        )
        act_bytes += model.layers * activation
    attn_flops = 4 * model.layers * model.q_dim * pairs
    attn_rate = rates.bf16 if element == 2 else rates.fp32 if decode else rates.fp8
    attention = rates.time_us(attn_flops, kv_read + 4 * model.layers * model.q_dim * sum(q), attn_rate)
    if calibration and decode:
        # The GPU plan's decode padding adds one scratch token for each inactive row.
        bw = interpolate(calibration.decode_attn_bw[element], m)
        attention = max(attention, (kv_read + (m - len(q)) * model.kv_bytes(element)) / (bw * 1e3))
    elif calibration:
        attention = max(attention, attn_flops / (calibration.prefill_attn_rates[element] * 1e6))
    head_flops = logits * model.head_weight
    head = rates.time_us(head_flops, model.head_weight + 2 * logits * (model.hidden + model.vocab), rates.bf16)
    append = kv_write / (rates.dram * 1e3)
    return dict(projections_us=projections, attention_us=attention, lm_head_us=head,
                kv_write_us=append, kv_read_bytes=kv_read, kv_write_bytes=kv_write,
                linear_activation_bytes=act_bytes, attention_flops=attn_flops,
                total_us=projections + attention + head + append)


def select_trial(trace: dict, entries: int, trial: int) -> tuple[list[dict], list[dict]]:
    if entries < 1 or trial < 1:
        raise ValueError("each trial must contain successful requests and use a positive index")
    offset = (trial - 1) * entries
    trial_requests = trace["requests"][offset:offset + entries]
    if len(trial_requests) != entries:
        raise ValueError(f"trial {trial} lacks {entries} submitted requests")
    start = trial_requests[0]["at_ns"]
    next_offset = offset + entries
    end = trace["requests"][next_offset]["at_ns"] if next_offset < len(trace["requests"]) else float("inf")
    return trial_requests, [s for s in trace["steps"] if start <= s["at_ns"] < end]


def mooncake_requests(prompts: dict, requests: list[dict], generated: dict) -> list[dict]:
    by_prompt = defaultdict(list)
    for req in reversed(requests):
        by_prompt[tuple(req["prompt_tokens"])].append(req)
    blocks = {}
    rows = []
    for session, turns in prompts.items():
        for turn, tokens in enumerate(turns, 1):
            matches = by_prompt[tuple(tokens)]
            if not matches:
                raise ValueError(f"no engine prompt matched {session}, turn {turn}")
            req = matches.pop()
            output_tokens = len(generated[str(req["id"])])
            hashes = [blocks.setdefault(tuple(tokens[i:i + 16]), len(blocks) + 1)
                      for i in range(0, len(tokens), 16)]
            rows.append(dict(request_id=f"{session}-{turn}", session_id=session,
                             input_length=len(tokens), output_length=output_tokens,
                             hash_ids=hashes, delay_ms=0))
    if len(rows) != len(requests):
        raise ValueError("session map and engine trace have different request counts")
    return rows


def upstream(output: Path, rows: list[dict], page_count: int, concurrency: int,
             priced: dict) -> None:
    from aisim import _runtime

    workload = output / "mooncake.jsonl"
    workload.write_text("".join(json.dumps(row) + "\n" for row in rows))
    for mode, phase in priced.items():
        timing = dict(type="fixed", prefill_ms=phase["prefill"]["mean_ms"],
                      decode_ms=phase["decode"]["mean_ms"])
        rank = dict(backend="sglang", num_gpu_blocks=page_count, block_size=16,
                    max_model_len=2048, max_num_seqs=8, max_num_batched_tokens=2048,
                    enable_prefix_caching=True, enable_chunked_prefill=True,
                    timing_model=timing)
        spec = dict(topology=dict(kind="aggregated", workers=dict(initial_workers=1)),
                    engine=dict(rank=rank), requests=[], max_in_flight=concurrency)
        traffic = dict(source_type="trace", load_type="concurrency", trace_format="mooncake",
                       trace_path=str(workload.resolve()), trace_block_size=16,
                       replay_concurrency=concurrency)
        payload = json.dumps(dict(spec=spec, traffic=traffic), indent=2)
        (output / f"{mode}-aisim-input.json").write_text(payload + "\n")
        result = json.loads(_runtime.run_replay_json(payload))
        (output / f"{mode}-aisim.json").write_text(json.dumps(result, indent=2) + "\n")
        if (result["completed_requests"] != len(rows)
                or result["total_output_tokens"] != sum(row["output_length"] for row in rows)):
            raise RuntimeError(f"AISim did not complete the workload in {mode}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--benchmark", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--microbench", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--trial", type=int, default=1)
    ap.add_argument("--prefill-host-ms", type=float, default=0,
                    help="Additional serial host cost for the kernel-calibrated sensitivity run")
    ap.add_argument("--roofline-only", action="store_true")
    args = ap.parse_args()
    if not 0 <= args.prefill_host_ms < float("inf"):
        ap.error("--prefill-host-ms must be finite and nonnegative")
    model = Model.load(args.config)
    trace, bench, prompts = [json.loads(p.read_text()) for p in (args.trace, args.benchmark, args.prompts)]
    if bench["aggregate"]["turns_error"]:
        raise ValueError("benchmark must complete all turns")
    requests, steps = select_trial(trace, bench["aggregate"]["turns_ok"], args.trial)
    generated = sum(len(trace["generated"][str(r["id"])]) for r in requests)
    element = trace["kv_bytes_per_element"]
    calibration = Calibration.load(args.microbench, model)
    peak = Rates(256.0, 58.24512, 116.49024)
    reference = {
        "physical": (peak, None),
        "sustained": (calibration.rates, None),
        "kernel_calibrated": (calibration.rates, calibration),
    }
    priced = {}
    for name, (rates, selected) in reference.items():
        elapsed = []
        summary = {}
        for phase, predicate in (("decode", lambda s: s["step_mode"] == 2),
                                 ("prefill", lambda s: s["step_mode"] != 2)):
            costs = [price(s, model, element, rates, selected) for s in steps if predicate(s)]
            totals = {k: sum(cost[k] for cost in costs) for k in costs[0]} if costs else {"total_us": 0.0}
            elapsed.append(totals["total_us"])
            summary[phase] = dict(steps=len(costs), mean_ms=totals["total_us"] / len(costs) / 1e3 if costs else 0,
                                  **totals)
        summary["frozen_schedule_output_tok_s"] = generated * 1e6 / sum(elapsed)
        priced[name] = summary
    if args.prefill_host_ms:
        kernel = priced["kernel_calibrated"]
        prefill = kernel["prefill"].copy()
        prefill["host_us"] = args.prefill_host_ms * 1e3 * prefill["steps"]
        prefill["total_us"] += prefill["host_us"]
        prefill["mean_ms"] += args.prefill_host_ms
        duration_us = prefill["total_us"] + kernel["decode"]["total_us"]
        priced["kernel_with_prefill_host"] = dict(
            prefill=prefill, decode=kernel["decode"],
            frozen_schedule_output_tok_s=generated * 1e6 / duration_us,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    generated_rate = generated / bench["elapsed_s"]
    report = dict(engine=bench["engine"], trial=args.trial, input_tokens=sum(len(r["prompt_tokens"]) for r in requests),
                  logical_input_range=[min(len(r["prompt_tokens"]) for r in requests),
                                       max(len(r["prompt_tokens"]) for r in requests)],
                  generated_tokens=generated, generated_tok_s=generated_rate,
                  http=bench["aggregate"], plan_modes=Counter(s["step_mode"] for s in steps),
                  plan_batch=Counter(len(s["q"]) for s in steps),
                  scheduled_rows=sum(sum(s["q"]) for s in steps),
                  projection_rows=sum(s["weight_rows"] for s in steps),
                  weight_bytes=dict(projections=model.projection_weights, lm_head=model.head_weight),
                  kv_bytes_per_token=model.kv_bytes(element), pages=trace["num_pages"],
                  physical_rates=vars(peak), sustained_rates=vars(calibration.rates),
                  physical_weight_only_ms=(model.projection_weights + model.head_weight - (32 << 20))
                  / (peak.dram * 1e6), estimates=priced)
    (args.output / "roofline.json").write_text(json.dumps(report, indent=2) + "\n")
    if not args.roofline_only:
        rows = mooncake_requests(prompts, requests, trace["generated"])
        upstream(args.output, rows, trace["num_pages"], bench["concurrency"], priced)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
