"""Calibrates DSpark verify-row throughput (steps/s) on RTX 4060 Laptop and writes an SpsCostTable JSON."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics
import sys

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
_PYTHON_ROOT = str(Path(__file__).resolve().parents[1] / "python")
sys.path[:] = [p for p in sys.path if p != _SCRIPT_DIR]
if _PYTHON_ROOT in sys.path:
    sys.path.remove(_PYTHON_ROOT)
sys.path.insert(0, _PYTHON_ROOT)

import torch

from finfer import DSparkDraftModel, EngineBuilder, Qwen3
from finfer.speculative import DSparkBudgetPlanner, SpsCostTable

_TARGET_DIR = "/home/lzy/models/Qwen3-4B-NVFP4"
_DRAFT_DIR = "/home/lzy/models/Qwen3-4B-DSpark-block7"
_DEFAULT_OUT = Path(__file__).resolve().parents[1] / "profiles" / "dspark_qwen3_4b_rtx4060_sps.json"


class _MutableFixedPlanner:
    def __init__(self, tiers: tuple[int, ...]) -> None:
        self.tiers = tuple(tiers)
        self.budget = tiers[-1]

    def plan_batch_budget(self, histories) -> int:
        del histories
        return int(self.budget)


def _measure_rows(
    *,
    batch_size: int,
    row_counts: list[int],
    tiers: tuple[int, ...],
    prompt_len: int,
    warmup: int,
    iters: int,
) -> list[dict[str, float | int]]:
    gc.collect()
    torch.cuda.empty_cache()
    planner = _MutableFixedPlanner(tiers)
    engine = EngineBuilder(
        model=Qwen3(_TARGET_DIR, device="cuda"),
        draft_model=DSparkDraftModel(_DRAFT_DIR),
        draft_budget_planner=planner,
        draft_verify_mode="compact",
        max_batch=batch_size,
        max_seq_len=prompt_len + 256,
        max_prefill_tokens=max(64, prompt_len * batch_size),
        vram_budget_gb=5.5,
        enable_cuda_graph=True,
        cuda_graph_buckets=(batch_size,),
        enable_overlap=True,
    ).build()
    results: list[dict[str, float | int]] = []
    try:
        ex = engine.executor
        runner = ex.spec_runner
        assert runner is not None
        # Seed prefill once so KV pages exist and attention/KV metadata is valid.
        base_prompt = [785, 6722, 315, 9625, 374]
        prompt = (base_prompt * ((prompt_len // len(base_prompt)) + 1))[:prompt_len]
        for b in range(batch_size):
            engine.submit(
                [tok + b for tok in prompt],
                max_new_tokens=16,
                temperature=0.0,
                top_k=1,
                ignore_eos=True,
            )
        prefill_out = engine.step_with_outputs()
        assert prefill_out is not None
        hdr = ex.core.schedule_step(0, allow_mixed=False)
        assert hdr is not None
        plan_view = ex.plan_ring.view(hdr[0], hdr)
        ex.kv_store.apply_page_deltas(plan_view, ex.kv_pool)
        runner.configure_slot_limits(
            plan_view.req_slots.tolist(),
            [prompt_len + 1000] * batch_size,
            [True] * batch_size,
            reset_stopped=True,
        )
        runner.configure_slot_sampling(
            plan_view.req_slots.tolist(),
            [0.0] * batch_size,
            [1] * batch_size,
            [1.0] * batch_size,
            [0] * batch_size,
        )
        # Prime device state at prompt_len once, then keep resetting context_len cleanly per sweep.
        for rows in row_counts:
            planner.budget = int(rows)
            for i in range(warmup + iters):
                # Reset context_len every iteration via initial_state=True so KV positions stay within
                # pre-allocated prompt pages without exhausting sequence capacity.
                is_first = (i == 0)
                if is_first:
                    runner.device_state.context_len[:batch_size].fill_(prompt_len)
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                if i >= warmup:
                    ev_s.record()
                runner.launch_decode_device(
                    plan_view,
                    initial_state=True,
                    buf_idx=i & 1,
                    total_budget=int(rows),
                    defer_injection=False,
                )
                if i >= warmup:
                    ev_e.record()
                    ev_e.synchronize()
                    if i == warmup:
                        samples = [ev_s.elapsed_time(ev_e)]
                    else:
                        samples.append(ev_s.elapsed_time(ev_e))
            med_ms = statistics.median(samples)
            mean_ms = statistics.fmean(samples)
            sps = 1000.0 / med_ms
            graphed = (batch_size, int(rows), "compact") in runner._verify_forward_graphs
            results.append(
                {
                    "batch_size": batch_size,
                    "verify_rows": int(rows),
                    "median_ms": med_ms,
                    "mean_ms": mean_ms,
                    "steps_per_sec": sps,
                    "graphed": int(graphed),
                }
            )
            print(
                f"bs={batch_size} rows={rows:2d} graphed={graphed} "
                f"med={med_ms:.2f}ms mean={mean_ms:.2f}ms sps={sps:.2f}/s"
            )
        ex._abort_spec_steps([int(plan_view.step_id)])
    finally:
        engine.close()
        del engine
        gc.collect()
        torch.cuda.empty_cache()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=_DEFAULT_OUT)
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    rows_bs1 = _measure_rows(
        batch_size=1,
        row_counts=[1, 2, 3, 4, 5, 6, 7, 8],
        tiers=(1, 2, 3, 4, 5, 6, 7, 8),
        prompt_len=args.prompt_len,
        warmup=args.warmup,
        iters=args.iters,
    )
    rows_bs2 = _measure_rows(
        batch_size=2,
        row_counts=[12, 16],
        tiers=(2, 8, 12, 16),
        prompt_len=args.prompt_len,
        warmup=args.warmup,
        iters=args.iters,
    )

    all_rows = rows_bs1 + rows_bs2
    table = SpsCostTable(
        sample_batch_tokens=tuple(int(r["verify_rows"]) for r in all_rows),
        sample_steps_per_sec=tuple(round(float(r["steps_per_sec"]), 3) for r in all_rows),
        max_batch_tokens=16,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(0),
                "target_model": _TARGET_DIR,
                "draft_model": _DRAFT_DIR,
                "prompt_len": args.prompt_len,
                "sample_batch_tokens": list(table.sample_batch_tokens),
                "sample_steps_per_sec": list(table.sample_steps_per_sec),
                "max_batch_tokens": table.max_batch_tokens,
                "measurements": all_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved calibrated SPS table to {args.out}")


if __name__ == "__main__":
    main()
