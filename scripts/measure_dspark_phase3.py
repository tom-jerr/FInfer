"""Lightweight DSpark Phase 3 acceptance/throughput and host-sync measurement.

Examples:
  .venv/bin/python scripts/measure_dspark_phase3.py --max-new-tokens 24
  nsys profile --trace=cuda --capture-range=cudaProfilerApi --stats=true \\
      -o /tmp/dspark_p3 .venv/bin/python scripts/measure_dspark_phase3.py \\
      --max-new-tokens 8 --cases compact_budget4_overlap --profile-range
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
_PYTHON_ROOT = str(Path(__file__).resolve().parents[1] / "python")
sys.path[:] = [p for p in sys.path if p != _SCRIPT_DIR]
if _PYTHON_ROOT in sys.path:
    sys.path.remove(_PYTHON_ROOT)
sys.path.insert(0, _PYTHON_ROOT)

import torch

from finfer import DSparkDraftModel, EngineBuilder, Qwen3

_TARGET_DIR = "/home/lzy/models/Qwen3-4B-NVFP4"
_DRAFT_DIR = "/home/lzy/models/Qwen3-4B-DSpark-block7"
_PROMPT = [785, 6722, 315, 9625, 374]


class FixedBudgetPlanner:
    def __init__(self, budget: int) -> None:
        self.budget = int(budget)

    def plan_batch_budget(self, histories) -> int:
        del histories
        return self.budget


def _build(*, draft: bool, planner_budget: int | None, verify_mode: str):
    kwargs = dict(
        model=Qwen3(_TARGET_DIR, device="cuda"),
        max_batch=1,
        max_seq_len=64,
        max_prefill_tokens=32,
        vram_budget_gb=5.5,
    )
    if draft:
        kwargs.update(
            draft_model=DSparkDraftModel(_DRAFT_DIR),
            draft_budget_planner=(
                None
                if planner_budget is None
                else FixedBudgetPlanner(planner_budget)
            ),
            draft_verify_mode=verify_mode,
        )
    else:
        kwargs.update(
            enable_cuda_graph=False,
            enable_overlap=False,
            enable_mixed_batch=False,
        )
    return EngineBuilder(**kwargs).build()


def _run_case(
    label: str,
    *,
    draft: bool,
    overlap: bool,
    planner_budget: int | None,
    verify_mode: str,
    max_new_tokens: int,
    profile_range: bool,
) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    engine = _build(
        draft=draft, planner_budget=planner_budget, verify_mode=verify_mode
    )
    try:
        ex = engine.executor
        runner = ex.spec_runner
        if profile_range:
            # Warm JIT/kernels outside the profiled range so the trace shows
            # steady-state decode host syncs only.
            warm_rid, _, _ = engine.submit(
                _PROMPT,
                max_new_tokens=2,
                temperature=0.0,
                top_k=1,
                ignore_eos=True,
            )
            while (
                engine.live_requests() > 0
                or ex._pending_spec_decode is not None
            ):
                res = (
                    engine.step_overlap_with_outputs()
                    if overlap
                    else engine.step_with_outputs()
                )
                assert res is not None
            assert len(engine.outputs(warm_rid).token_ids) == 2
        rid, _, _ = engine.submit(
            _PROMPT,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=1,
            ignore_eos=True,
        )
        start = time.perf_counter()
        first_res = (
            engine.step_overlap_with_outputs()
            if overlap
            else engine.step_with_outputs()
        )
        assert first_res is not None
        prefill_tokens = sum(1 for r, _t, _f in first_res if int(r) == int(rid))
        if profile_range:
            torch.cuda.cudart().cudaProfilerStart()
        decode_emitted = 0
        loop_calls = 0
        read_count = 0
        verify_rows: list[int] = []
        verify_lens: list[list[int]] = []
        margin_mins: list[float] = []
        last_margins_obj = (
            runner.last_verify_margins if runner is not None else None
        )
        while engine.live_requests() > 0 or ex._pending_spec_decode is not None:
            res = (
                engine.step_overlap_with_outputs()
                if overlap
                else engine.step_with_outputs()
            )
            assert res is not None
            loop_calls += 1
            decode_emitted += sum(
                1 for r, _t, _f in res if int(r) == int(rid)
            )
            if (
                runner is not None
                and runner.last_verify_margins is not last_margins_obj
            ):
                last_margins_obj = runner.last_verify_margins
                read_count += 1
                verify_rows.append(int(runner.last_total_verify_rows))
                verify_lens.append(list(runner.last_verify_lens))
                margin_mins.append(float(runner.last_verify_margin_min))
        elapsed = time.perf_counter() - start
        if profile_range:
            torch.cuda.cudart().cudaProfilerStop()
        tokens = engine.outputs(rid).token_ids
        decode_steps = read_count if runner is not None else loop_calls
        result = {
            "case": label,
            "tokens": len(tokens),
            "prefill_tokens": int(prefill_tokens),
            "decode_tokens": int(decode_emitted),
            "loop_calls": int(loop_calls),
            "decode_steps": int(decode_steps),
            "accepted_tokens_per_step": (
                round(decode_emitted / decode_steps, 3)
                if decode_steps
                else 0.0
            ),
            "verify_rows_total": int(sum(verify_rows)),
            "verify_rows_per_step": (
                round(sum(verify_rows) / len(verify_rows), 3)
                if verify_rows
                else 0.0
            ),
            "verify_lens_last": verify_lens[-1] if verify_lens else None,
            "min_verify_margin": min(margin_mins) if margin_mins else None,
            "elapsed_s": round(elapsed, 4),
            "tokens_per_s": round(len(tokens) / elapsed, 2),
        }
        assert engine.live_requests() == 0
        assert engine.active_pages() == 0
        assert ex.core.leaked_pages() == 0
        return result
    finally:
        engine.close()
        del engine
        gc.collect()
        torch.cuda.empty_cache()


_CASES = {
    "baseline": dict(draft=False, overlap=False, planner_budget=None, verify_mode="compact"),
    "verify_all_sync": dict(draft=True, overlap=False, planner_budget=None, verify_mode="compact"),
    "verify_all_overlap": dict(draft=True, overlap=True, planner_budget=None, verify_mode="compact"),
    "compact_budget4_sync": dict(draft=True, overlap=False, planner_budget=4, verify_mode="compact"),
    "compact_budget4_overlap": dict(draft=True, overlap=True, planner_budget=4, verify_mode="compact"),
    "compact_budget1_sync": dict(draft=True, overlap=False, planner_budget=1, verify_mode="compact"),
    "cap_budget4_sync": dict(draft=True, overlap=False, planner_budget=4, verify_mode="cap-accept"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument(
        "--cases",
        default=",".join(_CASES),
        help="comma-separated case names (default: all)",
    )
    parser.add_argument("--profile-range", action="store_true")
    args = parser.parse_args()
    selected = [c.strip() for c in args.cases.split(",") if c.strip()]
    for label in selected:
        if label not in _CASES:
            raise SystemExit(f"unknown case {label!r}; choices: {list(_CASES)}")
        result = _run_case(
            label,
            max_new_tokens=args.max_new_tokens,
            profile_range=args.profile_range,
            **_CASES[label],
        )
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
