# Engine Task Contract Template

- **Task ID**: `<engine_task_slug>`
- **Allowed Edit Paths**: `<e.g. server/common/scheduler.cpp>`
- **Immutable Paths**: `scripts/bench_serving.py`, `tests/`, `workloads/`, protocol/SSE validators.

## Anti-Special-Case & Evaluation Gates
1. **Contract Lock**: Touching any immutable path is an automatic `HARD REJECT`.
2. **Workload Split**:
   - **Public Dev**: Agent-visible workloads for iteration.
   - **Hidden Holdout**: Judge-only seeds, QPS waves, and prefix-hit distributions (0% / 30% / 85%). Dev gain without Holdout gain = overfit rejection.
   - **Adversarial / Chaos**: Mid-stream client disconnects, OOM-edge bursts, 0%-hit cold requests mixed with 90%-hit hot stream, Worker timeout/crash injection.
3. **Sim-to-Real Sweep**: Scheduling/cache changes must show smooth Pareto improvement across `finfer-sim` parameter sweeps (not a single-point spike).
4. **Semantic Equivalence**: `temperature=0` output token IDs match baseline, 100% request success, valid UTF-8 SSE, zero KV/state leaks on disconnect.
5. **Complexity Budget**: Checked by `kda/judge/check_contract.py` (Net LOC, added branches, zero model/workload magic constants in `server/common/` or `src/runtime/`).
6. **Humanize/Codex Judge**: Independent review using `kda/judge/judge_prompt_engine.md` must return `VERDICT: PASS`.
