# FInfer KDA + Humanize (Codex) Judge Framework

Lightweight Kernel Design Agents (`NVlabs/kda` + `BBuf/KDA-Pilot`) & Humanize RLCR-style independent Judge workflow tailored for FInfer's pure C++20 + CUDA stack.

## Directory Layout

```text
kda/
  README.md
  templates/
    kernel_contract.md        # Contract template for GPU kernels
    engine_contract.md        # Contract template for serving/scheduler/IPC tasks
  judge/
    check_contract.py         # Deterministic static gate (path locks, complexity, magic numbers)
    judge_prompt_kernel.md    # Anti-reward-hacking rubric for kernel Judge
    judge_prompt_engine.md    # Anti-special-case rubric for engine Judge
    run_judge.sh              # Runs check_contract.py + codex exec read-only Judge
  kernels/
    <op_slug>/                # Isolated per-kernel optimization workspace
      contract.json           # Machine-readable path locks & complexity budgets
      prompt.md               # Filled Task Contract
      baseline/               # Frozen baseline implementation
      solution/               # Candidate implementation (only editable code dir)
      bench/                  # Immutable symmetric benchmark + correctness + regression harness
      profile/                # Per-run NCU reports & helper outputs
      docs/                   # draft.md, plan.md, results.md, candidates.jsonl, judge_report.md
  engine/
    <task_slug>/              # Isolated per-engine optimization workspace
```

## Minimal Loop

1. Create a task folder from `templates/kernel_contract.md` or `templates/engine_contract.md` + `contract.json`.
2. Profile baseline first (`third_party/ncu-report-skill/SKILL.md` + `docs/ncu_sm89_wsl2.md` for kernels; `/v1/profile-ops` + `finfer-sim` for engine).
3. Write `docs/draft.md` and `docs/plan.md` before editing `solution/`.
4. Implement one candidate at a time, run `bench/` (production shapes + canonical regression grid), record in `docs/results.md` & `docs/candidates.jsonl`.
5. Run the independent Judge:
   ```bash
   ./kda/judge/run_judge.sh kda/kernels/<op_slug> kernel
   # or for engine tasks:
   ./kda/judge/run_judge.sh kda/engine/<task_slug> engine
   ```
6. Fix any `BLOCKER` or `MAJOR` findings from `docs/judge_report.md` and re-judge until `VERDICT: PASS`.
7. Update `OPTIMIZATION_LOG.md` at repo root.
