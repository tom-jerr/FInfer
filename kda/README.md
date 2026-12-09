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
    gate.py                   # Authoritative JSON gate (check_contract + build/bench + metric regex)
    judge_prompt_kernel.md    # Anti-reward-hacking rubric for kernel Judge
    judge_prompt_engine.md    # Anti-special-case rubric for engine Judge
    run_judge.sh              # Manual fallback: runs check_contract.py + codex exec read-only Judge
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

## Flow control (Humanize)

The `.hmz/flows/kda/` flow replaces manual multi-turn orchestration with [Humanize (`hmz`)](https://github.com/humanfia/humanize) backed by FInfer's deterministic `kda/judge/gate.py`:

| Humanize component | KDA use |
| --- | --- |
| fresh `spawn()` | Ralph turns |
| `flame_chase` alternation + quotas | `chase` |
| `rlar` actor/reviewer + `output_schema` | `review` |
| `on_stop` block | mechanical gate |
| `Budget` | external stop |
| `ctx.state` / resumable | `--resume` |

### Install

```bash
uv tool install hmz
export PATH="$HOME/.local/bin:$PATH"
```

> **Note (WSL harness routing):** The Windows `claude` CLI shim under `/mnt/c/...` does not run from WSL (`claude.exe: not found`), so the Claude model family is invoked via `agy` (e.g. `agy/claude-sonnet-5-5-medium` or `agy/claude-opus-5-5-high`) paired with `codex` (e.g. `codex/gpt-5.6-luna:high`).

### Commands

1. **Flame Chase (`@local/kda:chase`)** — run on a clean dedicated branch:
   ```bash
   hmz exec -f @local/kda:chase \
     -a first_chaser=agy/claude-sonnet-5-5-medium \
     -a second_chaser=codex/gpt-5.6-luna:high \
     -p task_dir=kda/kernels/gdn_int8_q8kv8 \
     -p first_chaser_duration=600 -p second_chaser_duration=600 \
     -p budget.duration=25m \
     "Improve the geomean speedup."
   ```
2. **RLCR Review (`@local/kda:review`)** — builder + stop-hook gate + cross-family reviewer:
   ```bash
   hmz exec -f @local/kda:review \
     -a builder=agy/claude-sonnet-5-5-medium \
     -a reviewer=codex/gpt-5.6-luna:high \
     -p task_dir=kda/kernels/gdn_int8_q8kv8 \
     -p kind=kernel -p max_rounds=6 \
     -p budget.duration=20m \
     "Resolve all BLOCKER and MAJOR judge findings."
   ```
   (`run_judge.sh` remains available as a manual fallback when running without `hmz`.)

### Skipped / Known Gaps

- **Human plan quiz**: Plan approval/quiz is not enforced inside the automated flow.
- **Holdout isolation**: Holdout workloads (`eval_suite.py` / `bench_gdn.cu`) reside in the same workspace and are not physically hidden from the agent (mitigated only by `immutable_paths` in `check_contract.py` and the reviewer).
