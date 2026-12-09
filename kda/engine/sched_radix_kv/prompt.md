# Engine Task Contract: `sched_radix_kv`

- **Task ID**: `sched_radix_kv`
- **Allowed Edit Paths**: `include/finfer/core/{scheduler,prefix_cache,state_pool}.hpp`, `src/core/{scheduler,prefix_cache,state_pool}.cpp`, `kda/engine/sched_radix_kv/docs/`
- **Immutable Paths**: `bench/`, `workloads/`, `contract.json`, `scripts/bench_serving.py`, `src/sim/trace_driver.cpp`, `tests/test_{scheduler,prefix_cache,state_pool}.cpp`
- **Objective**: Optimize FInfer's `LockstepScheduler`, `RadixPrefixCache` eviction policy, and `FixedArenaStatePool` KV cache management using general, workload-agnostic algorithms evaluated on QPS-driven discrete-event simulation (`finfer-sim` with calibrated RTX 4060 profile).

## Anti-Special-Case & Evaluation Gates
1. **Zero Workload Coupling**: No model names, workload names, or magic prompt-length/QPS equality checks in `src/core/`.
2. **All Existing Unit Tests Pass**: `ctest --test-dir build --output-on-failure` must pass 100% (including all Review Focus #1/#2/#3 invariants and 500-op conservation fuzz).
3. **Multi-Regime Generalization**:
   - **Public Dev**: `dev_agentx_wave_qps2`, `dev_chat_burst_qps6`
   - **Hidden Holdout**: `holdout_agentx_wave_s101`, `holdout_cold_0pct_qps4`, `holdout_mixed_30pct_qps5`, `holdout_hot_85pct_qps8`
   - **Adversarial / Chaos**: `chaos_starvation_cold_in_hot`, `chaos_kv_pressure_surge`
   - **24-Point Parameter Sweep**: `qps ∈ {1,2,4,8} × burst ∈ {0.3,1.0} × sharing ∈ {0.0,0.5,0.85}`
4. **Honest Tail Reporting**: Report `completed`, `rejected`, `wall_ms`, `tok/s`, `prefix_hit_rate`, `evictions`, `TTFT (p50/p90/p99)`, `TPOT (p50/p90/p99)` across ALL splits.
5. **Independent Codex Judge**: `./kda/judge/run_judge.sh kda/engine/sched_radix_kv engine` must audit the diff & evidence.
