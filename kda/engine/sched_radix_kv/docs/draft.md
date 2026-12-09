# Plan Draft: `sched_radix_kv` (Engine Scheduler, Radix Eviction, KV Management)

## 1. Baseline Diagnosis (`finfer-sim`, RTX 4060 calibrated profile, Qwen3.5-0.8B)

Baseline (`dc6c8a0`) measurements across Dev (2), Holdout (4), Chaos (2), and 24-pt Sweep (`docs/baseline.json`):
- **Prefill-starves-Decode (`TPOT p99` explosion)**:
  - `dev_agentx_wave_qps2`: `TPOT p99 = 2,134.3 ms` (`p50 = 46.0 ms`)
  - `holdout_agentx_wave_s101`: `TPOT p99 = 1,931.1 ms`
  - `holdout_mixed_30pct_qps5`: `TPOT p99 = 314.6 ms`
  - Root cause: `LockstepScheduler::schedule_step` unconditionally chooses `ChunkedPrefill` whenever any sequence is in `prefilling_`, freezing all running decode sequences during bursts.
- **Premature KV Page Hoarding & High Evictions (`Hit%` far below theoretical sharing)**:
  - `dev_agentx_wave_qps2`: `Hit% = 43.7%`, `124` evictions
  - `dev_chat_burst_qps6`: `Hit% = 25.7%` (vs 60% sharing), `71` evictions
  - `holdout_hot_85pct_qps8`: `Hit% = 55.9%` (vs 85% sharing), `91` evictions
  - `chaos_kv_pressure_surge`: `Hit% = 12.0%` (vs 50% sharing), `91` evictions, `TTFT p99 = 14,373 ms`
  - Root causes:
    1. Eager admission admits all waiting requests into `prefilling_` at once, locking worst-case KV pages & slots before prefill even starts.
    2. `FixedArenaStatePool::lease(prompt + max_new)` physically allocates all worst-case output pages upfront even during prefill.
    3. `RadixPrefixCache::evict_one()` uses pure single-touch LRU and only refreshes the leaf hit (not ancestors), allowing 1-hit cold leaves to evict hot multi-session prefixes.
    4. Stateful sequences that saved a `history_boundary` checkpoint skip `retire()` on completion, discarding the full turn prefix for subsequent turns.

## 2. General Optimization Plan (Zero Workload-Specific Logic)

1. **Radix Prefix Cache (`prefix_cache.{hpp,cpp}`)**:
   - Add read-only `peek()` so admission scoring never pollutes LRU recency.
   - Track `hit_count` and refresh ancestor recency on non-zero hit (preserving Review Focus #1 on 0-hit miss).
   - Upgrade `evict_one()` to sharing- and frequency-aware tiered eviction:
     - Tier 0: superseded single-session stateful entries (LRU, preserves Review Focus #2)
     - Tier 1: cold unshared leaves (`sessions.size() <= 1 && hit_count == 0`, LRU)
     - Tier 2: remaining leaves by lowest `(reuse_score, last_hit_us)` where `reuse_score = (1 + hit_count) * sessions.size()`
     - Tier 3: internal nodes by same rule.
2. **KV Cache Pool (`state_pool.{hpp,cpp}`)**:
   - Add `grow_lease(LeaseHandle, uint32_t target_tokens)` to allocate decode pages on demand as sequence length grows, keeping unused tail pages available for the Radix Prefix Cache while preserving full `lease()` / `lease_from()` compatibility and zero-leak conservation.
3. **Scheduler (`scheduler.{hpp,cpp}`)**:
   - Interleave `ChunkedPrefill` and `DecodeStep` when both are non-empty (eliminates decode starvation / TPOT P99 spikes).
   - Bound in-flight `prefilling_[g]` to 1 active prefill per DP group (eliminates idle KV page hoarding).
   - Prefix-locality + wait-time aging admission (`score = hit_ratio + aging_rate * wait_s`) with head-of-line skip when a large prompt cannot fit immediately.
   - Always retire completed sequences (subject to pool capacity) so multi-turn sessions can hit the full previous turn.

## 3. Validation & Anti-Hack Gates
- `ctest --test-dir build --output-on-failure` (100% pass, including all existing scheduler/cache/pool unit tests and 500-op fuzz).
- `eval_suite.py --sweep` across Dev (2), Holdout (4), Chaos (2), and 24-pt Sweep verifying broad Pareto improvements and zero Holdout/Chaos regressions.
- `./kda/judge/run_judge.sh kda/engine/sched_radix_kv engine` (static contract lock + complexity check + Codex red-team review).
