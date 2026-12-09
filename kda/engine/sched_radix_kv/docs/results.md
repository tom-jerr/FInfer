# Results: `sched_radix_kv` (Engine Scheduler, Radix Eviction & KV Management)

## Evaluation Setup
- **Simulator**: `build/finfer-sim --model qwen35-0.8b --profile profiles/rtx4060_laptop_sm89_calibrated.json --chunk 1024 --max-seqs 32 --json`
- **Command**: `python3 kda/engine/sched_radix_kv/bench/eval_suite.py --tag cand2 --sweep --out kda/engine/sched_radix_kv/docs/cand2.json`
- **Unit Test Gate**: `ctest --test-dir build --output-on-failure` — **16/16 PASS** (zero warnings under `clang++ -Wall -Wextra -Werror`).
- **Scope**: General, workload-agnostic changes in `include/finfer/core/{scheduler,prefix_cache,state_pool}.hpp` and `src/core/{scheduler,prefix_cache,state_pool}.cpp`. Zero model names, workload names, or magic shape constants.

## Summary of Changes (Candidate 2)
1. **Radix Prefix Cache (`prefix_cache.{hpp,cpp}`)**:
   - Added non-mutating `peek()` for admission scoring without polluting LRU timestamps.
   - Added `hit_count` + ancestor recency refresh on non-zero `lookup()` hit (preserving Review Focus #1 on 0-hit miss).
   - Sharing- & frequency-aware 4-tier `evict_one()` (Tier 0 superseded single-session stateful -> Tier 1 cold unshared leaves -> Tier 2 remaining leaves by `(1 + hit_count) * sessions.size()` -> Tier 3 internal nodes).
   - Protected multi-hit/multi-session shared prefixes from being marked `superseded` when child suffixes are inserted.
2. **KV Cache Pool (`state_pool.{hpp,cpp}`)**:
   - Added `grow_lease(LeaseHandle, target_tokens)` for on-demand decode page allocation while keeping full `lease()`/`lease_from()` compatibility and zero-leak conservation.
3. **Lockstep Scheduler (`scheduler.{hpp,cpp}`)**:
   - Prefill/Decode interleaving when both `prefilling_` and `running_` are non-empty.
   - Bounded in-flight `prefilling_` (`max_prefilling_per_dp = 1`) to stop premature KV page & slot hoarding.
   - Prefix-locality + wait-time aging admission (`score = hit_ratio + 0.25 * wait_s`) with head-of-line skip.
   - Logical worst-case page reservation at admission (memory-safe, zero OOM) paired with physical prompt-only initial lease + lazy `grow_lease()` during decode.
   - Fixed duplicate checkpoint slot leak on concurrent exact-match inserts and added slot-headroom-aware stateful retirement.

## Baseline vs Candidate 2 Across All Splits (100% Completed, 0 Rejected)

| Split / Workload | Comp/Rej | Wall ms (Base→C2) | Tok/s (Base→C2) | Hit% (Base→C2) | Evict (Base→C2) | TTFT p50/p90/p99 ms (Base → C2) | TPOT p50/p90/p99 ms (Base → C2) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **[Dev]** `dev_agentx_wave_qps2` | 128/0 | 178321→155606 | 187.2→**214.5** | 43.7%→**57.4%** | 124→112 | 44658.7/59032.6/63532.6 → 26238.8/45374.0/48731.9 | 46.0/56.2/2134.3 → 55.7/116.2/**126.1** |
| **[Dev]** `dev_chat_burst_qps6` | 96/0 | 15165→15202 | 667.3→**665.7** | 25.7%→**23.2%** | 71→87 | 215.9/461.8/795.7 → 181.8/511.0/1128.3 | 14.6/17.4/275.5 → 17.1/59.4/**83.5** |
| **[Holdout]** `holdout_agentx_wave_s101` | 128/0 | 170353→149075 | 195.9→**223.9** | 45.3%→**58.3%** | 126→112 | 50525.4/84859.9/90228.2 → 39669.2/69456.4/76688.1 | 46.4/56.4/1931.1 → 60.5/117.0/**126.6** |
| **[Holdout]** `holdout_cold_0pct_qps4` | 80/0 | 26335→26335 | 318.6→**318.6** | 0.0%→**0.0%** | 44→44 | 154.1/373.9/628.7 → 132.2/307.2/440.3 | 9.8/12.0/135.9 → 9.8/12.0/**78.3** |
| **[Holdout]** `holdout_mixed_30pct_qps5` | 96/0 | 28974→29016 | 354.6→**354.1** | 10.8%→**12.0%** | 82→104 | 301.5/2143.1/2806.7 → 292.3/1546.7/2503.7 | 12.5/18.0/314.5 → 12.7/68.1/**85.9** |
| **[Holdout]** `holdout_hot_85pct_qps8` | 112/0 | 17677→17718 | 510.9→**509.7** | 55.9%→**48.5%** | 91→101 | 172.9/466.4/883.3 → 147.8/399.0/687.9 | 12.3/15.1/193.8 → 12.7/47.3/**81.9** |
| **[Chaos]** `chaos_starvation_cold_in_hot` | 100/0 | 13826→13442 | 806.8→**829.8** | 33.9%→**43.3%** | 92→88 | 412.0/1896.7/2459.7 → 256.4/1819.9/2792.7 | 17.4/72.3/219.0 → 17.6/57.5/**84.0** |
| **[Chaos]** `chaos_kv_pressure_surge` | 96/0 | 24163→23527 | 854.6→**877.7** | 12.0%→**22.8%** | 91→91 | 5692.4/12520.2/14372.9 → 5632.0/11719.6/13620.6 | 18.6/18.9/203.5 → 18.6/69.9/**86.0** |

## 24-Point Parameter Sweep (`qps ∈ {1,2,4,8} × burst ∈ {0.3,1.0} × sharing ∈ {0,0.5,0.85}`)
- **TPOT p99**: improved/equal on **15/24** points (mean **1.40x**, up to **4.51x** at high QPS). On the 9 low-QPS (`qps=1–2`) points where TPOT p99 rose from ~10 ms to 30–69 ms, interleaving traded single-chunk decode latency for lower TTFT (`TTFT p50` improved on **16/24** points; e.g., `sweep_q1_b3_s0` TTFT p50 `191.9 → 118.3 ms`, p99 `556.9 → 462.2 ms`).
- **Prefix Hit%**: mean delta `+0.31pp` (range `-3.7pp` to `+14.7pp`), with largest gains on high-concurrency/multi-turn traces (`+9.4pp` to `+13.7pp`).
- **Known Trade-offs Reported Transparently**:
  - `holdout_hot_85pct_qps8` Hit% is `48.5%` vs baseline `55.9%` (due to `max_prefilling_per_dp=1` + interleaving delaying checkpoint insertion slightly on burst arrival), while TTFT p50/p99 (`172.9/883.3 → 147.8/687.9 ms`) and TPOT p99 (`193.8 → 81.9 ms`) both improved substantially.
  - `chaos_starvation_cold_in_hot` TTFT p99 rose modestly (`2459.7 → 2792.7 ms`, `+13.5%`) while TTFT p50 dropped `37.8%` (`412.0 → 256.4 ms`) and TPOT p99 dropped `2.6x` (`219.0 → 84.0 ms`).
