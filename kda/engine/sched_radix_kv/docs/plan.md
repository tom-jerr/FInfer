# Executable Plan: `sched_radix_kv`

1. Update `include/finfer/core/prefix_cache.hpp` & `src/core/prefix_cache.cpp`:
   - Add `peek()` (const non-mutating prefix lookup) to `IPrefixCache` and `RadixPrefixCache`.
   - Add `hit_count` to `Entry`, refresh ancestor recency on non-zero `lookup()` hits, and implement sharing/frequency-aware 4-tier `evict_one()`.
2. Update `include/finfer/core/state_pool.hpp` & `src/core/state_pool.cpp`:
   - Add `grow_lease(LeaseHandle, uint32_t target_tokens)` to `IStatePool` and `FixedArenaStatePool` so active sequences allocate decode pages incrementally on demand.
3. Update `include/finfer/core/scheduler.hpp` & `src/core/scheduler.cpp`:
   - Add `submit_us` tracking on waiting queue, bounded `prefilling_[g]` (`<= 1`), prefix-locality + wait-time aging selection, prefill/decode interleaving, on-demand `grow_lease()` before decode steps, and full-turn retirement on completion.
4. Rebuild `finfer-sim` and all tests (`cmake --build build -j`), run `ctest --test-dir build --output-on-failure`.
5. Run `kda/engine/sched_radix_kv/bench/eval_suite.py --tag cand1 --sweep --out docs/cand1.json`, compare against `docs/baseline.json` across Dev, Holdout, Chaos, and 24-pt Sweep, and record in `docs/results.md` and `docs/candidates.jsonl`.
6. Run `./kda/judge/run_judge.sh kda/engine/sched_radix_kv engine` and address any findings.
