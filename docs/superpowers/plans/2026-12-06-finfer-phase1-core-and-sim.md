# FInfer Phase 1: C++20 Microkernel Core & Calibrated Simulator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build FInfer's pure-CPU C++20 microkernel core (`finfer::core`, `finfer::graph`, `finfer::hal_iface`, `finfer::sim`), the `finfer-sim` CLI (`--plan` parallelism advisor + `--trace` same-code discrete-event simulator + `workload.toml` exporter), and the verified full-layer `Qwen3.5-35B-A3B-MXFP4-FP8KV-FP8Attn` + `toy-hybrid-moe` model graph targets.

**Architecture:** All control-plane policies (`IStatePool`, `IPrefixCache`, `IScheduler`, `IParallelTopology`) and model graph declarations (`IModelGraph`, `ExecutionPlan`, `GraphVerifier`) are pure host C++20 with zero vendor driver headers and injected virtual time. `SimBackend` executes the exact same compiled `IScheduler` + `IPrefixCache` + `IStatePool` + `IModelGraph` against calibrated `hw_profile.json` lookup tables (falling back to analytical Roofline), establishing the frozen interfaces that Phase 2 (`CudaBackend`/SHM IPC/harnesses) and Phase 3 (`finfer-qwen35-35b-a3b` RTX 4090 kernels) build upon.

**Tech Stack:** C++20 (`g++ 11+`), CMake 3.22+, Ninja, CTest, zero external network dependencies (built-in lightweight test harness and recursive-descent JSON reader/writer).

**Spec:** [docs/superpowers/specs/2026-12-06-finfer-architecture-design.md](file:///home/lzy/FInfer/docs/superpowers/specs/2026-12-06-finfer-architecture-design.md)

> **Subsystem Scope Note:** The approved spec spans three sequential milestones, each yielding working, independently testable software:
> - **Phase 1 (This Plan):** Pure-CPU microkernel core, HAL/kernel contracts, calibrated simulator, `finfer-sim` CLI, and `Qwen3.5-35B-A3B` / `toy-hybrid-moe` model graphs (runnable immediately on any Linux machine without a 4090).
> - **Phase 2 (Next Plan):** Real `CudaBackend` (`sm_89`) + `RocmBackend`/`AscendBackend` HAL skeletons, UDS+POSIX-SHM one-process-per-card runtime (`finfer-serve`), `safetensors` weight loader, `finfer-profile`, `finfer-bench`, `finfer-test e2e-logits`, validated on `toy-hybrid-moe`.
> - **Phase 3 (Final Plan):** `finfer-qwen35-35b-a3b` RTX 4090 specialization kernels (MXFP4 block-scale dequant GEMM/GroupedGEMM, FP8 KV/Attention, GDN kernels, NCCL EP/TP) + full 35B end-to-end bring-up.

---

## Global Constraints

- C++20 (`-std=c++20 -Wall -Wextra -Werror`), CMake + Ninja, zero Python in hot paths, zero network-fetched dependencies required to build/test Phase 1.
- Strictly zero vendor SDK headers (`cuda.h`, `hip_runtime.h`, `acl.h`) anywhere in `core/`, `graph/`, or `sim/`.
- Strictly zero model-specific branches (`if (model == ...)`) anywhere in `include/finfer/` or `src/`.
- Fixed pre-allocated HBM state arenas (no CUDA VMM `cuMemMap` remap assumptions).
- One process per accelerator contract in `RankOrder` / `RankAnswer` (`W ∈ {1, 2, 4, 8}`).
- v1 executes `rows = 1` (reserving `rows` axis in `StepPlan` / `ExecutionPlan`), single stream (`stream_id = 0` reserved for v2), synchronous lockstep, no autonomous multi-agent orchestrator.
- Every pure-host simulation run must be 100% deterministic (no wall-clock calls, no unordered hash iteration affecting output order).

---

## Review Focus

1. **Zero-page prefix miss mutating LRU order:** Looking up a prompt that shares 0 pages with cached checkpoints must NOT refresh any checkpoint's recency timestamp or alter eviction order (pinned in Task 3).
2. **Client abort/cancel mid-flight resource leaks:** Aborting a sequence mid-prefill or mid-decode must release all leased pages and recurrent slots immediately, preserving `live + free == total` across all ranks (pinned in Task 2 and Task 4).
3. **`DP-Attn + EP` idle-rank collective deadlock:** When one DP rank has active sequences and another DP rank has 0 active sequences in the same step, the idle rank must receive a 1-token dummy pad row (`valid = 0`) matching the shared program so lockstep collectives never deadlock, and `SimBackend` must charge the step `max_r(t_r)` (pinned in Task 4 and Task 7).
4. **Incomplete `WhenPredicate` coverage or dtype/graph-safety violations:** An `OpNode` whose `when` variants leave an uncovered shape gap (e.g., `..16` and `33..`), mismatched producer/consumer dtypes, or a non-graph-safe op (`is_graph_safe() == false`) inside a graph program must be caught by `GraphVerifier` or partitioned into graph+eager segments (pinned in Task 5).
5. **Missing or out-of-range `hw_profile.json` and OOM topologies:** Running `finfer-sim` without `hw_profile.json` or on shapes outside calibrated tables must smoothly fall back to analytical Roofline; `ParallelAdvisor` must prune any topology whose weights + activations + workspace + comm reserve exceed per-card VRAM (pinned in Task 6).

---

## File Structure

```text
FInfer/
├── CMakeLists.txt
├── include/finfer/
│   ├── core/
│   │   ├── types.hpp              # Status, DType, StateDesc, PoolAct, Request, StepPlan, RankOrder/Answer
│   │   ├── json.hpp               # Minimal zero-dep JSON Value + parse/dump
│   │   ├── state_pool.hpp         # IStatePool + FixedArenaStatePool (paged KV + per-seq slots)
│   │   ├── prefix_cache.hpp       # IPrefixCache + RadixPrefixCache (Radix tree + tiered eviction)
│   │   ├── parallel_topology.hpp  # IParallelTopology + SingleNodeTopology (DP-Attn/TP/DCP/EP)
│   │   └── scheduler.hpp          # IScheduler + LockstepScheduler (lockstep DP/EP, chunked prefill, buckets)
│   ├── hal/
│   │   ├── kernel_impl.hpp        # IKernelImpl (prepare/tiling + enqueue + is_graph_safe), ShapeCtx
│   │   └── device_backend.hpp     # IDeviceBackend contract (SimBackend & future CUDA/ROCm/Ascend HAL)
│   ├── graph/
│   │   └── model_graph.hpp        # OpNode, WhenPredicate, ExecutionPlan, ModelGraphBuilder, GraphVerifier
│   └── sim/
│       ├── hw_profile.hpp         # HwProfile structs + JSON loader
│       ├── cost_model.hpp         # Calibrated log-linear interpolation + analytical Roofline fallback
│       ├── parallel_advisor.hpp   # Single-node Top-K parallelism recommender under VRAM & SLOs
│       ├── sim_backend.hpp        # SimBackend implementing IDeviceBackend with virtual clock
│       └── trace_driver.hpp       # Discrete-event JSONL trace runner + workload.toml exporter
├── src/
│   ├── core/{json.cpp,state_pool.cpp,prefix_cache.cpp,parallel_topology.cpp,scheduler.cpp}
│   ├── graph/graph_verifier.cpp
│   └── sim/{hw_profile.cpp,cost_model.cpp,parallel_advisor.cpp,sim_backend.cpp,trace_driver.cpp}
├── models/
│   ├── toy_hybrid_moe.{hpp,cpp}   # Exact-integer toy hybrid model graph (paged + recurrent + MoE)
│   └── qwen35_35b_a3b.{hpp,cpp}   # Full Qwen3.5-35B-A3B-MXFP4-FP8KV-FP8Attn model graph
├── profiles/
│   └── rtx4090_sm89_analytical.json
├── apps/
│   └── finfer_sim_main.cpp        # finfer-sim CLI (--plan, --trace, --export-workload, --json)
└── tests/
    ├── test_util.hpp
    ├── fixtures/sample_agent_trace.jsonl
    └── test_{json_and_types,state_pool,prefix_cache,scheduler,graph_verifier,cost_and_advisor,trace_sim,reference_models,finfer_sim_cli}.cpp
```

---

### Task 1: Project Build, Git Setup, Test Harness, Core Types & Minimal JSON

**Files:**
- Create: `.gitignore`, `CMakeLists.txt`
- Create: `tests/test_util.hpp`
- Create: `include/finfer/core/types.hpp`
- Create: `include/finfer/core/json.hpp`, `src/core/json.cpp`
- Test: `tests/test_json_and_types.cpp`

**Interfaces:**
- Consumes: C++20 STL only.
- Produces:
  - `finfer::Status` (`ok()`, `error(ErrorCode, std::string)`, `ErrorCode::{Ok, InvalidArg, Busy, ExceedsPool, VerifyFailed, IoError, NotSupported}`)
  - `finfer::Result<T>` (`ok()`, `value()`, `status()`)
  - `finfer::DType` (`BF16, FP16, FP32, FP8E4M3, FP8E5M2, MXFP4, I32, I64, U8`), `finfer::tensor_bytes(DType, uint64_t num_elements) -> uint64_t` (computes exact bytes; MXFP4 = `ceil(n/2) + ceil(n/32)` for 4-bit E2M1 data + block-32 E8M0 scales)
  - `finfer::StateDesc` (`StateKind::{Paged, PerSeqSlot}`, `static paged(name, bytes_per_token, page_tokens)`, `static per_seq_slot(name, bytes_per_seq)`, `validate() -> Status`)
  - `finfer::PoolAct` (`ZeroSlot`, `CopyPartialPage`, `CopySlot`, `FreePages`, `FreeSlot`)
  - `finfer::Request`, `finfer::StepPlan`, `finfer::RankOrder`, `finfer::RankAnswer`, `finfer::BatchMode` (`ChunkedPrefill, DecodeStep`)
  - `finfer::JsonValue` (`Null, Bool, Number, String, Array, Object`), `finfer::parse_json(std::string_view) -> Result<JsonValue>`, `finfer::dump_json(const JsonValue&) -> std::string`

- [ ] **Step 1: Initialize git repo (ignoring cloned `kern/` and `build/`) and write `CMakeLists.txt` + `tests/test_util.hpp`**

Initialize git in `/home/lzy/FInfer` with `.gitignore` ignoring `build/` and `kern/`. Create `CMakeLists.txt` enabling C++20 (`-Wall -Wextra -Werror`), CTest, static library target `finfer_core`, and test registration helper `finfer_add_test(name src libs)`. Create header-only `tests/test_util.hpp` with `FINFER_TEST(name)`, `FINFER_CHECK(cond)`, `FINFER_CHECK_EQ(a, b)`, `FINFER_CHECK_NEAR(a, b, eps)` and a `main()` runner returning `0` on pass, `1` on failure.

- [ ] **Step 2: Write the failing test in `tests/test_json_and_types.cpp`**

```cpp
FINFER_TEST(json_roundtrip_and_malformed_rejection) {
  auto parsed = finfer::parse_json(R"({"gpu":"RTX4090","vram_gb":24,"dims":[1,2,4],"ok":true})");
  FINFER_CHECK(parsed.ok());
  FINFER_CHECK_EQ(parsed.value()["gpu"].as_string(), "RTX4090");
  FINFER_CHECK_EQ(parsed.value()["vram_gb"].as_int(), 24);
  FINFER_CHECK_EQ(parsed.value()["dims"].as_array().size(), 3u);
  FINFER_CHECK(!finfer::parse_json(R"({"unterminated": [1, 2)").ok());
  FINFER_CHECK(!finfer::parse_json("").ok());
}

FINFER_TEST(dtype_and_state_desc_validation) {
  FINFER_CHECK_EQ(finfer::tensor_bytes(finfer::DType::BF16, 1024), 2048u);
  FINFER_CHECK_EQ(finfer::tensor_bytes(finfer::DType::FP8E4M3, 1024), 1024u);
  // MXFP4: 0.5 byte/elem data + 1 byte E8M0 scale per 32 elements = 17/32 byte/elem
  FINFER_CHECK_EQ(finfer::tensor_bytes(finfer::DType::MXFP4, 32), 17u);
  FINFER_CHECK(!finfer::StateDesc::paged("kv", 0, 16).validate().ok());
  FINFER_CHECK(finfer::StateDesc::paged("kv", 1024, 16).validate().ok());
}
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cmake -B build -G Ninja && cmake --build build --target test_json_and_types`
Expected: FAIL (headers/symbols not yet implemented).

- [ ] **Step 4: Implement `include/finfer/core/types.hpp`, `include/finfer/core/json.hpp`, and `src/core/json.cpp`**

Implement `Result<T>`, `Status`, `DType`, `tensor_bytes(DType, uint64_t)`, `StateDesc`, `PoolAct`, `Request`, `StepPlan`, `RankOrder`, `RankAnswer`, and the recursive-descent `parse_json` / `dump_json` (using `std::map<std::string, JsonValue>` for deterministic key ordering in serialized JSON).

- [ ] **Step 5: Run tests to verify they pass**

Run: `cmake --build build && ctest --test-dir build -R test_json_and_types --output-on-failure`
Expected: PASS (2/2 tests passed).

- [ ] **Step 6: Commit**

```bash
git add .gitignore CMakeLists.txt include/finfer/core/types.hpp include/finfer/core/json.hpp src/core/json.cpp tests/test_util.hpp tests/test_json_and_types.cpp docs/
git commit -m "feat(core): bootstrap C++20 build, core types, and deterministic JSON parser"
```

---

### Task 2: `IStatePool` & `FixedArenaStatePool` (Paged KV + Per-Seq Recurrent Slots)

**Files:**
- Create: `include/finfer/core/state_pool.hpp`
- Create: `src/core/state_pool.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/test_state_pool.cpp`

**Interfaces:**
- Consumes: `finfer::Status`, `finfer::Result<T>`, `finfer::StateDesc`, `finfer::PoolAct` (Task 1).
- Produces:
  - `finfer::PoolBudget { uint32_t total_pages; uint32_t total_slots; uint32_t page_tokens; bool has_slots; }`
  - `finfer::LeaseHandle` (opaque ID), `finfer::CheckpointHandle` (opaque ID)
  - `finfer::PoolStats { uint32_t pages_total, pages_used, pages_held_by_checkpoints, slots_total, slots_used, slots_held_by_checkpoints; }` (all maintained in O(1) counters, never full-table scans)
  - `finfer::IStatePool`:
    - `Result<LeaseResult> lease(uint32_t worst_case_tokens)` (returns `LeaseHandle` + `std::vector<PoolAct>`, e.g., `ZeroSlot`)
    - `Result<LeaseResult> lease_from(CheckpointHandle ckpt, uint32_t worst_case_tokens)` (shares whole pages via refcount, allocates new partial/tail pages, emits `CopyPartialPage` if `ckpt.len % page_tokens != 0` and `CopySlot` if stateful)
    - `Result<CheckpointResult> checkpoint(LeaseHandle lease, uint32_t token_len)` (freezes prefix pages + copies partial page & slot if stateful; returns `CheckpointHandle` + `std::vector<PoolAct>`)
    - `Result<CheckpointHandle> retire(LeaseHandle lease, uint32_t final_token_len)` (transfers lease pages & slot directly into checkpoint with zero copies)
    - `void release_lease(LeaseHandle lease)` (decrements page refcounts, returns free pages & slot immediately)
    - `void drop_checkpoint(CheckpointHandle ckpt)` (decrements page refcounts, frees slot if owned)
    - `const std::vector<uint32_t>& lease_pages(LeaseHandle) const`, `std::optional<uint32_t> lease_slot(LeaseHandle) const`
    - `PoolStats stats() const`
  - `finfer::FixedArenaStatePool : public IStatePool`

- [ ] **Step 1: Write the failing tests in `tests/test_state_pool.cpp`**

```cpp
FINFER_TEST(fixed_pool_lease_checkpoint_restore_and_refcounts) {
  finfer::FixedArenaStatePool pool({.total_pages = 8, .total_slots = 3, .page_tokens = 16, .has_slots = true});
  auto r1 = pool.lease(40); // needs ceil(40/16)=3 pages + 1 slot
  FINFER_CHECK(r1.ok());
  FINFER_CHECK_EQ(pool.stats().pages_used, 3u);
  FINFER_CHECK_EQ(pool.stats().slots_used, 1u);
  // Checkpoint at 37 tokens (2 full pages + 5 tokens in partial page -> CopyPartialPage + CopySlot)
  auto ck = pool.checkpoint(r1.value().lease, 37);
  FINFER_CHECK(ck.ok());
  FINFER_CHECK_EQ(pool.stats().slots_used, 2u);
  auto r2 = pool.lease_from(ck.value().checkpoint, 48); // shares 2 full pages, needs 1 new page + 1 slot
  FINFER_CHECK(r2.ok());
  FINFER_CHECK_EQ(pool.lease_pages(r2.value().lease)[0], pool.lease_pages(r1.value().lease)[0]);
  FINFER_CHECK_EQ(pool.lease_pages(r2.value().lease)[1], pool.lease_pages(r1.value().lease)[1]);
  FINFER_CHECK(pool.lease_pages(r2.value().lease)[2] != pool.lease_pages(r1.value().lease)[2]);
  pool.release_lease(r1.value().lease);
  pool.release_lease(r2.value().lease);
  pool.drop_checkpoint(ck.value().checkpoint);
  FINFER_CHECK_EQ(pool.stats().pages_used, 0u);
  FINFER_CHECK_EQ(pool.stats().slots_used, 0u);
}

FINFER_TEST(fixed_pool_exceeds_vs_busy_and_conservation_fuzz) {
  finfer::FixedArenaStatePool pool({.total_pages = 4, .total_slots = 2, .page_tokens = 16, .has_slots = true});
  FINFER_CHECK_EQ(pool.lease(80).status().code, finfer::ErrorCode::ExceedsPool); // 5 > 4
  auto a = pool.lease(32); // 2 pages, 1 slot
  auto b = pool.lease(32); // 2 pages, 1 slot
  FINFER_CHECK(a.ok() && b.ok());
  FINFER_CHECK_EQ(pool.lease(16).status().code, finfer::ErrorCode::Busy);
  pool.release_lease(a.value().lease);
  pool.release_lease(b.value().lease);
  // Seeded 500-op randomized lease/checkpoint/lease_from/retire/release/drop checking zero leaks
  // (Pinning Review Focus #2: conservation invariant live + free == total after full drain)
  FINFER_CHECK_EQ(pool.stats().pages_used, 0u);
  FINFER_CHECK_EQ(pool.stats().slots_used, 0u);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target test_state_pool`
Expected: FAIL (missing `state_pool.hpp`).

- [ ] **Step 3: Implement `FixedArenaStatePool` in `include/finfer/core/state_pool.hpp` and `src/core/state_pool.cpp`**

Use free-lists for physical page IDs (`0..total_pages-1`) and slot IDs (`0..total_slots-1`), a `std::vector<uint32_t> page_refcounts_`, and atomic all-or-nothing allocation in `lease()` / `lease_from()` / `checkpoint()` so a `Busy` failure never leaks partial allocations. Maintain `PoolStats` via O(1) increment/decrement helpers on every refcount `0 <-> 1` transition.

- [ ] **Step 4: Run test to verify it passes**

Run: `cmake --build build && ctest --test-dir build -R test_state_pool --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt include/finfer/core/state_pool.hpp src/core/state_pool.cpp tests/test_state_pool.cpp
git commit -m "feat(core): implement FixedArenaStatePool with O(1) counters and CoW page refcounts"
```

---

### Task 3: `IPrefixCache` & `RadixPrefixCache` (Hybrid Recurrent-State Tiered Eviction)

**Files:**
- Create: `include/finfer/core/prefix_cache.hpp`
- Create: `src/core/prefix_cache.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/test_prefix_cache.cpp`

**Interfaces:**
- Consumes: `finfer::CheckpointHandle`, `finfer::IStatePool` (Task 2).
- Produces:
  - `finfer::PrefixHit { std::optional<CheckpointHandle> checkpoint; uint32_t matched_tokens = 0; uint64_t node_id = 0; }`
  - `finfer::CacheInsertMeta { uint64_t session_id; uint64_t now_us; bool stateful; std::optional<uint64_t> parent_node_id; }`
  - `finfer::IPrefixCache`:
    - `PrefixHit lookup(const std::vector<uint64_t>& block_hashes, uint32_t prompt_tokens, uint64_t now_us)` (pure-paged matches longest proper prefix `< prompt_tokens`; stateful matches exact boundary checkpoints `< prompt_tokens`; **never touches timestamps when `matched_tokens == 0`**)
    - `uint64_t insert(const std::vector<uint64_t>& block_hashes, uint32_t token_len, CheckpointHandle ckpt, const CacheInsertMeta& meta)` (marks `parent_node_id` as `superseded = true` when same session advances to a deeper turn)
    - `std::optional<CheckpointHandle> evict_one()` (tiered order for stateful: superseded non-shared turns oldest-first -> idle session leaf checkpoints LRU; for pure-paged: leaf LRU)
    - `size_t size() const`
  - `finfer::RadixPrefixCache : public IPrefixCache`

- [ ] **Step 1: Write the failing tests in `tests/test_prefix_cache.cpp`**

```cpp
FINFER_TEST(radix_cache_zero_miss_does_not_refresh_lru) {
  // Pinning Review Focus #1: 0-page miss must leave eviction order untouched
  finfer::RadixPrefixCache cache(/*page_tokens=*/16);
  cache.insert({101, 102}, 32, finfer::CheckpointHandle{1}, {.session_id = 1, .now_us = 10, .stateful = true});
  cache.insert({201, 202}, 32, finfer::CheckpointHandle{2}, {.session_id = 2, .now_us = 20, .stateful = true});
  auto miss = cache.lookup({999, 998}, 32, /*now_us=*/100);
  FINFER_CHECK_EQ(miss.matched_tokens, 0u);
  // Session 1 (now_us=10) must still evict before Session 2 (now_us=20)
  auto evicted = cache.evict_one();
  FINFER_CHECK(evicted.has_value() && evicted->id == 1u);
}

FINFER_TEST(radix_cache_tiered_eviction_superseded_before_idle_session) {
  finfer::RadixPrefixCache cache(/*page_tokens=*/16);
  auto n1 = cache.insert({10, 20}, 32, finfer::CheckpointHandle{1}, {.session_id = 1, .now_us = 100, .stateful = true});
  cache.insert({30, 40}, 32, finfer::CheckpointHandle{2}, {.session_id = 2, .now_us = 50, .stateful = true});
  // Session 1 advances to turn 2, superseding n1 even though n1 is newer than session 2!
  cache.insert({10, 20, 25}, 48, finfer::CheckpointHandle{3},
               {.session_id = 1, .now_us = 200, .stateful = true, .parent_node_id = n1});
  auto e1 = cache.evict_one();
  FINFER_CHECK(e1.has_value() && e1->id == 1u); // superseded turn evicted before idle session 2
  auto e2 = cache.evict_one();
  FINFER_CHECK(e2.has_value() && e2->id == 2u); // idle session 2 next
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target test_prefix_cache`
Expected: FAIL.

- [ ] **Step 3: Implement `RadixPrefixCache` in `include/finfer/core/prefix_cache.hpp` and `src/core/prefix_cache.cpp`**

Store radix nodes keyed by `(parent_id, block_hash)` using ordered maps (`std::map`) for deterministic iteration; support both block-aligned pure-paged checkpoints and exact-token-length stateful checkpoints (`history_tokens` / `retire`). On `lookup()`, only update `last_hit_us` on the matched chain when `matched_tokens > 0`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cmake --build build && ctest --test-dir build -R test_prefix_cache --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt include/finfer/core/prefix_cache.hpp src/core/prefix_cache.cpp tests/test_prefix_cache.cpp
git commit -m "feat(core): implement RadixPrefixCache with stateful tiered eviction and zero-miss LRU guard"
```

---

### Task 4: `IParallelTopology` & `LockstepScheduler` (Single-Node `DP-Attn + EP` & Hybrid Checkpointing)

**Files:**
- Create: `include/finfer/core/parallel_topology.hpp`, `src/core/parallel_topology.cpp`
- Create: `include/finfer/core/scheduler.hpp`, `src/core/scheduler.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/test_scheduler.cpp`

**Interfaces:**
- Consumes: `IStatePool` (Task 2), `IPrefixCache` (Task 3), `Request`, `StepPlan`, `RankOrder`, `RankAnswer` (Task 1).
- Produces:
  - `finfer::ParallelConfig { uint32_t world_size; uint32_t attn_tp; uint32_t attn_dp; uint32_t dcp; uint32_t moe_ep; uint32_t moe_tp; }`
  - `finfer::IParallelTopology` (`config()`, `validate()`, `dp_group_of(rank)`, `tp_group_of(rank)`, `is_replicated_kv()`, `weight_shard_factor(WeightRole)`)
  - `finfer::SchedulerPolicy { uint32_t max_seqs_per_dp_rank; uint32_t prefill_chunk_tokens; std::vector<uint32_t> decode_buckets; bool has_recurrent_state; uint32_t page_tokens; }`
  - `finfer::IScheduler`:
    - `Status submit(Request req, uint64_t now_us)`
    - `void abort(uint64_t request_id, uint64_t now_us)`
    - `std::optional<StepPlan> schedule_step(uint64_t now_us)`
    - `void on_step_complete(const std::vector<RankAnswer>& answers, uint64_t now_us)`
    - `SchedulerMetrics metrics() const`
  - `finfer::LockstepScheduler : public IScheduler` (ctor: `LockstepScheduler(ParallelConfig, SchedulerPolicy, std::vector<std::unique_ptr<IStatePool>>, std::vector<std::unique_ptr<IPrefixCache>>)`)

- [ ] **Step 1: Write the failing tests in `tests/test_scheduler.cpp`**

```cpp
FINFER_TEST(scheduler_dp_attn_ep_dummy_pad_on_idle_rank) {
  // Pinning Review Focus #3: 2 DP ranks with EP=2; 1 request arrives -> rank 0 active, rank 1 gets dummy valid=0 pad
  finfer::ParallelConfig topo{.world_size = 2, .attn_tp = 1, .attn_dp = 2, .dcp = 1, .moe_ep = 2, .moe_tp = 1};
  finfer::LockstepScheduler sched(topo, policy, rank_pools, rank_caches);
  FINFER_CHECK(sched.submit(make_req(/*id=*/1, /*prompt=*/32, /*max_new=*/4, /*hashes=*/{11, 12}), 0).ok());
  auto plan = sched.schedule_step(0);
  FINFER_CHECK(plan.has_value());
  FINFER_CHECK_EQ(plan->rank_orders.size(), 2u);
  FINFER_CHECK_EQ(plan->rank_orders[0].active_rows, 32u);
  FINFER_CHECK_EQ(plan->rank_orders[1].active_rows, 0u);
  FINFER_CHECK_EQ(plan->rank_orders[1].padded_rows, 1u); // dummy pad row for lockstep collective
  FINFER_CHECK_EQ(plan->rank_orders[0].program_id, plan->rank_orders[1].program_id);
}

FINFER_TEST(scheduler_abort_and_exceeds_pool_zero_leaks) {
  // Pinning Review Focus #2: abort mid-decode frees all pages/slots; oversized prompt cleanly rejected
  FINFER_CHECK_EQ(sched.submit(make_req(99, /*prompt=*/10000, /*max_new=*/10, {}), 0).code,
                  finfer::ErrorCode::ExceedsPool);
  FINFER_CHECK(sched.submit(make_req(1, 32, 8, {11, 12}), 0).ok());
  auto step1 = sched.schedule_step(0);
  FINFER_CHECK(step1.has_value());
  sched.abort(1, 100);
  FINFER_CHECK_EQ(rank_pools[0]->stats().pages_used, 0u);
  FINFER_CHECK_EQ(rank_pools[0]->stats().slots_used, 0u);
}

FINFER_TEST(scheduler_recurrent_history_boundary_checkpoint) {
  // Hybrid GDN model: prefill pauses at history_boundary_tokens to checkpoint once, turn 2 hits prefix!
  // Turn 1: prompt=64, history_boundary=48 -> Turn 2: prompt=80 sharing first 48 tokens -> prefix_hit == 48
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target test_scheduler`
Expected: FAIL.

- [ ] **Step 3: Implement `SingleNodeTopology` and `LockstepScheduler`**

Implement topology validation (`attn_tp * attn_dp == world_size`, `moe_ep * moe_tp == world_size`, `world_size ∈ {1, 2, 4, 8}`). In `LockstepScheduler`:
- Route each incoming request to the DP group with longest `IPrefixCache` hit, tie-breaking by fewest active sequences then fewest used pages.
- On `Busy` during admission, evict via `IPrefixCache::evict_one()` + `IStatePool::drop_checkpoint()` and retry until admitted or cache empty.
- Prefill-first in `prefill_chunk_tokens` chunks (splitting a chunk at `history_boundary_tokens` for recurrent-state models to emit a `checkpoint`), then bucket-padded decode (`rows = 1`) across all running sequences.
- Under `DP-Attn + EP`, always emit `world_size` `RankOrder`s with identical `program_id`; any idle DP rank receives `active_rows = 0, padded_rows = 1` writing to its dedicated pad page.
- `abort(request_id)` immediately calls `release_lease()` on every owning rank and removes the request from waiting/running queues.

- [ ] **Step 4: Run test to verify it passes**

Run: `cmake --build build && ctest --test-dir build -R test_scheduler --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt include/finfer/core/parallel_topology.hpp src/core/parallel_topology.cpp include/finfer/core/scheduler.hpp src/core/scheduler.cpp tests/test_scheduler.cpp
git commit -m "feat(core): implement SingleNodeTopology and LockstepScheduler with DP-Attn+EP and GDN checkpointing"
```

---

### Task 5: `IModelGraph`, `IKernelImpl`, `IDeviceBackend` HAL Contracts & `GraphVerifier`

**Files:**
- Create: `include/finfer/hal/kernel_impl.hpp`
- Create: `include/finfer/hal/device_backend.hpp`
- Create: `include/finfer/graph/model_graph.hpp`
- Create: `src/graph/graph_verifier.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/test_graph_verifier.cpp`

**Interfaces:**
- Consumes: `Status`, `Result<T>`, `DType`, `StateDesc`, `PoolAct`, `RankOrder`, `RankAnswer`, `ParallelConfig` (Tasks 1 & 4).
- Produces:
  - `finfer::ShapeCtx { uint32_t tokens, seqs, max_ctx, kv_tokens_sum, num_layers; }`
  - `finfer::WhenPredicate { std::string var; uint32_t min_val; uint32_t max_val; }` + `matches(const ShapeCtx&) const`
  - `finfer::OpKind { Gemm, GroupedGemm, Attention, RecurrentStep, MoERoute, MoEAllToAll, CollectiveAllReduce, CollectiveAllGather, CollectiveReduceScatter, Norm, Elementwise, Sample, Embedding }`
  - `finfer::CostSignature` (symbolic FLOPs, weight bytes, activation bytes, KV/state bytes, comm bytes, `CommKind`, evaluated against `(ShapeCtx, ParallelConfig)`)
  - `finfer::IKernelImpl` (`prepare(ShapeCtx, WorkspaceReq&, TilingScratch&)`, `enqueue(StreamHandle, KernelBindings&, TilingScratch&)`, `is_graph_safe()`)
  - `finfer::ExecutionPlan`, `finfer::ModelGraph`, `finfer::ModelGraphBuilder`
  - `finfer::VerifiedPlan { const ModelGraph* graph; uint64_t total_weight_bytes; uint64_t peak_workspace_bytes; std::map<std::string, std::vector<GraphSegment>> segments; std::map<uint32_t, uint64_t> workspace_offsets; }`
  - `finfer::GraphVerifier::verify(const ModelGraph&) -> Result<VerifiedPlan>` (checks bounds, dtype edges, static workspace aliasing, `WhenPredicate` coverage completeness over declared var domain, and produces `GraphSegment` list partitioning around any `is_graph_safe() == false` ops)
  - `finfer::IDeviceBackend` (pure abstract interface implemented by `SimBackend` in Task 7 and CUDA/ROCm/Ascend HALs in Phase 2)

- [ ] **Step 1: Write the failing tests in `tests/test_graph_verifier.cpp`**

```cpp
FINFER_TEST(graph_verifier_catches_dtype_mismatch_and_when_gap) {
  // Pinning Review Focus #4:
  // 1. Producer writes BF16 buffer, consumer reads FP8E4M3 -> VerifyFailed
  // 2. OpNode has variants [1..16] and [33..128] while domain is [1..128] -> VerifyFailed (gap 17..32)
  // 3. Valid graph with one non-graph-safe op in middle of 3 ops -> partitioned into 3 segments: [Graph(0..0), Eager(1..1), Graph(2..2)]
}

FINFER_TEST(graph_verifier_workspace_aliasing_respects_liveness) {
  // Buffers A (live ops 0..1) and C (live ops 2..3) alias same workspace offset;
  // Buffer B (live ops 0..2) does NOT overlap A or C. Peak workspace < sum of individual sizes.
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target test_graph_verifier`
Expected: FAIL.

- [ ] **Step 3: Implement HAL headers, `ModelGraphBuilder`, and `GraphVerifier`**

Define `IKernelImpl` and `IDeviceBackend` with zero vendor types (opaque handles `StreamHandle`, `BufferHandle`, `GraphHandle`). Implement `GraphVerifier::verify()` with:
1. Buffer dtype & shape-bound checks across every `OpNode` read/write.
2. Exact interval-union check for `WhenPredicate` variants over the program's declared `[1, var_max]` domain (rejecting gaps and overlaps).
3. Linear-scan liveness analysis assigning non-overlapping static workspace offsets to transient buffers (`BufferKind::Workspace`).
4. `partition_graph_segments()` splitting any graph-enabled program into maximal contiguous `is_graph_safe()` segments around eager ops (so Ascend `ACL Graph` / CUDA Graph automatically handle dynamic-routing eager kernels).

- [ ] **Step 4: Run test to verify it passes**

Run: `cmake --build build && ctest --test-dir build -R test_graph_verifier --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt include/finfer/hal/ include/finfer/graph/ src/graph/ tests/test_graph_verifier.cpp
git commit -m "feat(graph): define multi-vendor HAL/IKernelImpl contracts and GraphVerifier"
```

---

### Task 6: `HwProfile`, Calibrated Cost Model + Roofline Fallback & `ParallelAdvisor`

**Files:**
- Create: `include/finfer/sim/hw_profile.hpp`, `src/sim/hw_profile.cpp`
- Create: `include/finfer/sim/cost_model.hpp`, `src/sim/cost_model.cpp`
- Create: `include/finfer/sim/parallel_advisor.hpp`, `src/sim/parallel_advisor.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/test_cost_and_advisor.cpp`

**Interfaces:**
- Consumes: `JsonValue` (Task 1), `ParallelConfig` (Task 4), `ModelGraph`, `OpNode`, `CostSignature`, `ShapeCtx` (Task 5).
- Produces:
  - `finfer::HwSpec { std::string name; uint64_t vram_bytes; double peak_bf16_tflops; double peak_fp8_tflops; double hbm_bw_gbps; double link_bw_gbps; double link_alpha_us; double eager_launch_us; double graph_launch_us; double compute_eff; double bw_eff; }`
  - `finfer::HwProfile` (`load_from_json(path)`, `from_analytical_spec(HwSpec)`, calibrated lookup tables per `(OpKind, DType)`)
  - `finfer::CostModel::estimate_op_us(const OpNode&, const ShapeCtx&, const ParallelConfig&, bool graph_mode) -> OpTimeEstimate` (log-linear interpolation over calibrated points when bracketed, else Roofline fallback; returns `{ total_us, compute_us, mem_us, comm_us, used_calibration }`)
  - `finfer::AdvisorQuery { uint32_t max_world_size = 8; double max_tpot_ms = 50.0; double max_ttft_ms = 2000.0; uint32_t target_ctx = 4096; double moe_imbalance_gamma = 1.2; }`
  - `finfer::ParallelCandidate { ParallelConfig config; bool feasible; uint64_t weight_bytes_per_rank; uint64_t free_kv_bytes_per_rank; double decode_step_ms_b1; double max_slo_output_tok_s; std::string reject_reason; }`
  - `finfer::ParallelAdvisor::recommend(const ModelGraph&, const HwProfile&, const AdvisorQuery&) -> std::vector<ParallelCandidate>` (prunes OOM configs, scores steady-state prefill & decode with MoE imbalance `gamma`, filters/ranks feasible candidates by SLO output throughput)

- [ ] **Step 1: Write the failing tests in `tests/test_cost_and_advisor.cpp`**

```cpp
FINFER_TEST(cost_model_interpolates_calibrated_table_and_falls_back_to_roofline) {
  // Pinning Review Focus #5:
  // 1. Inside calibrated GEMM M=[1, 16] table -> log-linear interpolated time, used_calibration == true
  // 2. Missing table / analytical-only HwProfile -> matches Roofline max(FLOPs/(eta*P), Bytes/(eta*B)) + launch_us
}

FINFER_TEST(parallel_advisor_prunes_oom_and_ranks_feasible_strategies) {
  // Pinning Review Focus #5:
  // 20 GiB MoE model on 8 GiB cards: world_size=1,2 pruned (OOM); world_size=4,8 survive and rank by SLO throughput
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target test_cost_and_advisor`
Expected: FAIL.

- [ ] **Step 3: Implement `HwProfile`, `CostModel`, and `ParallelAdvisor`**

Implement JSON deserialization for `HwProfile`, piecewise log-linear interpolation on calibrated tables (indexed by primary shape key such as `M`, `kv_tokens`, or `comm_bytes`), smooth analytical Roofline fallback, and `ParallelAdvisor::recommend()` enumerating all legal `world_size ∈ {1, 2, 4, 8}` single-node `(attn_tp, attn_dp, dcp, moe_ep, moe_tp)` combinations. Account for per-rank weight shard size, activations, static workspace, and `comm_reserve_bytes` (default 1 GiB) before computing available KV/slot capacity.

- [ ] **Step 4: Run test to verify it passes**

Run: `cmake --build build && ctest --test-dir build -R test_cost_and_advisor --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt include/finfer/sim/hw_profile.hpp src/sim/hw_profile.cpp include/finfer/sim/cost_model.hpp src/sim/cost_model.cpp include/finfer/sim/parallel_advisor.hpp src/sim/parallel_advisor.cpp tests/test_cost_and_advisor.cpp
git commit -m "feat(sim): add HwProfile calibration/Roofline cost model and ParallelAdvisor"
```

---

### Task 7: `SimBackend` & Same-Code Discrete-Event `TraceDriver` + `workload.toml` Exporter

**Files:**
- Create: `include/finfer/sim/sim_backend.hpp`, `src/sim/sim_backend.cpp`
- Create: `include/finfer/sim/trace_driver.hpp`, `src/sim/trace_driver.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/test_trace_sim.cpp`

**Interfaces:**
- Consumes: `IScheduler` (Task 4), `IDeviceBackend`, `VerifiedPlan` (Task 5), `CostModel` (Task 6).
- Produces:
  - `finfer::SimBackend : public IDeviceBackend` (executes `StepPlan` / per-rank `RankOrder`s using `CostModel`; step duration across ranks with collectives is `max_r(pool_act_us[r] + forward_us[r])`; accumulates per-op GPU-seconds and shape bucket counts)
  - `finfer::TraceRequest { uint64_t id, arrival_us, session_id; uint32_t prompt_tokens, output_tokens, history_boundary_tokens; std::vector<uint64_t> block_hashes; }`
  - `finfer::SimReport { double ttft_p50_ms, ttft_p90_ms, ttft_p99_ms, tpot_p50_ms, tpot_p90_ms, tpot_p99_ms, output_tok_per_s, prefix_hit_rate; uint64_t total_steps, evictions; std::map<std::string, double> op_gpu_seconds; std::vector<WorkloadBucket> workload_buckets; }`
  - `finfer::TraceDriver::run(IScheduler&, SimBackend&, const std::vector<TraceRequest>&) -> Result<SimReport>`
  - `finfer::export_workload_toml(const std::vector<WorkloadBucket>&, uint32_t samples = 32) -> std::string`

- [ ] **Step 1: Write the failing tests in `tests/test_trace_sim.cpp`**

```cpp
FINFER_TEST(trace_driver_deterministic_replay_and_prefix_hit_gain) {
  // Run the same 2-turn conversation trace twice through LockstepScheduler + SimBackend:
  // 1. Report metrics must be bit-identical across both runs.
  // 2. Turn 2 shares Turn 1 prefix -> prefix_hit_rate > 0.5 and Turn 2 TTFT < Turn 1 TTFT.
  // 3. export_workload_toml() emits valid [[sweep]] buckets whose total weight == total_steps.
}

FINFER_TEST(sim_backend_dp_attn_ep_straggler_barrier) {
  // Pinning Review Focus #3: Rank 0 processes 512 tokens while Rank 1 has dummy pad (1 token):
  // Lockstep barrier step duration equals max(t_rank0, t_rank1), strictly > t_rank1.
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target test_trace_sim`
Expected: FAIL.

- [ ] **Step 3: Implement `SimBackend` and `TraceDriver`**

In `TraceDriver::run()`: drive a virtual clock `now_us` using a deterministic event loop (inject arrived `TraceRequest`s with `arrival_us <= now_us` into `IScheduler::submit()`, call `schedule_step(now_us)`; if empty, jump `now_us` to next arrival; otherwise execute via `SimBackend`, advance `now_us += step_us`, synthesize `RankAnswer`s counting down each request's `output_tokens` to emit EOS, call `on_step_complete()`). Record exact per-request TTFT, per-token ITL/TPOT, and shape buckets `(program, groups, rows, context_pow2)` for `export_workload_toml()`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cmake --build build && ctest --test-dir build -R test_trace_sim --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt include/finfer/sim/sim_backend.hpp src/sim/sim_backend.cpp include/finfer/sim/trace_driver.hpp src/sim/trace_driver.cpp tests/test_trace_sim.cpp
git commit -m "feat(sim): implement SimBackend, same-code TraceDriver, and workload.toml exporter"
```

---

### Task 8: Reference Model Graphs (`toy-hybrid-moe` & Full `Qwen3.5-35B-A3B-MXFP4-FP8KV-FP8Attn`) + RTX 4090 Profile

**Files:**
- Create: `models/toy_hybrid_moe.hpp`, `models/toy_hybrid_moe.cpp`
- Create: `models/qwen35_35b_a3b.hpp`, `models/qwen35_35b_a3b.cpp`
- Create: `profiles/rtx4090_sm89_analytical.json`
- Modify: `CMakeLists.txt`
- Test: `tests/test_reference_models.cpp`

**Interfaces:**
- Consumes: `ModelGraphBuilder`, `GraphVerifier` (Task 5), `HwProfile`, `ParallelAdvisor` (Task 6).
- Produces:
  - `finfer::models::build_toy_hybrid_moe(const ParallelConfig&)` (4 layers: 3 recurrent + 1 attn, 8 experts top-2, small dims for fast CI)
  - `finfer::models::build_qwen35_35b_a3b_mxfp4(const ParallelConfig&, std::optional<uint32_t> num_layers = std::nullopt)` (40 layers = 10 × [3 GDN linear-attn + 1 Full-Attn GQA], 256 routed experts top-8 in `MXFP4` + 1 shared expert in `BF16`, `FP8E4M3` KV Cache & Attention, per-seq GDN recurrent state `bytes_per_seq`, `BF16` norms/routers/embeddings/lm_head; total weights ~18–20 GiB)
  - `profiles/rtx4090_sm89_analytical.json` (RTX 4090 `sm_89`: 24 GiB VRAM, 1008 GB/s HBM/GDDR6X, 330 TFLOPS FP8 / 165 TFLOPS BF16, PCIe Gen4 P2P ~25 GB/s, `graph_launch_us = 15`, `eager_launch_us = 6`)

- [ ] **Step 1: Write the failing tests in `tests/test_reference_models.cpp`**

```cpp
FINFER_TEST(qwen35_35b_a3b_mxfp4_verifies_and_fits_single_rtx4090) {
  auto profile = finfer::HwProfile::load_from_json(FINFER_SOURCE_DIR "/profiles/rtx4090_sm89_analytical.json");
  FINFER_CHECK(profile.ok());
  finfer::ParallelConfig cfg1{.world_size = 1, .attn_tp = 1, .attn_dp = 1, .dcp = 1, .moe_ep = 1, .moe_tp = 1};
  auto graph = finfer::models::build_qwen35_35b_a3b_mxfp4(cfg1);
  auto verified = finfer::GraphVerifier::verify(graph);
  FINFER_CHECK(verified.ok());
  // Weight footprint must land in realistic MXFP4 35B range (16..22 GiB) and fit on 24 GiB RTX 4090
  FINFER_CHECK(verified.value().total_weight_bytes >= 16ull * (1ull << 30));
  FINFER_CHECK(verified.value().total_weight_bytes <= 22ull * (1ull << 30));
  auto recs = finfer::ParallelAdvisor::recommend(graph, profile.value(), {.max_world_size = 4, .max_tpot_ms = 50.0});
  FINFER_CHECK(!recs.empty());
  FINFER_CHECK_EQ(recs.front().feasible, true);
}

FINFER_TEST(toy_hybrid_moe_verifies_for_ep2_and_dp2) {
  finfer::ParallelConfig cfg2{.world_size = 2, .attn_tp = 1, .attn_dp = 2, .dcp = 1, .moe_ep = 2, .moe_tp = 1};
  auto graph = finfer::models::build_toy_hybrid_moe(cfg2);
  FINFER_CHECK(finfer::GraphVerifier::verify(graph).ok());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target test_reference_models`
Expected: FAIL.

- [ ] **Step 3: Implement `toy_hybrid_moe`, `qwen35_35b_a3b`, and `profiles/rtx4090_sm89_analytical.json`**

Build the `OpNode` DAGs using `ModelGraphBuilder` with explicit `MXFP4`/`FP8E4M3`/`BF16` buffers, paged `FP8E4M3` KV state, per-sequence GDN recurrent state (`bytes_per_seq`), and `WhenPredicate` dispatch variants (`prefill` and `decode` programs, plus `MoEAllToAll`/`CollectiveAllReduce` ops when `world_size > 1`). Keep `num_layers` override optional for rapid debug slices.

- [ ] **Step 4: Run test to verify it passes**

Run: `cmake --build build && ctest --test-dir build -R test_reference_models --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt models/ profiles/rtx4090_sm89_analytical.json tests/test_reference_models.cpp
git commit -m "feat(models): add Qwen3.5-35B-A3B-MXFP4 and toy-hybrid-moe reference graphs + RTX 4090 profile"
```

---

### Task 9: `finfer-sim` CLI Binary (`--plan` / `--trace` / `--export-workload`) & End-to-End Test

**Files:**
- Create: `apps/finfer_sim_main.cpp`
- Create: `tests/fixtures/sample_agent_trace.jsonl`
- Modify: `CMakeLists.txt`
- Test: `tests/test_finfer_sim_cli.cpp`

**Interfaces:**
- Consumes: `LockstepScheduler` (Task 4), `GraphVerifier` (Task 5), `HwProfile`, `ParallelAdvisor` (Task 6), `SimBackend`, `TraceDriver`, `export_workload_toml` (Task 7), reference models (Task 8).
- Produces:
  - Executable `build/finfer-sim`:
    - `finfer-sim --model <qwen35-35b-a3b|toy-hybrid-moe> --profile <path> --plan [--max-cards 4] [--max-tpot-ms 50] [--json]`
    - `finfer-sim --model <...> --profile <path> --trace <jsonl> [--cards 1] [--attn-dp 1] [--moe-ep 1] [--chunk 2048] [--out-workload <toml>] [--json]`

- [ ] **Step 1: Write `tests/fixtures/sample_agent_trace.jsonl` and failing CLI test in `tests/test_finfer_sim_cli.cpp`**

Create a 6-request multi-turn coding-agent JSONL trace fixture (3 sessions × 2 turns sharing system prompt + turn-1 history boundaries). Write `test_finfer_sim_cli.cpp` invoking `finfer-sim --plan --json` and `finfer-sim --trace ... --out-workload ... --json`, asserting exit code 0, valid JSON output with `recommendations` / `prefix_hit_rate > 0.0` / `ttft_p50_ms > 0.0`, and non-empty `workload.toml` containing `[[sweep]]`.

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target test_finfer_sim_cli`
Expected: FAIL (`finfer-sim` target not built yet).

- [ ] **Step 3: Implement `apps/finfer_sim_main.cpp` and register executable in `CMakeLists.txt`**

Parse CLI flags cleanly (returning exit code 2 on invalid arguments with clear usage text), wire up `--plan` and `--trace` modes using the verified model graph, `HwProfile` (or analytical fallback if `--profile` omitted), `LockstepScheduler`, `RadixPrefixCache`, `FixedArenaStatePool`, and `SimBackend`. Print concise human-readable tables by default or strict JSON with `--json`.

- [ ] **Step 4: Run the full CTest suite to verify everything passes**

Run: `cmake --build build && ctest --test-dir build --output-on-failure`
Expected: PASS (all 9 test binaries green, 0 compiler warnings under `-Wall -Wextra -Werror`).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt apps/finfer_sim_main.cpp tests/fixtures/sample_agent_trace.jsonl tests/test_finfer_sim_cli.cpp
git commit -m "feat(cli): add finfer-sim CLI for parallelism advising and same-code trace simulation"
```
