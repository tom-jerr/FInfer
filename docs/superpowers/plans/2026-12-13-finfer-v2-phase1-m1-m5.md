# FInfer V2 Phase 1 (M1–M5) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the slim, composable FInfer Architecture V2 Phase 1 vertical slice (M1–M5): model/parallel-agnostic Rust control components (`RequestFSM`, `CacheManager`, `Scheduler`), NVIDIA AISim simulation host plugged with FInfer's own `finfer-control` scheduler & KV/state cache manager + `proptest` DST, zero-copy generic Pinned `PlanRing` over PyO3, pluggable `ParallelStrategy`, thin Python backend adapters, and real single-GPU `Qwen3-0.6B` execution aligned with HuggingFace reference.

**Architecture:** A 4-crate Rust workspace (`finfer-core`, `finfer-control`, `finfer-sim`, `finfer-py`) enforces upfront validation and atomic multi-state reservation before emitting generic scheduling facts via a fixed 64B `PlanHeader` + 128B-aligned `PlanLayout` into a Python-owned Pinned `torch.uint8` `PlanRing` (`K = 4`). Python executes thin startup wiring (`EngineBuilder.build()`), pluggable `ParallelStrategy`, and thin backend adapters (`FlashInferAttentionAdapter` 0.7.7, `TorchRefAttentionAdapter`, `KVStoreAdapter`, `NormAdapter`, `LinearAdapter`, `SamplerAdapter`) driving `Qwen3-0.6B`.

**Tech Stack:** Rust 1.98 (`pyo3 0.29`, `numpy 0.29`, `serde 1.0`, `serde_json 1.0`, `bytemuck 1.25`, `bitflags 2.13`, `proptest 1.11`), Python 3.12 (`/home/lzy/finfer-v2/.venv` via `uv` `cpython-3.12.12`: `torch` cu128, `flashinfer-python==0.7.7`, `safetensors`, `tokenizers`, `transformers`, `pytest`), NVIDIA AISim (`ai-dynamo/aisim` `aisim_core::replay` & `perfmodel` driven by `finfer-control`), NVIDIA RTX 4060 Laptop (SM89, 8188 MiB).

**Spec:** `docs/superpowers/specs/2026-12-13-finfer-v2-rust-python-design.md`

---

## Global Constraints

- Isolate all V2 work in sibling git worktree `/home/lzy/finfer-v2` on branch `v2-rust-python` off `master`; never modify `/home/lzy/FInfer` (`agentic-l2`).
- Zero model-name branches (e.g., `"qwen"`, `"deepseek"`) and zero backend-specific fields (e.g., FlashInfer `kv_indptr`) in `crates/finfer-core` and `crates/finfer-control`.
- `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace --offline` must pass with zero warnings.
- `PlanHeader` strictly `#[repr(C, align(64))]`, `size_of == 64`, `align_of == 64`, `abi_version == 0x4649_0002`; `PlanLayout.slot_bytes` aligned to 128 bytes; `PlanRing` uses `K = 4` slots; Phase 1 `max_in_flight = 1` with separated Prefill/Decode steps.
- `finfer-py` `.so` built via `scripts/build_v2_ext.sh` (`PYO3_PYTHON=/home/lzy/finfer-v2/.venv/bin/python cargo build --release -p finfer-py --offline`), verified zero `libtorch` linkage via `ldd`.
- Python environment: dedicated `/home/lzy/finfer-v2/.venv` (Python 3.12.12, required by `flashinfer-python==0.7.7`), leaving `/home/lzy/MiniInfer/.venv` untouched.
- Hardware budget on RTX 4060 (8188 MiB): static KV + workspace buffers `<= 4.5 GB` (`Qwen3-0.6B` BF16 weights `~1.5 GB`, `>= 1.5 GB` OS/PyTorch headroom).
- `Qwen3-0.6B` exact params (`/home/lzy/models/Qwen3-0.6B`): 28 layers, 16 Q heads, 8 KV heads, `head_dim=128`, QK-Norm (`q_norm`/`k_norm`), `hidden_size=1024`, `intermediate_size=3072`, `rms_norm_eps=1e-6`, `rope_theta=1000000`, `vocab_size=151936`, `tie_word_embeddings=true`, `bfloat16`.
- M4 decode memory invariant: `0` bytes net `torch.cuda.memory_allocated()` growth over 100 steady-state decode steps.
- M5 numerical invariant: Greedy decoding matches HuggingFace `Qwen3-0.6B` 100% over first 64 tokens across short/long/shared-prefix prompts; first-step logits cosine similarity `>= 0.999`.

## Review Focus

1. Unaligned, undersized, or non-pinned `PlanRing` buffer pointer passed across PyO3 → rejected at init with `ValueError` before any unsafe pointer write (pinned in Task 5).
2. Stale completion & Slot ABA: request A (`slot=0, gen=1`) cancelled while in-flight, slot reused by request B (`slot=0, gen=2`), late completion for A arrives → dropped without mutating B or double-freeing pages (pinned in Task 2).
3. Prefix hit or chunk boundary mid-page (`page_size=16`) or mismatched Hybrid horizons (`KV=8192`, `GDN=6144`) → `resume_position` aligns down to valid boundary, COW allocates fresh pages from `6144` without truncating `[6144..8192)` for concurrent sharers (pinned in Task 3 & Task 8).
4. Decode fast path (`num_page_updates == 0` on 15/16 steps) and page-aligned `seq_len % page_size == 0` → `kv_last_page_len = ((seq_len - 1) % page_size) + 1` (never `0`) and `apply_page_deltas` cleanly skipped (pinned in Task 6).
5. Simultaneous EOS + `cancel_mask` on the same step → request transitions cleanly once to `Cancelled`, zero page double-free and zero emitted trailing token (pinned in Task 2 & Task 4).

## File Structure Map

| Path (under `/home/lzy/finfer-v2`) | Responsibility |
|---|---|
| `AGENTS.md`, `.gitignore`, `Cargo.toml` | V2 workspace rules, tracked `docs/superpowers/`, 4-crate Cargo workspace |
| `crates/finfer-core/src/{lib,ids,abi,state,sync,config}.rs` | Pure contracts, 64B `PlanHeader`, `PlanLayout`/`Field<T>`, `StateSpec`/`RestorePlan`, `CollectiveSchedule`, `RuntimeConfig` |
| `crates/finfer-control/src/{lib,fsm,cache,scheduler,coordinator}.rs` | Standalone `RequestFSM`, multi-state `CacheManager` + `RadixCache`, upfront-rejection `Scheduler` + `[InFlightSlot; 4]`, `GroupCoordinator` |
| `crates/finfer-control/tests/dst.rs` | Offline `proptest` DST (1000+ seeds, Hybrid 3-state, preemption, ABA, deadlock, zero model-name check) |
| `crates/finfer-sim/src/{lib,aisim_adapter,perf_bridge,replay_harness}.rs` | NVIDIA AISim (`aisim_core::replay` + `perfmodel`) host plugged with FInfer's `finfer-control` `Scheduler` & `CacheManager` |
| `crates/finfer-py/src/{lib,ring_writer,bindings}.rs`, `scripts/build_v2_ext.sh` | Zero-`libtorch` PyO3 `cdylib` writing directly into pinned `PlanRing` raw pointer under `py.allow_threads` |
| `python/finfer/{__init__,specs,builder}.py` | Public specs, `EngineBuilder.build()` 4-step startup validator, `Engine.generate()` |
| `python/finfer/parallel/{base,mesh,single_gpu,tensor_parallel,attention_dp}.py` | Pluggable `ParallelStrategy` (`shard_weight`, `wrap_linear`, `export_sync_rule`) |
| `python/finfer/runtime/{plan_ring,kv_pool,executor}.py` | Pinned `torch.uint8` ring + slice `PlanView`, static `KVPool` + `page_table_gpu`, outer step loop |
| `python/finfer/adapters/{base,kv_store,attention_torch_ref,attention_flashinfer,norm,linear_torch,sampler}.py` | Thin backend adapters (`FlashInfer 0.7.7` pre-allocated + `batch_invariant` / `rmsnorm` / `append_paged_kv_cache` / `rope` / `sampling`, plus `TorchRef` oracle) |
| `python/finfer/models/qwen3.py`, `scripts/demo_qwen3.py` | Declarative `Qwen3-0.6B` model assembly, safetensors loader, CLI demo |
| `tests/test_{plan_ring_abi,adapters,parallel_and_builder,qwen3_e2e}.py` | ABI parity, adapter numerical & 0-alloc tests, parallel/builder tests, RTX 4060 HF parity |

---

### Task 1: Worktree Setup + `finfer-core` Contracts & 64B `PlanHeader` ABI

**Files:**
- Create (worktree `/home/lzy/finfer-v2`): `AGENTS.md`, `Cargo.toml`, `crates/finfer-core/Cargo.toml`, `crates/finfer-core/src/{lib,ids,abi,state,sync,config}.rs`
- Modify (in `/home/lzy/finfer-v2` only): `.gitignore`
- Test: `crates/finfer-core/tests/contracts.rs`

**Interfaces:**
- Consumes: none
- Produces:
  - `finfer_core::ids`: `ReqId(pub u64)`, `SlotId(pub u32)`, `Generation(pub u32)`, `SlotHandle { pub slot: SlotId, pub gen: Generation }`, `StateId(pub u16)`
  - `finfer_core::abi`: `ABI_VERSION = 0x4649_0002u32`, `PLAN_RING_SLOTS = 4usize`, `PlanHeader` (64B), `CoreOffsets`, `FieldLayout`, `ExtensionFieldSpec`, `PlanLayout { pub layout_id: u32, pub slot_bytes: usize, pub max_batch: u32, pub max_tokens: u32, pub max_page_updates: u32, pub max_state_ops: u32, pub core: CoreOffsets, pub extensions: Vec<ExtensionFieldSpec> }`, `Field<T>`
  - `finfer_core::state`: `StateKind` (`AppendOnly`, `SlidingWindow`, `Recurrent`, `Derived`, `Immutable`, `Speculative`), `StorageSpec`, `RollbackPolicy`, `PrefixReusePolicy`, `StateSpec`, `RestorePlan { pub matched_tokens: u32, pub resume_position: u32, pub restore_ops: u32, pub recompute_from: u32, pub estimated_reuse_cost: u64, pub estimated_recompute_cost: u64 }`
  - `finfer_core::sync`: `GroupId(pub u16)`, `CollectiveKind`, `IdlePolicy`, `CollectivePhase`, `CollectiveSchedule`, `SyncRule`, `CollectiveSchedule::validate_mesh_order(&[CollectiveSchedule]) -> Result<(), ContractError>`
  - `finfer_core::config`: `StepMode` (`Idle = 0`, `Prefill = 1`, `Decode = 2`), `RuntimeConfig`

- [ ] **Step 1: Create `/home/lzy/finfer-v2` worktree on `v2-rust-python` off `master`, initialize Python 3.12 `.venv` with `flashinfer-python==0.7.7`, update `.gitignore`, add V2 `AGENTS.md` and workspace `Cargo.toml`**

```bash
git -C /home/lzy/FInfer worktree add /home/lzy/finfer-v2 -b v2-rust-python master
uv venv --python 3.12 /home/lzy/finfer-v2/.venv
uv pip install --python /home/lzy/finfer-v2/.venv/bin/python torch flashinfer-python==0.7.7 safetensors tokenizers transformers pytest --torch-backend cu128
/home/lzy/finfer-v2/.venv/bin/python -c "import torch, flashinfer; assert flashinfer.__version__ == '0.7.7', flashinfer.__version__; print(torch.__version__, flashinfer.__version__)"
```
In `/home/lzy/finfer-v2/.gitignore`, remove `superpowers`, `specs`, `plans` ignore lines and add `.venv/`, `target/`, and `python/finfer/*.so`. Write `/home/lzy/finfer-v2/AGENTS.md` defining the Rust + Python V2 invariants (`cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --offline`, zero `libtorch` linkage, zero model-name branches in Rust). Copy `/home/lzy/FInfer/docs/superpowers/specs/2026-12-13-finfer-v2-rust-python-design.md` and this plan into `/home/lzy/finfer-v2/docs/superpowers/`.

Create `/home/lzy/finfer-v2/Cargo.toml` (`members = ["crates/finfer-core", "crates/finfer-control", "crates/finfer-sim", "crates/finfer-py"]`) and `/home/lzy/finfer-v2/crates/finfer-core/Cargo.toml` depending only on `serde`, `serde_json`, `bytemuck` (with `derive`), and `bitflags` (all verified in `~/.cargo/registry/cache`).

- [ ] **Step 2: Write the failing contract tests in `crates/finfer-core/tests/contracts.rs`**

```rust
use finfer_core::abi::{ABI_VERSION, PlanHeader, PlanLayout};
use finfer_core::sync::{CollectiveKind, CollectivePhase, CollectiveSchedule, GroupId, IdlePolicy};

#[test]
fn plan_header_is_64b_aligned() {
    assert_eq!(core::mem::size_of::<PlanHeader>(), 64);
    assert_eq!(core::mem::align_of::<PlanHeader>(), 64);
    assert_eq!(ABI_VERSION, 0x4649_0002);
}

#[test]
fn plan_layout_is_128b_aligned_and_disjoint() {
    let layout = PlanLayout::new_core(0, 64, 2048, 256, 64);
    assert_eq!(layout.slot_bytes % 128, 0);
    assert!(layout.validate().is_ok());
}

#[test]
fn collective_schedule_rejects_cross_rank_order_deadlock_and_partial_skip() {
    let r0 = CollectiveSchedule {
        schedule_id: 0,
        idle_policy: IdlePolicy::ParticipateWithZeroCount,
        phases: vec![
            CollectivePhase { group_id: GroupId(0), op: CollectiveKind::AllReduce, order: 0 },
            CollectivePhase { group_id: GroupId(1), op: CollectiveKind::AllToAll, order: 1 },
        ],
    };
    let r1 = CollectiveSchedule {
        schedule_id: 0,
        idle_policy: IdlePolicy::ParticipateWithZeroCount,
        phases: vec![
            CollectivePhase { group_id: GroupId(1), op: CollectiveKind::AllToAll, order: 0 },
            CollectivePhase { group_id: GroupId(0), op: CollectiveKind::AllReduce, order: 1 },
        ],
    };
    assert!(CollectiveSchedule::validate_mesh_order(&[r0, r1]).is_err());

    let bad_skip = CollectiveSchedule {
        schedule_id: 1,
        idle_policy: IdlePolicy::SkipWhenGroupIdle,
        phases: vec![CollectivePhase { group_id: GroupId(0), op: CollectiveKind::AllReduce, order: 0 }],
    };
    assert!(bad_skip.validate_idle_participation(false).is_err());
    assert!(bad_skip.validate_idle_participation(true).is_ok());
}
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cargo test -p finfer-core --offline --manifest-path /home/lzy/finfer-v2/Cargo.toml`
Expected: FAIL because `finfer-core` modules do not exist yet.

- [ ] **Step 4: Implement `finfer-core/src/{lib,ids,abi,state,sync,config}.rs`**

Implement the exact structs from Spec Section 5.1 & 6.1–6.3:
- `PlanHeader` with compile-time `const _: () = { assert!(size_of::<PlanHeader>() == 64 && align_of::<PlanHeader>() == 64); };` and `flags` (`bitflags`: `HAS_PREFILL = 1`, `HAS_DECODE = 2`, `IS_DUMMY = 4`).
- `PlanLayout::new_core(layout_id, max_batch, max_tokens, max_page_updates, max_state_ops)` computing 128B-aligned non-overlapping offsets after the 64B header for `req_slots`, `req_generations`, `q_lens`, `seq_lens`, `token_ids`, `page_delta_req_slots`, `page_delta_logical_pages`, `page_delta_physical_pages`, `state_op_codes`, `state_op_slots`, `state_op_args`, plus `extensions`.
- `Field<T>` providing `write_slice(base: *mut u8, slot_bytes: usize, values: &[T]) -> Result<(), ContractError>` checking alignment and `values.len() <= capacity`.
- `CollectiveSchedule::validate_mesh_order` verifying all schedules share identical `(order, group_id, op)` tuples, and `validate_idle_participation(all_group_idle)` rejecting `SkipWhenGroupIdle` unless `all_group_idle == true`.

- [ ] **Step 5: Run tests & clippy to verify pass**

Run: `cargo test -p finfer-core --offline --manifest-path /home/lzy/finfer-v2/Cargo.toml && cargo clippy -p finfer-core --all-targets --offline --manifest-path /home/lzy/finfer-v2/Cargo.toml -- -D warnings`
Expected: PASS, zero warnings.

- [ ] **Step 6: Commit**

```bash
git -C /home/lzy/finfer-v2 add AGENTS.md .gitignore Cargo.toml docs/superpowers crates/finfer-core
git -C /home/lzy/finfer-v2 commit -m "feat(core): add finfer-core contracts, 64B PlanHeader ABI, and CollectiveSchedule validators"
```

---

### Task 2: `finfer-control` Standalone `RequestFSM`, `Scheduler` (Upfront Rejection & `[InFlightSlot; 4]`), and `GroupCoordinator`

**Files:**
- Create: `crates/finfer-control/Cargo.toml`, `crates/finfer-control/src/{lib,fsm,scheduler,coordinator}.rs`
- Test: `crates/finfer-control/tests/control_unit.rs`

**Interfaces:**
- Consumes: `finfer_core::{ids::*, abi::*, sync::*, config::*}`
- Produces:
  - `finfer_control::fsm`: `RequestState` (`Queued`, `Admitted`, `Prefilling`, `Decoding`, `Preempted`, `Finished`, `Cancelled`, `Rejected`), `FsmEvent`, `RequestFSM::transition(&mut self, event: FsmEvent) -> Result<RequestState, FsmError>`
  - `finfer_control::scheduler`: `CachePort` trait (`reserve_step`, `release_request`, `match_prefix`, `bind_prefix`), `RequestInput { pub req_id: ReqId, pub prompt_tokens: Vec<u32>, pub max_new_tokens: u32, pub priority: u8 }`, `InFlightSlot` (`Free` | `InFlight { step_id: u64, entries: Vec<SlotEntry>, cancel_mask: u64 }`), `ScheduledStep { pub ring_slot: usize, pub header: PlanHeader }`, `Scheduler<C: CachePort>::new(config: RuntimeConfig, cache: C)`, `Scheduler::submit(&mut self, req: RequestInput) -> Result<SlotHandle, ScheduleError>`, `Scheduler::cancel(&mut self, handle: SlotHandle) -> Result<(), ScheduleError>`, `Scheduler::schedule_step(&mut self, epoch: u64, ring_writer: &mut dyn PlanTarget) -> Result<Option<ScheduledStep>, ScheduleError>`, `Scheduler::complete_step(&mut self, step_id: u64, sampled_tokens: &[u32], eos_mask: u64) -> Result<StepOutcome, ScheduleError>`
  - `finfer_control::coordinator`: `StepIntent { pub rank: u16, pub mode: StepMode, pub active_requests: u32 }`, `EpochDecision { pub collective_epoch: u64, pub actions: Vec<RankAction> }`, `GroupCoordinator::agree_epoch(&mut self, schedule: &CollectiveSchedule, intents: &[StepIntent]) -> Result<EpochDecision, ContractError>`

- [ ] **Step 1: Write the failing unit tests in `crates/finfer-control/tests/control_unit.rs`**

Cover:
1. Legal vs illegal `RequestFSM` transitions including `Decoding -> Preempted -> Queued -> Admitted`.
2. Upfront rejection: when `schedule_step` runs with insufficient cache capacity, `PlanTarget::write_count() == 0` and ring slots remain `Free`.
3. **Review Focus #2 (Slot ABA & stale completion)**: submit A (`slot=0, gen=1`), `schedule_step` puts it `InFlight`, `cancel(A)` marks `cancel_mask` and frees/bumps slot `gen=2` for B, then `complete_step` for A's `step_id` drops A's output without touching B or double-freeing pages.
4. **Review Focus #5 (Simultaneous EOS + cancel)**: `complete_step` receives `eos_mask = 1` on a slot whose `cancel_mask` bit is also `1` → request ends as `Cancelled` (no emitted trailing token, single page release).
5. `GroupCoordinator::agree_epoch` turns an idle rank into `Dummy` / `ZeroCount` when peer ranks are active, or `Skip` when all ranks are idle and policy is `SkipWhenGroupIdle`.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p finfer-control --test control_unit --offline --manifest-path /home/lzy/finfer-v2/Cargo.toml`
Expected: FAIL (`finfer-control` crate does not exist yet).

- [ ] **Step 3: Implement `fsm.rs`, `coordinator.rs`, and `scheduler.rs` (generic over `CachePort`, unit-tested against a `MockCache` in `control_unit.rs`)**

Ensure `schedule_step()` uses zero-sized typestate markers `DraftPlan -> CheckedPlan -> ReservedPlan` on the stack so writing to `PlanTarget` is statically unreachable unless both FSM/Sync checks and upfront capacity reservation succeeded. Keep `[InFlightSlot; PLAN_RING_SLOTS]` fixed-size with zero per-step heap transaction objects. Enforce Phase 1 `max_in_flight = 1` and separate `StepMode::Prefill` (chunked by `config.max_prefill_tokens`) vs `StepMode::Decode`.

- [ ] **Step 4: Run tests & clippy to verify pass**

Run: `cargo test -p finfer-control --test control_unit --offline --manifest-path /home/lzy/finfer-v2/Cargo.toml && cargo clippy -p finfer-control --all-targets --offline --manifest-path /home/lzy/finfer-v2/Cargo.toml -- -D warnings`
Expected: PASS, zero warnings.

- [ ] **Step 5: Commit**

```bash
git -C /home/lzy/finfer-v2 add Cargo.toml crates/finfer-control
git -C /home/lzy/finfer-v2 commit -m "feat(control): add standalone RequestFSM, upfront-rejection Scheduler, and GroupCoordinator"
```

---

### Task 3: `finfer-control` Standalone Multi-State `CacheManager` & `RadixCache` (`RestorePlan`)

**Files:**
- Create: `crates/finfer-control/src/cache.rs`
- Modify: `crates/finfer-control/src/{lib,scheduler}.rs`
- Test: `crates/finfer-control/tests/cache_multi_state.rs`

**Interfaces:**
- Consumes: `finfer_core::state::{StateSpec, StateKind, StorageSpec, PrefixReusePolicy, RestorePlan}`, `finfer_core::ids::*`, `finfer_control::scheduler::CachePort`
- Produces:
  - `finfer_control::cache`: `StateDemand { pub state_id: StateId, pub additional_pages: u32, pub needs_slot: bool }`, `PageDelta { pub slot: SlotId, pub logical_page: u32, pub physical_page: u32 }`, `ReservationReceipt`, `CacheManager` (implementing `CachePort`): `CacheManager::new(specs: Vec<StateSpec>, cost_gate_enabled: bool)`, `can_reserve_all(&self, demands: &[StateDemand]) -> bool`, `try_reserve_all(&mut self, handle: SlotHandle, demands: &[StateDemand]) -> Result<ReservationReceipt, CacheError>`, `commit_reservation(&mut self, receipt: ReservationReceipt) -> Vec<PageDelta>`, `release_request(&mut self, handle: SlotHandle)`, `match_prefix(&mut self, tokens: &[u32], recompute_cost_per_token: u64) -> RestorePlan`, `bind_prefix(&mut self, handle: SlotHandle, tokens: &[u32], resume_pos: u32) -> Result<Vec<PageDelta>, CacheError>`, `maybe_save_checkpoint(&mut self, handle: SlotHandle, pos: u32) -> bool`

- [ ] **Step 1: Write failing tests in `crates/finfer-control/tests/cache_multi_state.rs`**

Cover:
1. Atomic rollback: `StateSpec` #0 (`AppendOnly`) has free pages, `StateSpec` #1 (`Recurrent`) is full → `try_reserve_all` returns `Err(OutOfMemory)` and `StateSpec` #0 free page count is 100% unchanged.
2. **Review Focus #3 (`qwen3.5-0.8B` 3-state Hybrid)**: register `full_kv` (`AppendOnly`, `Paged(16)`), `gdn_state` (`Recurrent`, `FixedSlot`, `CheckpointBoundary`), `conv_state` (`SlidingWindow(4)`, `FixedSlot`, `CheckpointBoundary`). Insert prefix `0..8192` with KV up to `8192` and GDN/Conv checkpoints at `6144`:
   - `match_prefix(0..8500)` returns `matched_tokens == 8192`, `resume_position == 6144`, `recompute_from == 6144`.
   - `bind_prefix` for the new request creates COW pages from `6144` onward while keeping `[6144..8192)` intact and pinned/valid for a concurrent request reading `8192`.
3. Cost gate: when `estimated_reuse_cost >= estimated_recompute_cost`, `match_prefix` returns `resume_position == 0`.
4. Checkpoint exhaustion: when all `ckpt_slots` are actively pinned, `maybe_save_checkpoint` evicts an unreferenced LRU checkpoint if present, or returns `false` cleanly without failing the active decode step.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p finfer-control --test cache_multi_state --offline --manifest-path /home/lzy/finfer-v2/Cargo.toml`
Expected: FAIL (`cache` module missing).

- [ ] **Step 3: Implement `cache.rs` (`CacheManager` + `impl CachePort for CacheManager`) and verify `Scheduler<CacheManager>` recompute preemption (`Preempted -> Queued` releasing active pages/slots while preserving prompt + generated tokens in `Scheduler`)**

- [ ] **Step 4: Run tests & clippy to verify pass**

Run: `cargo test -p finfer-control --offline --manifest-path /home/lzy/finfer-v2/Cargo.toml && cargo clippy -p finfer-control --all-targets --offline --manifest-path /home/lzy/finfer-v2/Cargo.toml -- -D warnings`
Expected: PASS, zero warnings.

- [ ] **Step 5: Commit**

```bash
git -C /home/lzy/finfer-v2 add crates/finfer-control
git -C /home/lzy/finfer-v2 commit -m "feat(control): add multi-state CacheManager, RadixCache RestorePlan, and recompute preemption"
```

---

### Task 4: M1+M2 Verification — `proptest` DST Suite + `finfer-sim` NVIDIA AISim Engine Integration

**Files:**
- Create: `crates/finfer-control/tests/dst.rs`, `crates/finfer-sim/Cargo.toml`, `crates/finfer-sim/src/{lib,aisim_adapter,perf_bridge,replay_harness}.rs`, `crates/finfer-sim/tests/aisim_integration.rs`
- Modify: `crates/finfer-control/Cargo.toml` (`[dev-dependencies] proptest = "1.11"`)

**Interfaces:**
- Consumes: `finfer_core::*`, `finfer_control::{fsm::*, cache::*, scheduler::*, coordinator::*}`
- Produces:
  - `finfer_sim::perf_bridge`: `StepPerfModel` trait (`predict_prefill_us(num_tokens: u32, cached_tokens: u32) -> u64`, `predict_decode_us(batch_size: u32, total_kv_tokens: u32) -> u64`), `LookupPerfModel` (consumes hardware/AIConfigurator latency tables)
  - `finfer_sim::aisim_adapter`: `FinferSimEngine` wrapping `finfer_control::{Scheduler<CacheManager>, GroupCoordinator}` to implement AISim's engine step & KV/state-accounting callbacks (replacing AISim's built-in scheduler and KV block pool with FInfer's own `Scheduler` + multi-state `CacheManager`/`RadixCache`)
  - `finfer_sim::replay_harness`: `ReplaySpec`, `TraceRequest`, `ReplayReport { pub completed: usize, pub rejected: usize, pub mean_ttft_us: u64, pub p99_ttft_us: u64, pub mean_tpot_us: u64, pub prefix_hit_rate: f64, pub leaked_pages: u32 }`, `run_replay(spec: &ReplaySpec, requests: Vec<TraceRequest>, engine: &mut FinferSimEngine, perf: &dyn StepPerfModel) -> ReplayReport`, plus optional `upstream-aisim` Cargo feature hooking `third_party/aisim` (`aisim_core::replay` & `aisim_core::perfmodel`)

- [ ] **Step 1: Write `crates/finfer-control/tests/dst.rs` (`proptest` 1000+ cases) and `crates/finfer-sim/tests/aisim_integration.rs`**

`dst.rs` asserts across 1000+ randomized operation sequences (`Submit`, `ScheduleStep`, `CompleteStep`, `Cancel`, `Preempt`, `SaveCheckpoint`, `AgreeEpoch`):
1. Every `RequestFSM` state transition is valid; no request leaks pages/slots upon terminal completion (`Finished`/`Cancelled`/`Rejected`).
2. Hybrid 3-state invariants hold under random evictions, preemptions, simultaneous EOS + cancel (**Review Focus #5**), and `SlotId`/`Generation` reuse.
3. Zero model-name strings (`"qwen"`, `"deepseek"`, `"llama"`) exist in `crates/finfer-core/src` or `crates/finfer-control/src` (checked via `include_str!` / `std::fs::read_dir` unit test).

`aisim_integration.rs` replays both single-state (`Qwen3-0.6B` paged KV) and 3-state Hybrid (`qwen3.5-0.8B`) traces through `FinferSimEngine` + `run_replay` + `LookupPerfModel` under deterministic virtual time, verifying `ReplayReport` (`completed`, `mean_ttft_us`, `mean_tpot_us`, `prefix_hit_rate > 0.0`), preemption recovery, and `leaked_pages == 0`, with zero duplicated scheduler or KV logic inside `finfer-sim`.

- [ ] **Step 2: Run DST and sim tests to verify they fail**

Run: `cargo test --workspace --offline --manifest-path /home/lzy/finfer-v2/Cargo.toml`
Expected: FAIL (`dst.rs` fails until `finfer-sim` and test helpers exist).

- [ ] **Step 3: Implement `finfer-sim` (`aisim_adapter.rs`, `perf_bridge.rs`, `replay_harness.rs` + optional `upstream-aisim` Cargo feature targeting `third_party/aisim`)**

- [ ] **Step 4: Run full Rust workspace tests + clippy**

Run: `cargo test --workspace --offline --manifest-path /home/lzy/finfer-v2/Cargo.toml && cargo clippy --workspace --all-targets --offline --manifest-path /home/lzy/finfer-v2/Cargo.toml -- -D warnings`
Expected: PASS (all unit tests, 1000+ `proptest` DST seeds, AISim integration tests, zero clippy warnings).

- [ ] **Step 5: Commit**

```bash
git -C /home/lzy/finfer-v2 add crates/finfer-control crates/finfer-sim
git -C /home/lzy/finfer-v2 commit -m "feat(sim): add proptest DST suite and NVIDIA AISim adapter driven by finfer-control"
```

---

### Task 5: M3 — `finfer-py` PyO3 Zero-Copy Pinned `PlanRing` & Python `PlanRing` Views

**Files:**
- Create: `crates/finfer-py/Cargo.toml`, `crates/finfer-py/src/{lib,ring_writer,bindings}.rs`, `scripts/build_v2_ext.sh`, `python/finfer/{__init__,specs}.py`, `python/finfer/runtime/{__init__,plan_ring}.py`, `tests/test_plan_ring_abi.py`

**Interfaces:**
- Consumes: `finfer_core::*`, `finfer_control::scheduler::*`
- Produces:
  - `finfer_py` Python module `_finfer_core`:
    - `PyEngineCore(runtime_config_json: str, ring_ptr: int, ring_bytes: int, slot_bytes: int, num_slots: int)`
    - `submit_request(req_id: int, prompt_tokens: list[int], max_new_tokens: int, priority: int = 0) -> tuple[int, int]`
    - `cancel_request(slot: int, generation: int) -> None`
    - `schedule_step(epoch: int = 0) -> tuple[int, int, int, int, int, int, int] | None` *(returns `(ring_slot, step_id, step_mode, num_requests, num_tokens, num_page_updates, num_state_ops)`)*
    - `complete_step(step_id: int, sampled_tokens: list[int], eos_mask: int) -> list[tuple[int, int, int]]`
  - `python/finfer/runtime/plan_ring.py`: `PlanRing(layout: PlanLayoutSpec)`, `PlanRing.view(ring_slot: int, header_tuple) -> PlanView` (pre-sliced zero-copy `torch.Tensor` views over pinned `torch.uint8` buffer)

- [ ] **Step 1: Write failing tests in `tests/test_plan_ring_abi.py`**

Cover:
1. **Review Focus #1 (Buffer validation)**: passing unaligned `ring_ptr` (e.g., `ptr + 1`), undersized `ring_bytes < num_slots * slot_bytes`, or `num_slots != 4` raises `ValueError` at `PyEngineCore(...)` init without writing memory.
2. Zero-copy parity: submit 2 requests, call `schedule_step()`, verify `PlanHeader` fields and `req_slots`, `req_generations`, `q_lens`, `seq_lens`, `token_ids`, `page_delta_*` sliced directly by `PlanRing.view()` match exact expected values across `K = 4` wrap-around steps, with `ring.buffer.data_ptr()` unchanged.

- [ ] **Step 2: Run pytest to verify it fails**

Run: `/home/lzy/finfer-v2/.venv/bin/pytest /home/lzy/finfer-v2/tests/test_plan_ring_abi.py -v`
Expected: FAIL (`_finfer_core` extension not built / `python/finfer` missing).

- [ ] **Step 3: Implement `finfer-py` (`ring_writer.rs`, `bindings.rs` with `py.allow_threads`), `scripts/build_v2_ext.sh` (`PYO3_PYTHON=/home/lzy/finfer-v2/.venv/bin/python`, including `ldd` check failing if `libtorch` appears), `python/finfer/specs.py`, and `python/finfer/runtime/plan_ring.py`**

- [ ] **Step 4: Build extension and run ABI tests**

Run: `/home/lzy/finfer-v2/scripts/build_v2_ext.sh && PYTHONPATH=/home/lzy/finfer-v2/python /home/lzy/finfer-v2/.venv/bin/pytest /home/lzy/finfer-v2/tests/test_plan_ring_abi.py -v`
Expected: `build_v2_ext.sh` prints zero `libtorch` linkage; `pytest` PASS.

- [ ] **Step 5: Commit**

```bash
git -C /home/lzy/finfer-v2 add crates/finfer-py scripts/build_v2_ext.sh python/finfer tests/test_plan_ring_abi.py
git -C /home/lzy/finfer-v2 commit -m "feat(py): add zero-libtorch PyO3 PlanRing writer and Python zero-copy views"
```

---

### Task 6: M4 — Thin Python Backend Adapters (`KVStore`, `FlashInfer 0.7.7`, `TorchRef`, `Norm`, `Linear`, `Sampler`)

**Files:**
- Create: `python/finfer/runtime/kv_pool.py`, `python/finfer/adapters/{__init__,base,kv_store,attention_torch_ref,attention_flashinfer,norm,linear_torch,sampler}.py`, `tests/test_adapters.py`

**Interfaces:**
- Consumes: `PlanView` (`python/finfer/runtime/plan_ring.py`), `ModelConfig` (`python/finfer/specs.py`)
- Produces:
  - `KVPool(num_layers, num_kv_heads, head_dim, num_pages, page_size=16, max_batch, max_pages_per_req, dtype=torch.bfloat16, device="cuda")`
  - `KVStoreAdapter`: `apply_page_deltas(plan_view, kv_pool)` (no-op if `num_page_updates == 0`) & `append_kv(q, k, v, plan_view, kv_pool, layer_idx)` (wrapping `flashinfer.rope` + `flashinfer.page.append_paged_kv_cache`)
  - `AttentionAdapter`: `prepare(plan_view, kv_pool)` & `forward(q, k, v, kv_pool, layer_idx, out)` (`FlashInferAttentionAdapter` 0.7.7 with `use_cuda_graph=True` + optional `batch_invariant=True`, plus `TorchRefAttentionAdapter`)
  - `NormAdapter`: `rmsnorm(x, weight, eps, out=None)` & `fused_add_rmsnorm(x, residual, weight, eps)` (wrapping `flashinfer.norm`)
  - `LinearAdapter`: `TorchLinearAdapter(weight, bias=None)`
  - `SamplerAdapter`: `sample(logits, seeds, seq_lens, temperature, top_k, top_p) -> torch.Tensor` (wrapping `flashinfer.sampling` + greedy / deterministic seed)

- [ ] **Step 1: Write failing tests in `tests/test_adapters.py`**

Cover:
1. Assert `flashinfer.__version__ == "0.7.7"`.
2. `FlashInferAttentionAdapter` (including `batch_invariant=True` mode) vs `TorchRefAttentionAdapter` numerical parity (cosine similarity `>= 0.999`, max abs diff within BF16 tolerance) on variable-length Prefill chunks and Decode batches, explicitly testing **Review Focus #4**: `seq_len % page_size == 0` (`kv_last_page_len == page_size`, never `0`) and Decode fast path with `num_page_updates == 0` (skipping `apply_page_deltas`).
3. `KVStoreAdapter` (`append_paged_kv_cache` + RoPE) and `NormAdapter` (`flashinfer.norm.rmsnorm` / `fused_add_rmsnorm`) correctness against PyTorch reference slices.
4. **M4 zero-allocation invariant**: run 100 steady-state Decode steps (pre-warmed) and assert `torch.cuda.memory_allocated()` delta `== 0`.
5. `SamplerAdapter` (`flashinfer.sampling` + greedy) determinism across repeated seeded runs after simulated rollback.

- [ ] **Step 2: Run pytest to verify it fails**

Run: `PYTHONPATH=/home/lzy/finfer-v2/python /home/lzy/finfer-v2/.venv/bin/pytest /home/lzy/finfer-v2/tests/test_adapters.py -v`
Expected: FAIL (`adapters` module not found).

- [ ] **Step 3: Implement `kv_pool.py` and `adapters/{base,kv_store,attention_torch_ref,attention_flashinfer,norm,linear_torch,sampler}.py`**

In `FlashInferAttentionAdapter`: initialize `BatchPrefillWithPagedKVCacheWrapper` and `BatchDecodeWithPagedKVCacheWrapper` (`flashinfer 0.7.7`) with `use_cuda_graph=True` and static pre-allocated `float_workspace_buffer` + `paged_kv_*` buffers (zero per-step `cudaMalloc`), supporting `batch_invariant: bool = False`; in `prepare()`, compute CPU `[batch + 1]` `kv_indptr`/`qo_indptr`/`kv_last_page_len = ((seq_lens - 1) % page_size) + 1` directly from pinned host `plan_view` without GPU->CPU sync, and gather `kv_indices` on GPU from `kv_pool.page_table_gpu`. Wrap `flashinfer.page.append_paged_kv_cache`, `flashinfer.rope`, `flashinfer.norm`, and `flashinfer.sampling` cleanly without custom fused-kernel boilerplate.

- [ ] **Step 4: Run adapter tests on GPU**

Run: `PYTHONPATH=/home/lzy/finfer-v2/python /home/lzy/finfer-v2/.venv/bin/pytest /home/lzy/finfer-v2/tests/test_adapters.py -v`
Expected: PASS (all numerical parity, fast-path, and 0-byte memory delta assertions pass).

- [ ] **Step 5: Commit**

```bash
git -C /home/lzy/finfer-v2 add python/finfer/runtime/kv_pool.py python/finfer/adapters tests/test_adapters.py
git -C /home/lzy/finfer-v2 commit -m "feat(adapters): add static KVPool and thin FlashInfer/TorchRef/KVStore/Sampler adapters"
```

---

### Task 7: M5a — Pluggable `ParallelStrategy`, Declarative `Qwen3` Model, and `EngineBuilder` / `Executor`

**Files:**
- Create: `python/finfer/parallel/{__init__,base,mesh,single_gpu,tensor_parallel,attention_dp}.py`, `python/finfer/models/{__init__,qwen3}.py`, `python/finfer/builder.py`, `python/finfer/runtime/executor.py`, `tests/test_parallel_and_builder.py`

**Interfaces:**
- Consumes: `specs.py`, `adapters/*`, `runtime/{plan_ring,kv_pool}.py`, `_finfer_core.PyEngineCore`
- Produces:
  - `ParallelStrategy`: `SingleGPU`, `TensorParallel(tp)`, `AttentionDP(dp, attention_tp, moe_ep)`
  - `Qwen3(model_path: str)` producing `ModelConfig`, `StateSpec` (`paged_kv`), weight loader, and `forward_step(plan_view, kv_pool, attention_adapter, kv_store_adapter, positions, input_ids) -> logits`
  - `EngineBuilder(model, parallel, attention, cache=None, max_batch=16, max_seq_len=4096, page_size=16, vram_budget_gb=4.5).build() -> Engine`
  - `Engine.generate(prompts: list[str] | list[list[int]], max_new_tokens: int = 64, temperature: float = 0.0) -> list[GenerateOutput]`

- [ ] **Step 1: Write failing tests in `tests/test_parallel_and_builder.py`**

Cover:
1. `TensorParallel(tp=4)` and `AttentionDP(dp=8, attention_tp=1, moe_ep=8)` weight sharding shapes (`qkv_proj` col-shard, `o_proj` row-shard) and `export_sync_rule()` validation (detecting conflicting communicator phase ordering).
2. `EngineBuilder.build()` startup rejection when `page_size` is unsupported by the chosen `AttentionAdapter`, `vram_budget_gb` exceeds safe 4060 budget (`> 5.5 GB`), or `SyncRule` has a static deadlock order.

- [ ] **Step 2: Run pytest to verify it fails**

Run: `PYTHONPATH=/home/lzy/finfer-v2/python /home/lzy/finfer-v2/.venv/bin/pytest /home/lzy/finfer-v2/tests/test_parallel_and_builder.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `parallel/*`, `models/qwen3.py`, `builder.py`, and `runtime/executor.py`**

Ensure `Qwen3` implements exact config from `/home/lzy/models/Qwen3-0.6B/config.json`: `NormAdapter` (`flashinfer.norm.rmsnorm` / `fused_add_rmsnorm`, `eps=1e-6`), Q/K projections + per-head `q_norm`/`k_norm` (`head_dim=128`) before RoPE (`theta=1000000.0`), SwiGLU MLP, and tied LM head (`embed_tokens.weight`). `Executor` runs the outer Python loop (`schedule_step -> prepare -> forward -> sample -> complete_step`), tracking `preempted` requests' generated tokens in Rust so recompute preemption recovers cleanly.

- [ ] **Step 4: Run builder & parallel tests**

Run: `PYTHONPATH=/home/lzy/finfer-v2/python /home/lzy/finfer-v2/.venv/bin/pytest /home/lzy/finfer-v2/tests/test_parallel_and_builder.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git -C /home/lzy/finfer-v2 add python/finfer/parallel python/finfer/models python/finfer/builder.py python/finfer/runtime/executor.py tests/test_parallel_and_builder.py
git -C /home/lzy/finfer-v2 commit -m "feat(engine): add pluggable ParallelStrategy, declarative Qwen3, EngineBuilder, and Executor"
```

---

### Task 8: M5b — End-to-End RTX 4060 `Qwen3-0.6B` Verification & HuggingFace Reference Parity

**Files:**
- Create: `tests/test_qwen3_e2e.py`, `scripts/demo_qwen3.py`

- [ ] **Step 1: Write failing E2E tests in `tests/test_qwen3_e2e.py`**

Test against real `/home/lzy/models/Qwen3-0.6B` on RTX 4060:
1. **Single-request parity (short + chunked prefill crossing `page_size=16`)**: `EngineBuilder(model=Qwen3("/home/lzy/models/Qwen3-0.6B"), parallel=SingleGPU(), attention=FlashInferAttention()).build()` generates 64 greedy tokens matching HuggingFace `AutoModelForCausalLM` (`torch.bfloat16`) **100% token-for-token**, with step-0 logits cosine similarity `>= 0.999`.
2. **Radix prefix reuse + continuous batching + mid-flight cancellation (Review Focus #3 & #5)**: submit two requests sharing a 64+ token system prefix (plus one mid-page prefix overlap), cancel a third concurrent request mid-generation, verify surviving requests match HF greedy output 100%, cancelled request emits no tokens post-cancel, and `engine.free_pages() == engine.total_pages()` after all requests finish.
3. **Backend pluggability**: swap `attention=TorchRefAttention()` on the exact same `Qwen3` + `SingleGPU` + Rust control plane and verify identical 64-token greedy output.

- [ ] **Step 2: Run E2E test to verify it runs and catch any integration mismatch**

Run: `PYTHONPATH=/home/lzy/finfer-v2/python /home/lzy/finfer-v2/.venv/bin/pytest /home/lzy/finfer-v2/tests/test_qwen3_e2e.py -v -s`
Expected: Fix any integration bug exposed during real GPU `Qwen3-0.6B` bringup (e.g., RoPE layout, QK-Norm axis, or tied embedding casting) until all 3 E2E tests PASS.

- [ ] **Step 3: Add `scripts/demo_qwen3.py` and run full verification suite**

Run:
```bash
cargo test --workspace --offline --manifest-path /home/lzy/finfer-v2/Cargo.toml
cargo clippy --workspace --all-targets --offline --manifest-path /home/lzy/finfer-v2/Cargo.toml -- -D warnings
/home/lzy/finfer-v2/scripts/build_v2_ext.sh
PYTHONPATH=/home/lzy/finfer-v2/python /home/lzy/finfer-v2/.venv/bin/pytest /home/lzy/finfer-v2/tests -v
PYTHONPATH=/home/lzy/finfer-v2/python /home/lzy/finfer-v2/.venv/bin/python /home/lzy/finfer-v2/scripts/demo_qwen3.py --model /home/lzy/models/Qwen3-0.6B
```
Expected: 100% PASS across Rust tests, Clippy, `ldd` zero-`libtorch` check, Pytest unit+adapter+E2E tests, and CLI demo.

- [ ] **Step 4: Commit**

```bash
git -C /home/lzy/finfer-v2 add tests/test_qwen3_e2e.py scripts/demo_qwen3.py
git -C /home/lzy/finfer-v2 commit -m "test(e2e): verify Qwen3-0.6B parity, prefix reuse, and cancellation on RTX 4060"
```
