# FInfer V2 — Agent Engineering Guidelines

This file defines the engineering invariants and architecture rules for **FInfer Architecture V2** (Rust control plane + Python/FlashInfer/PyTorch execution plane) on branch `v2-rust-python`.

---

## 1. Repository & Environment Isolation

- **Worktree isolation**: All V2 code lives in `/home/lzy/finfer-v2` (branch `v2-rust-python` off `master`). Never modify `/home/lzy/FInfer` (`agentic-l2` V1 C++20 worktree).
- **Python 3.12 environment**: Use `/home/lzy/finfer-v2/.venv` (`torch` cu128, `flashinfer-python==0.7.7`, `safetensors`, `tokenizers`, `transformers`, `pytest`). Leave `/home/lzy/MiniInfer/.venv` untouched.
- **Rust offline builds**: Always pass `--offline` to Cargo commands using the local registry cache.

---

## 2. Six Architectural Invariants

1. **Model- and backend-agnostic Rust control plane**:
   - `crates/finfer-core` and `crates/finfer-control` MUST contain zero model-name branches (e.g., `"qwen"`, `"deepseek"`, `"llama"`) and zero backend-specific fields (e.g., FlashInfer `kv_indptr`).
2. **Startup-time assembly and validation**:
   - `EngineBuilder.build()` validates model compatibility, `PlanLayout` alignment, VRAM headroom, and `SyncRule` collective ordering at startup. Hot paths perform zero string or hash-map lookups.
3. **Upfront rejection & zero-allocation hot path**:
   - All FSM, `SyncRule`, and multi-state `CacheManager::try_reserve_all` checks run before writing `PlanRing`. Failed checks leak zero pages/slots and write zero bytes to `PlanRing`.
   - In-flight tracking uses fixed `[InFlightSlot; PLAN_RING_SLOTS]` (`K = 4`) with `(SlotId, Generation)` ABA protection and cancel masks—no per-step heap transaction allocations.
4. **Zero `libtorch` linkage in Rust**:
   - `finfer-py` (`_finfer_core*.so`) MUST NOT link `libtorch` (verified via `ldd` in `scripts/build_v2_ext.sh`).
5. **Fixed 64B `PlanHeader` & 128B-aligned `PlanLayout`**:
   - `PlanHeader` is strictly `#[repr(C, align(64))]`, `size_of == 64`, `align_of == 64`, `abi_version == 0x4649_0002`.
   - `PlanLayout.slot_bytes` and all field offsets are 128-byte aligned and non-overlapping.
6. **Tests & numerical gates first**:
   - Follow TDD. Every Rust change must pass `cargo test --workspace --offline` and `cargo clippy --workspace --all-targets --offline -- -D warnings` (zero warnings).
   - Every Python/Adapter/Model change must pass `pytest` numerical parity and zero-allocation checks.

---

## 3. Minimalism & Reporting

- Ship the smallest complete change that solves the task. Mark intentional trade-offs or deferred work with `// ponytail:` comments.
- Every report must include reproducible commands, observed test output, and explicit notes on what was skipped/not checked plus any known risks.
