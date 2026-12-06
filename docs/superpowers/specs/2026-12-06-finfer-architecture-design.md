# FInfer Architecture Design: Model-Agnostic Microkernel & Agent-First Inference Stack

**Date:** 2026-12-06  
**Status:** Approved (2026-12-06)  
**Target Domain:** Single-node multi-accelerator MoE LLM inference (Qwen / DeepSeek / Kimi), multi-vendor HAL (CUDA / ROCm / Ascend CANN), C++20.  
**v1 Validation Hardware:** NVIDIA RTX 4090 (`sm_89`, 24 GiB VRAM per card; single-card full-model bring-up & multi-card 4090 node scaling).  
**v1 Reference Model Target:** `intel-ai/Qwen3.5-35B-A3B-MXFP4-FP8KV-FP8Attn-CT-AutoRound` (Full Hybrid GDN linear attention + Full Attention + 35B/3B-active MoE, MXFP4 routed experts, FP8 KV/Attention).

---

## 1. Intent & The Why

Mainstream LLM inference engines are million-line Python/C++ monoliths trying to absorb the full Cartesian product in one codebase:

```text
models × precisions × hardware × parallelism × decoding tricks × workloads
```

This creates three structural failures:
1. **Slow specialization & PR gridlock:** Optimizing a specific MoE model for a specific workload and hardware forces changes inside shared code that serves hundreds of other models.
2. **Python GIL & host-path overhead:** Python orchestration bottlenecks high-concurrency scheduling, prefix-tree accounting, and multi-card coordination, while coupling serving logic tightly to PyTorch.
3. **Hostile to coding agents:** Agents cannot safely navigate millions of lines of dynamic dispatch branches, nor can they get fast, deterministic feedback when experimenting with kernels or engine policies.

`kern` proved that separating a thin model-agnostic runtime from per-model packages unlocks autonomous overnight agent optimization on the forward pass. However, `kern` leaves two major gaps for our needs:
- **Forward-pass-only optimization:** `kern`'s engine side (scheduler, prefix cache, parallelism policy) is frozen; agents cannot safely search engine-side optimizations, especially when hardware test hours are scarce.
- **CUDA-only binary coupling:** `kern` assumes raw `.cubin` + CUDA Driver VMM (`cuMemMap`) + PTX, which does not map cleanly onto AMD ROCm or Huawei Ascend CANN (where host-side tiling structs and `aclnn`/AscendC APIs are mandatory).

**FInfer's Core Principle: _Built by agents. Built for agents._**  
We build a minimal, zero-GIL **C++20 microkernel library** whose pure-host control plane (Scheduler, Radix Cache, State Pool, Parallelism Planner) runs identically on **two interchangeable backends**:
1. A **pure-CPU discrete-event simulator (`SimBackend`)** calibrated by a one-time 3–5 minute hardware micro-profile (AIConfigurator style), letting agents search parallelism strategies and evaluate Scheduler/Radix Cache changes offline in seconds.
2. A **multi-vendor accelerator backend (`AccelBackend`)** supporting CUDA, ROCm, and Ascend CANN with one process per accelerator, real-graph benchmarking, and statistical `e2e-logits` KL verification.

Every `(model, workload, hardware)` target lives in its own compact C++ specialization repo that imports the FInfer microkernel, composes or customizes components, and compiles two same-source binaries: `finfer-sim` and `finfer-serve`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Single-node multi-accelerator MoE serving (4–8 cards):** First-class support for Qwen (dense/MoE/GDN hybrid), DeepSeek (MLA + MoE), and Kimi (MLA + KDA + MoE), including decoupled Attention vs. MoE parallelism (`DP-Attn + EP`, `TP + EP`, `DCP`) and both paged KV and per-sequence recurrent states.
2. **Same-code dual-backend execution:** The exact same C++ `IScheduler`, `IPrefixCache`, `IStatePool`, and `IModelGraph` run unmodified on both `SimBackend` (CPU) and `AccelBackend` (real hardware).
3. **Calibrated offline simulation & parallelism advisor:** A 3–5 minute `finfer-profile` run generates `hw_profile.json` per machine/precision (with automatic analytical Roofline fallback when absent), enabling:
   - Static/analytical pruning to Top-K feasible single-node parallelism strategies under HBM and TTFT/TPOT SLO constraints.
   - Fast offline discrete-event trace replay to judge whether Agent-authored Scheduler or Radix Cache optimizations are worth testing on real hardware.
4. **Multi-vendor portability (CUDA / ROCm / Ascend CANN):** Hardware-specific logic is strictly isolated behind `IDeviceBackend` and `IKernelImpl` (`prepare/tiling` + `enqueue`), with zero vendor assumptions leaking into the microkernel core.
5. **Agent-native verification & search loops:** Fast incremental C++ builds (seconds), deterministic simulation gates, hardware `e2e-logits` KL noise-floor gates, shape guards across all admitted batch sizes, and in-graph auto-tiling (`when` range synthesis).

### Non-Goals (v1)
- **Autonomous Multi-Agent Orchestrator (User Decision):** v1 delivers the rock-solid C++20 microkernel library, the 5 deterministic CLI tools (`finfer-profile`, `finfer-sim`, `finfer-serve`, `finfer-bench`, `finfer-test`), and the first reference specialization repo (`finfer-qwen35-35b-a3b`). External coding agents invoke these CLIs directly; an automated git-worktree dispatcher/orchestrator is deferred to v2.
- **Speculative Decoding / MTP Active Execution (Design Call):** `StepPlan` and `ExecutionPlan` reserve the `rows` axis so speculative rounds (`rows > 1`, `accept_count`) drop in cleanly later, but v1 executes `rows = 1` only (with on-device greedy + temperature/top-k/top-p sampling) to avoid v1 complexity around rolling back non-rollbackable GDN recurrent states.
- **Multi-node / cross-machine P-D disaggregation & distributed KV pools (e.g., Mooncake):** Out of scope for v1, though `IStatePool` and IPC boundaries are designed so multi-node/pooled tiers can be added without breaking core traits.
- **Python runtime / vLLM or SGLang host plugin:** FInfer v1 compiles standalone native C++ binaries. (If host-embedding is needed later, a thin C-ABI wrapper can be exposed over `IModelGraph`.)
- **Multi-model dynamic routing inside one server binary:** Each `(model, workload, hw)` repo owns its own specialized binary.
- **Training, LoRA hot-swapping, or beam search.**

### Anti-Goals (Failure Conditions Even If Code "Works")
- **Simulator-engine drift:** Maintaining a separate "toy scheduler/cache" in the simulator instead of executing the real production C++ components.
- **Model leakage into the microkernel:** Any `if (model == "deepseek")` or architecture-specific math inside `finfer-core`.
- **CUDA lock-in:** Relying on CUDA-only features (mandatory `cuMemMap` dynamic remapping, raw PTX-only ABI, host-less launch assumptions) that break Ascend CANN or ROCm.
- **Unverified agent gains:** Allowing an agent to land a kernel or scheduler change without passing both correctness gates and out-of-trace shape/stress guards.

---

## 3. Constraints

- **Language & Build:** C++20 (CMake + Ninja), zero Python GIL in serving or simulation hot paths, minimal external dependencies.
- **Process Model (User Decision):** **One process per accelerator** (`rank 0` Head + `rank 1..N-1` Workers) on a single node, isolating vendor driver contexts, simplifying NCCL/RCCL/HCCL initialization, and matching `kern`'s proven fault/lock isolation.
- **Hardware Access Budget (User Decision):** A one-time 3–5 minute micro-profiling calibration per target machine is acceptable; long multi-hour trial-and-error sweeps on real GPUs/NPUs for strategy search are not.
- **Weight Format:** Direct read from unmodified Hugging Face `safetensors` checkpoints with per-rank tensor slicing at load time (no offline pre-sharded weight duplication required).

---

## 4. Approaches Considered & Selection

| Approach | Summary | Key Tradeoffs |
| :--- | :--- | :--- |
| **A. Cross-Vendor Declarative Launch IR** (`kern` generalized) | Generalize `kern`'s `manifest.json` into a vendor-neutral binary Launch IR; load compiled ops and `.so` scheduler plugins dynamically. | Pure-data model topology is easy to diff/verify, **but** unifying CUDA `.cubin`, ROCm `.hsaco`, and AscendC host-side `TilingData`/`aclnn` into a static JSON launch ABI creates heavy glue bloat and forces agents to maintain two layers (IR generator + kernel code). |
| **B. C++20 Microkernel Library + Lightweight Execution Plan + Static Dual-Backend Assembly (Selected)** | FInfer provides a narrow C++20 microkernel library with 6 swappable interfaces. Each `(model, workload, hw)` repo statically links its chosen/customized Scheduler, Radix Cache, Parallelism Plan, `IModelGraph`, and `IKernelImpl`s into two same-source binaries: `finfer-sim` and `finfer-serve`. | Minimal cross-vendor friction (`IKernelImpl::prepare` natively handles AscendC tiling, cuBLASLt/hipBLASLt plans, and CUDA/HIP grids); C++ compiler provides instant static checking; zero sim-vs-serve code drift; keeps `kern`'s graph attribution, `when` auto-tiling, and KL gates. Tradeoff: requires a few seconds of incremental recompilation per specialization change. |
| **C. Independent Simulator + External Megakernel Compiler (MPK / IREE) + Thin C++ Shell** | Offline AIConfigurator-style simulator decoupled from runtime; forward pass compiled by external compiler (Mirage/IREE). | Rejected: breaks same-code offline evaluation of Agent-modified Scheduler/Radix Cache; MPK/IREE have poor maturity on Ascend CANN and hybrid recurrent MoE models. |

**Why Approach B was chosen:** It directly satisfies all user constraints—C++20 native, one-process-per-card, multi-vendor HAL without ABI contortions, and true same-code offline evaluation of engine policies before touching accelerators.

---

## 5. System Architecture

### 5.1 Repository Split

```text
FInfer/ (Reusable Microkernel Core Repo — rarely modified by model agents)
├── include/finfer/
│   ├── core/        # IStatePool, IPrefixCache, IScheduler, IParallelTopology, StepPlan, Types
│   ├── graph/       # IModelGraph, ExecutionPlan, OpNode, ShapeExpr, GraphVerifier
│   ├── hal/         # IDeviceBackend, IKernelImpl, Collective, Buffer, GraphHandle
│   ├── sim/         # SimBackend, HwProfile, RooflineModel, ParallelAdvisor, TraceDriver
│   ├── runtime/     # Head/Worker IPC, LockstepExecutor, WeightLoader (safetensors), HttpFront
│   └── harness/     # Profiler, BenchRunner, CandidateTiler, LogitsKlVerifier
├── src/
│   ├── core/        # Default reference implementations (Paged+Slot Pool, RadixCache, FCFS/Chunked Scheduler)
│   ├── sim/         # Discrete-event engine + AIConfigurator-style interpolation & Roofline fallback
│   ├── hal/
│   │   ├── cuda/    # CUDA Runtime/Driver + cuBLASLt + NCCL + CUPTI
│   │   ├── rocm/    # HIP Runtime + hipBLASLt + RCCL + rocprof
│   │   └── ascend/  # AscendCL + ACL Graph + HCCL + aclnn/AscendC + aclprof
│   └── harness/     # finfer-profile, finfer-bench, finfer-test implementations
└── tests/           # Pure-CPU property tests, determinism tests, fake-backend multi-rank tests

finfer-<model>-<workload>-<hw>/ (Per-Target Specialization Repo — Agent's Playground)
├── CMakeLists.txt   # Links finfer::core + finfer::sim / finfer::hal::<vendor>; builds sim & serve
├── model/           # ModelGraph builder (e.g. DeepSeek-V3 MLA+MoE, Qwen3.8 GDN+Attn) + weight bindings
├── kernels/         # Vendor/DSL kernel sources (CUDA / HIP / AscendC / TileLang-generated) + IKernelImpls
├── engine/          # Workload-specialized IScheduler, IPrefixCache, IParallelTopology overrides
├── profiles/        # hw_profile.json, target workload traces, baselines (e2e-logits parquet/bin)
└── agent/           # Agent briefs, gate scripts, optimization ledger
```

### 5.2 The Six Swappable Microkernel Interfaces

All control-plane components (`IStatePool`, `IPrefixCache`, `IScheduler`, `IParallelTopology`) are **strictly pure host C++** with zero HAL/driver headers and zero wall-clock calls (time is injected via `uint64_t now_us`).

#### 1. `IStatePool` — Model-Agnostic State Accounting
Inspired by `kern-pool`, the microkernel never knows what "KV Cache", "MLA latent", "GDN conv/SSM", or "KDA state" mean. A model declares opaque state descriptors:
- **Paged State (`bytes_per_token`, `page_tokens`):** Allocated in fixed-size pages; supports page-level copy-on-write sharing (`refcount`) across requests and partial-page copy on prefix fork.
- **Per-Sequence Slot State (`bytes_per_seq`):** Fixed-size recurrent/window state per active or checkpointed sequence. Every byte declared here **must be live across steps** (intra-step ring/scratch belongs in transient `Workspace`, avoiding `kern` lesson #100).

**Portability design (No mandatory VMM remap):** At startup, each rank pre-allocates fixed contiguous device arenas for paged state and slot state sized from remaining HBM capacity (leaving a configurable headroom for collectives like NCCL/RCCL/HCCL). Because addresses never relocate, `IStatePool` works identically across CUDA, ROCm, and Ascend CANN without requiring `cuMemMap`.

All allocation decisions return pure data `PoolAct` commands:
- `ZeroSlot { slot_id }`
- `CopyPartialPage { src_page, dst_page, valid_tokens }`
- `CopySlot { src_slot, dst_slot }`
- `FreePages / FreeSlot`

#### 2. `IPrefixCache` — Radix Tree & Hybrid Recurrent Checkpointing
Indexes frozen `Checkpoint`s by rolling token-hash chains (Radix Tree) over pure host structures:
- **Pure-paged models:** Checkpoint at every completed page boundary (zero-copy, refcount increment only).
- **Hybrid recurrent-state models (Qwen3.5/3.8 GDN, Kimi KDA):** Recurrent state cannot roll back. Checkpoints are created only at explicit high-value boundaries:
  1. `history_tokens` (measured by chat renderer as the end of multi-turn history before the generation prompt), and/or
  2. Request completion (`retire`, zero-copy slot handoff), or explicit API breakpoints (system prompt end).
- **Tiered Eviction Policy (swappable by Agent):** Default implements `kern`'s proven tiered policy for stateful checkpoints—evict superseded earlier turns of an active conversation first, then LRU across idle sessions, preserving shared multi-agent prefixes.

#### 3. `IScheduler` — Pure-Logic Step Planner
Consumes pending requests, active sequences, `IStatePool`, `IPrefixCache`, and `now_us`, and emits an immutable `StepPlan`:
- **Admission & Resource Leasing:** Default uses worst-case leasing (`prompt + max_tokens + spec_rows - 1`) to guarantee zero mid-decode preemption; Agents may swap in dynamic/preemptive or chunk-budgeted schedulers for specific workloads.
- **Unified Forward Shape Selection:** Like `kern`'s `Protocol`, the scheduler selects programs by `(BatchMode: ChunkedPrefill | DecodeStep | Mixed, groups, rows)` rather than hardcoded model names. Speculative decoding (`rows > 1`) is simply a wider step shape whose output includes `(tokens[groups, rows], accept_count[groups])`.
- **Bucket Padding:** Decode batches pad to configurable buckets (e.g., `1, 2, 4, 8, 16, 24, 32, 48, 64, ...`) so each bucket hits a captured device graph.

#### 4. `IParallelTopology` — Single-Node Decoupled Parallelism
Explicitly separates Attention and MoE parallelism over the single-node rank set `0..W-1` (`W ∈ {1, 2, 4, 8}`):
- Named rank groups: e.g., `attn_tp`, `attn_dp`, `dcp` (position-sharded context parallel), `moe_ep`, `moe_tp`.
- Determines per-rank weight slicing rules (row/column/expert shard binding directly against HF `safetensors` tensor names) and per-rank `IStatePool` ownership (replicated vs. owner-only pages + per-rank slots).
- Exposes collective ops (`AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`) as first-class `OpNode`s inside `IModelGraph`.
- **`DP-Attn + EP` Execution Contract (Design Call):** Under `DP-Attn + EP`, `IScheduler` co-schedules all DP ranks in lockstep into the same `ProgramId` per step (idle DP ranks receive a 1-token dummy pad row with `valid = 0` so collective barriers never deadlock). Each DP rank owns strict `IPrefixCache` affinity (no cross-rank KV migration in v1; new requests route to the DP rank holding the longest cached prefix, else fewest active sequences). `StepPlan` / `RankOrder` carries per-rank variable token counts alongside a shared program/bucket bound, and `SimBackend` models collective barriers as `max_r(t_r)` to capture per-rank stragglers.

#### 5. `IModelGraph` & `IKernelImpl` — Lightweight In-Memory Execution Plan
Instead of an opaque black-box `forward()` or a heavy cross-vendor JSON binary format, each model repo constructs a lightweight `ExecutionPlan` per program (`prefill`, `decode`, `round`, `load_once`) using a C++ Builder:

```cpp
struct OpNode {
  OpId id;
  std::string name;              // e.g. "l12.moe_grouped_gemm"
  OpKind kind;                   // GEMM, Attention, MoEComm, Recurrent, Norm, Collective, ...
  uint8_t stream_id = 0;         // v1 defaults to single stream 0; reserved for v2 multi-stream DAG
  std::vector<BufferUse> reads;  // Explicit BufferId / StateId + dtype + symbolic shape
  std::vector<BufferUse> writes;
  CostSignature cost_sig;        // Symbolic FLOPs, weight/act/KV bytes, comm bytes (for Sim + Roofline)
  std::vector<DispatchedKernel> variants; // Ordered list of (WhenPredicate, IKernelImpl*)
};

class IKernelImpl {
public:
  virtual ~IKernelImpl() = default;
  // Host-side tiling / plan setup (AscendC TilingData, cuBLASLt/hipBLASLt algo, grid/block).
  // Runs once per (OpNode, BucketShape) before graph capture or eager dispatch.
  virtual Status prepare(const ShapeCtx& ctx, WorkspaceReq& ws_req, TilingScratch& tiling) = 0;
  // Hot-path device launch. Must be allocation-free and graph-capturable when graph_safe == true.
  virtual Status enqueue(StreamHandle stream, const KernelBindings& bindings,
                         const TilingScratch& tiling) = 0;
  virtual bool is_graph_safe() const = 0;
};
```

**Why this abstraction is the sweet spot:**
- **Multi-vendor native & flexible kernel packaging (Design Call):** `FInfer` core ships only a thin HAL plus thin wrappers over vendor math/comm primitives (`cuBLASLt`/`NCCL`, `hipBLASLt`/`RCCL`, `aclnn`/`HCCL`) and minimal canonical kernels used by `finfer-profile`. Model-specific fused or DSL kernels (FlashInfer, DeepGEMM/DeepEP, AITER, TileLang, Triton, AscendC) live in the per-`(model, workload, hw)` repo and may be either statically linked via CMake or runtime-loaded (`.cubin`/`.hsaco`/`.so`) behind `IKernelImpl`—the microkernel is agnostic to how `enqueue()` dispatches device code. Specialization repos can also register custom `IKernelImpl`s directly into `finfer-profile` to re-calibrate `hw_profile.json`.
- **Dynamic MoE Routing & Graph Capture (Design Call):** For graph-captured decode steps (`is_graph_safe() == true`), MoE `AllToAll` dispatch/combine and Grouped GEMM use pre-allocated static max-capacity buffers with device-resident token/expert count & offset buffers (zero D2H sync). If a vendor op or custom kernel requires host-side routing metadata (`is_graph_safe() == false`), `AccelBackend` automatically partitions the `ExecutionPlan` into maximal graph-captured segments around eager regions rather than disqualifying the whole step from graph capture.
- **Single-Stream v1, Multi-Stream-Ready IR (Design Call):** v1 executes sequentially on `stream_id = 0` with synchronous lockstep scheduling (`RankOrder` -> `RankAnswer`) to maximize determinism and keep `GraphVerifier` workspace aliasing, `SimBackend` timing, and `finfer-bench` attribution simple. `OpNode::stream_id` and explicit read/write sets reserve clean room for v2 multi-stream compute-comm overlap and 1-step-ahead async scheduling without breaking `IModelGraph`.
- **Millisecond Static Verifier (`verify_graph`):** Before allocating a single byte on hardware, FInfer validates all symbolic shape bounds, dtype matches, buffer liveness (enabling static workspace aliasing/reuse), `when` predicate completeness, and state read/write contracts.
- **In-Graph Auto-Tiling & Attribution:** Because every kernel call is an `OpNode`, the executor can wrap/tag each op with hardware profiler records (CUPTI/rocprof/aclprof) and swap candidate `IKernelImpl`s per `OpNode` without changing model code.

#### 6. `IDeviceBackend` — Dual Backend Contract

| Capability | `SimBackend` (Pure CPU) | `AccelBackend` (`CUDA` / `ROCm` / `Ascend`) |
| :--- | :--- | :--- |
| Memory & State Arenas | Virtual capacity counters (exact bytes) | Fixed HBM pool + pinned host staging buffer |
| `PoolAct` Execution | Virtual transfer time (`bytes / hbm_bw`) | Enqueued on compute stream before step (strict ordering) |
| `ExecutionPlan` Run | Walks `OpNode`s matching `when`, queries `HwProfile` + Roofline -> advances virtual clock `Δt` | Captures/replays `cudaGraph`/`hipGraph`/`ACL Graph` per `(ProgramId, BucketVars)` or runs eager |
| Collectives | Analytical/profiled intra-node link model (`NVLink`/`xGMI`/`HCCS`/`PCIe`) | `NCCL` / `RCCL` / `HCCL` initialized via Head rendezvous |
| Output Tokens | Deterministic length/EOS from Trace | Real argmax / GPU sampling kernel |

### 5.3 Multi-Card One-Process-Per-Card Runtime (Single Node)

Following `kern`'s proven single-node/multi-process architecture ([serve.md](file:///home/lzy/FInfer/kern/docs/serve.md#L402-L430)):
- **Rank 0 (Head Process):** Owns the OpenAI-compatible HTTP server, Tokenizer/Chat Renderer, `IScheduler`, `IPrefixCache`, and **one pure-host `IStatePool` mirror per rank** (`0..W-1`), plus its own Rank 0 `AccelBackend`.
- **Ranks 1..W-1 (Worker Processes):** Each owns only its local `AccelBackend`, local weights, and local HBM state arena. No scheduling or prefix-tree logic runs on workers.
- **IPC Transport (Single Node):** Unix Domain Socket (handshake & control) + lock-free POSIX shared-memory ring buffer for per-step `RankOrder` / `RankAnswer` (avoiding TCP/JSON serialization overhead on every decode step; sub-20µs round-trip).
- **Lockstep Execution Rule:** Head dispatches `RankOrder { acts, program_id, vars, input_fills }` to all remote workers first, then enqueues Rank 0's own work, then synchronizes/collects `RankAnswer`s. This guarantees collective kernels (`AllReduce` / `AllToAll`) enter simultaneously on all cards without deadlocking.
- **Driver-Lock Safety Rule (from `kern` [lessons.md](file:///home/lzy/FInfer/kern/docs/lessons.md#L134-L169)):** Completion polling and IPC threads never invoke vendor driver APIs while compute streams are executing; completion notifications use stream-enqueued markers/events read safely on the owning rank thread.

---

## 6. Calibrated Simulator & Parallelism Advisor (`finfer-sim`)

### 6.1 Step 1: One-Time Micro-Profile Calibration (`finfer-profile`)

Run once per target machine & precision (3–5 minutes total) to generate `hw_profile.json`:
1. **Hardware Discovery:** Queries device count, HBM capacity, interconnect topology (NVLink/xGMI/HCCS vs PCIe), clock/TDP baseline.
2. **Primitive Micro-Benchmarks (behind L2 flush):**
   - **Dense GEMM:** Sweeps `M ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096}` × representative `(N, K)` shapes (from model config or canonical grid) at target dtypes (`bf16`, `fp8`, `w4a16`/`fp4`).
   - **Attention (GQA & MLA):** Sweeps `(batch, q_len, kv_len)` across short (1k) to long (128k+) contexts to capture true bandwidth/occupancy ceilings (explicitly avoiding pure-FLOP mispredictions on absorbed MLA decode).
   - **MoE Primitives:** Local Grouped GEMM + intra-node `AllToAll` dispatch/combine across `{2, 4, 8}` ranks at varying token counts & active experts (`top_k`).
   - **Recurrent / Linear Attention Step:** Per-token & per-seq state scan/update (GDN/KDA).
   - **Collectives:** `AllReduce`, `AllGather`, `ReduceScatter` across `{2, 4, 8}` ranks for payload sizes `4 KB .. 64 MB`.
   - **Fixed Tax:** Eager per-kernel launch overhead vs. captured graph replay overhead.

**Interpolation & Fallback:** For any `(OpKind, shape)` encountered during simulation:
- If bracketed in `hw_profile.json`, perform piecewise log-linear interpolation over the calibrated table.
- If `hw_profile.json` is missing or a shape lies outside profiled bounds, fall back to the **Analytical Roofline Model**:
  $$t_{\text{op}} = \max\left(\frac{\text{FLOPs}}{\eta_{\text{compute}} \cdot P_{\text{peak}}},\ \frac{\text{Bytes}_{\text{HBM}}}{\eta_{\text{bw}} \cdot B_{\text{HBM}}}\right) + t_{\text{launch}}$$
  with collective latency $t_{\text{comm}} = \alpha_{\text{link}} + \frac{\text{CommBytes}}{B_{\text{link}}}$.

### 6.2 Step 2: Parallelism Strategy Advisor (`finfer-sim --plan`)

Given `(ModelGraph template, hw_profile.json, WorkloadSpec, SLO { max_ttft, max_tpot })`:
1. Enumerates legal single-node `(W, TP_attn, DP_attn, DCP, EP, TP_moe)` configurations.
2. Computes exact per-rank HBM footprint (`weights_shard + activations + workspace + comm_reserve`) and remaining KV/state token capacity; prunes OOM configs.
3. Evaluates steady-state prefill throughput and decode step time across feasible batch sizes `B` (incorporating MoE expert imbalance factor $\gamma \ge 1.0$, default `1.2` unless measured from trace).
4. Outputs a ranked Top-K table with theoretical Roofline ceiling, calibrated step time breakdown (Compute vs Weight-BW vs KV-BW vs Comm), max concurrency under SLO, and recommended parallelism candidates for full trace simulation.

### 6.3 Step 3: Same-Code Discrete-Event Trace Simulator (`finfer-sim --trace`)

- **Input Trace Format:** Standardized JSONL/Parquet trace recording per request `{ arrival_us, prompt_tokens, output_tokens, block_hashes[], history_boundary_tokens }` (directly ingesting SemiAnalysis AgentX traces, ShareGPT, or traces exported from `finfer-serve`).
- **Execution:** Runs the **compiled production `IScheduler` + `IPrefixCache` + `IStatePool` + `IModelGraph`** in a deterministic single-threaded event loop driven by `SimBackend`.
- **Outputs:**
  1. End-to-end metrics: TTFT (p50/p90/p99), TPOT/ITL (p50/p90/p99), Output tok/s, Request throughput, Prefix Cache hit rate, Slot/Page eviction counts, Queue wait time.
  2. Op-level time breakdown (total simulated GPU-seconds by `OpKind` and `OpNode`).
  3. Exported weighted `workload.toml` (shape buckets + call weights) ready to drive `finfer-bench` on real hardware.
- **Closed-Loop Fidelity Check:** Whenever a candidate runs on real hardware (`finfer-bench` or `finfer-serve --trace`), actual per-op times can update `hw_profile.json` and log `sim_vs_real_error`, keeping the simulator grounded in reality.

---

## 7. Agent Optimization Workflows ("Built by agents. Built for agents.")

In v1, FInfer delivers the **deterministic CLI substrate** (`finfer-profile`, `finfer-sim`, `finfer-serve`, `finfer-bench`, `finfer-test`) so any external coding agent (working in a repo checkout or `git worktree`) can iterate safely without a bespoke v1 orchestrator daemon.

### Loop 1: Engine-Side & Parallelism Optimization (Pure CPU — Seconds per Iteration)
Agents can modify `engine/` (Scheduler policies: chunk sizing, prefill-decode interleaving, bucket tables; Radix Cache policies: checkpoint frequency, recurrent-state eviction tiers) or `IParallelTopology`:
1. **Compile & Property Gate (<5s):** Incremental CMake build + deterministic invariant suite (no page/slot leaks, no starvation, deterministic replay across seeds, exact abort/cancel cleanup).
2. **Offline Sim Gate (5–30s):** Run `finfer-sim --trace` on:
   - The **target workload trace** (primary objective: SLO-constrained throughput / p50 & p99 ITL / TTFT).
   - A **stress guard suite** (bursty arrivals, low prefix hit, long-context whales, tight HBM budget) to prevent overfitting to a single trace.
3. **Promotion:** Only engine changes that clear the improvement bar (e.g., ≥2% objective gain with 0 guard regressions) are promoted to real hardware verification.

### Loop 2: Kernel & Graph Optimization (Hardware-Gated — Minutes per Iteration)
Adopting and generalizing `kern`'s high-signal harness:
1. **Real-Graph Attribution (`finfer-bench`):** Runs weighted `workload.toml` (from sim or live `finfer-serve --trace`) on real hardware with L2 flush and real prefix-replicated KV/state. Attributes per-op execution time via vendor profiler hooks (CUPTI / rocprof / `aclprof`, or event fallback), computes Roofline utilization per op, and identifies top-headroom targets.
2. **Focused Agent Execution:** External agents take non-overlapping `OpNode` targets (or adjacent fusion opportunities) with a focused sub-workload, editing `kernels/` (CUDA / HIP / AscendC / TileLang-compiled) and `model/` (`ModelGraph`).
3. **Three Mandatory Hardware Gates:**
   - **Static Gate (`verify_graph`):** Millisecond shape/dtype/bound/liveness verification.
   - **Correctness Gate (`finfer-test e2e-logits`):** Multi-step teacher-forcing over a curated prompt set (including deep context and long decode to catch recurrent-state drift). Verdict uses baseline's own cross-batch replay noise floor (`mean KL ≤ noise + 3·SE`, exit `0 PASS / 1 FAIL / 2 INCONCLUSIVE`), plus top-flip regret reporting. On `FAIL`, optional span-level diff isolates the exact diverging `OpNode`.
   - **Perf & Shape Guard:** Must beat main on weighted `workload.toml` **and** regress by ≤2% on *every* admitted batch/context bucket (preventing trace-overfit kernels from collapsing at unseen high batch sizes).
4. **In-Graph Auto-Tiling (`finfer-bench --candidates`):** Agents can emit multiple kernel/tile variants for an `OpNode` without writing standalone microbenchmarks; `finfer-bench` measures all variants inside the real captured graph, verifies KL equivalence, and automatically synthesizes minimal `when: {var, min, max}` dispatch ranges above measurement noise, then confirms the merged plan end-to-end.

---

### 7.1 v1 Bring-Up & Validation Strategy on RTX 4090 (`sm_89`, 24 GiB VRAM)

Hardware characteristics shaping v1 verification on **RTX 4090**:
- **Full-Model Fit on 24 GiB VRAM:** `Qwen3.5-35B-A3B-MXFP4-FP8KV-FP8Attn-CT-AutoRound` weights occupy ~18–20 GiB (MXFP4 routed experts + BF16/FP8 shared experts, GDN, attention, embeddings/lm_head). A **single RTX 4090 (24 GiB)** fits the **entire full-layer 35B-A3B model** with ~4–6 GiB remaining for FP8 KV Cache, GDN per-seq recurrent slots, and workspace; a **multi-card RTX 4090 node (2×/4×/8×)** scales KV capacity and tests single-node `EP` / `TP` / `DP-Attn + EP` over PCIe/NCCL.
- **Ada Lovelace (`sm_89`) Precision Path:** `sm_89` provides native **FP8 Tensor Cores** (`e4m3`/`e5m2`), but **no native MXFP4 hardware instructions**—so v1 CUDA MXFP4 kernels perform on-the-fly block-scale (`E8M0` + `E2M1`) dequantization in registers to FP8/BF16 before Tensor Core MMA.

v1 uses a three-tier validation ladder:

1. **Tier 1 — Pure-CPU Multi-Card Full-Model Simulation (`finfer-sim`):**
   - Simulates the **full-layer `Qwen3.5-35B-A3B-MXFP4`** across **single-node 1×/2×/4×/8× RTX 4090 (and target server GPU/NPU) topologies** (`DP-Attn + EP`, `TP + EP`) using `hw_profile.json` calibrated by `finfer-profile` on RTX 4090 (with analytical Roofline fallback).
   - Evaluates Agent-modified `IScheduler`, `IPrefixCache` (`history_tokens` checkpointing & tiered eviction), and `ParallelAdvisor` offline in seconds before spending GPU time.
2. **Tier 2 — Real-GPU End-to-End Bring-Up (`RTX 4090`, `CudaBackend`):**
   - **Exact-Integer Toy Model (`toy-hybrid-moe`):** Fast (<128 MiB VRAM) bit-exact oracle for CI/regression gating of paged KV, GDN-style per-seq state copy/zeroing, Radix Cache eviction, bucketed CUDA Graph capture, and **multi-process single-node IPC (`Head` + `Worker` over UDS + POSIX shm)**.
   - **Full `Qwen3.5-35B-A3B-MXFP4-FP8KV-FP8Attn` End-to-End (`finfer-qwen35-35b-a3b`):** Runs all layers on RTX 4090 (plus optional `--num-layers` slice flag for fast debug cycles) with direct `safetensors` MXFP4/FP8 loading, `sm_89` MXFP4 dequant-GEMM + FP8 KV/Attention + GDN kernels, `finfer-profile`, `finfer-bench` (CUPTI/event attribution + `--candidates` auto-tiling), `finfer-test e2e-logits` (KL vs. cross-batch noise floor), and `finfer-serve` OpenAI endpoint.
3. **Tier 3 — Non-CUDA HAL Portability (`RocmBackend` / `AscendBackend` in v1):**
   - Because AMD ROCm and Huawei Ascend hardware are not locally attached during v1, `CudaBackend` (`sm_89` RTX 4090) is the real-hardware-verified v1 backend, while `RocmBackend` and `AscendBackend` are delivered in v1 as **strict HAL contract skeletons + mock-tested interface parity** (enforcing `IKernelImpl::prepare()` for AscendC `TilingData`, segmented graph capture for `ACL Graph`, fixed non-VMM arenas, and `HCCL`/`RCCL` collective abstractions) ready to build and run on target machines.

---

## 8. Decisions Summary & Builder Scope

### User Decisions (Locked)
- **Architecture:** Approach B — C++20 microkernel library + lightweight in-memory Execution Plan + static dual-backend assembly (`finfer-sim` / `finfer-serve`).
- **v1 Target Hardware & Model:** **NVIDIA RTX 4090 (`sm_89`, 24 GiB VRAM)** targeting the **full `intel-ai/Qwen3.5-35B-A3B-MXFP4-FP8KV-FP8Attn-CT-AutoRound`** (Hybrid GDN + Full-Attn MoE), while preserving multi-vendor HAL contracts for AMD ROCm and Huawei Ascend CANN.
- **v1 Deliverable Boundary:** C++20 microkernel library + 5 deterministic CLI tools (`finfer-profile`, `finfer-sim`, `finfer-serve`, `finfer-bench`, `finfer-test`) + first reference specialization repo (`finfer-qwen35-35b-a3b`). **No multi-agent orchestrator in v1**—external coding agents drive the CLIs directly.
- **Simulation Mode:** One-time 3–5 min hardware micro-profile calibration (`hw_profile.json`) + pure-CPU discrete-event simulator evaluating the exact same Scheduler / Radix Cache code (with analytical Roofline fallback).
- **Multi-Card Process Model:** One process per accelerator.

### Design Calls Made (Please Review & Correct If Needed)
1. **RTX 4090 Full-Model + Toy-Oracle Bring-Up:** Run full `Qwen3.5-35B-A3B-MXFP4` (~18–20 GiB weights) end-to-end on RTX 4090 (24 GiB VRAM, `sm_89` software-dequant MXFP4 -> FP8/BF16 Tensor Cores), paired with a fast `toy-hybrid-moe` exact-integer oracle for multi-process IPC and pool/cache regression tests (plus optional `--num-layers` for rapid debug runs).
2. **`rows = 1` Only in v1 (Speculative/MTP Reserved):** Reserve `rows` in `StepPlan` / `ExecutionPlan` for v2, but run `rows = 1` (greedy + temperature/top-k/top-p sampling) in v1 to avoid premature GDN recurrent-state rollback complexity.
3. **`DP-Attn + EP` Lockstep & Dynamic MoE Graph Capture:** Under `DP-Attn + EP`, DP ranks run lockstep with 1-token dummy pad rows on idle ranks and strict per-rank `IPrefixCache` affinity; graph-captured MoE uses pre-allocated static capacity + device-resident indirect offsets (zero D2H sync), automatically falling back to segmented graph+eager execution when a vendor kernel has `is_graph_safe() == false`.
4. **Thin HAL Core + Flexible Kernel Packaging:** `FInfer` core wraps only vendor math/comm libs (`cuBLASLt`/`NCCL`, `hipBLASLt`/`RCCL`, `aclnn`/`HCCL`) and canonical `finfer-profile` benchmarks; model-specific MXFP4/FP8/GDN/DSL kernels live in the specialization repo and may be statically linked or runtime-loaded (`.cubin`/`.hsaco`/`.so`) behind `IKernelImpl`.
5. **Single-Stream Sequential v1, Multi-Stream-Ready IR:** v1 executes sequentially on `stream_id = 0` with synchronous lockstep (`RankOrder` -> `RankAnswer`) for determinism; `OpNode::stream_id` reserves room for v2 multi-stream compute-comm overlap.
6. **Fixed HBM State Arenas & Single-Node SHM IPC:** Pre-allocate paged KV and per-seq slot arenas once at load time (zero `cuMemMap` VMM dependency for Ascend/ROCm portability); use Unix Domain Socket + POSIX shared-memory ring for sub-20µs single-node multi-process IPC.
7. **Correctness Gate:** Adopt `kern`'s `e2e-logits` teacher-forcing KL against baseline cross-batch noise floor (`noise + 3·SE`).

### Left to the Builder (Implementation Planning Phase)
- Concrete third-party C++20 libraries for HTTP server (e.g., Boost.Beast / cpp-httplib / uWebSockets), JSON (`nlohmann::json` / `simdjson`), CLI flags, logging, and tokenizer (e.g., `tokenizers-cpp` or pure C++ BPE).
- Exact CMake target structure, FetchContent/vcpkg dependency management, and CI test matrix (including verifying local CUDA Toolkit `nvcc` availability on the RTX 4060 machine).
- Concrete binary format of `e2e-logits` recording files and trace files (JSONL / compact binary / Parquet).
- Detailed memory layout of the POSIX shared-memory IPC ring and crash-recovery timeouts.
