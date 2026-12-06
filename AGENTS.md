# FInfer — Agent Engineering Guidelines

This file defines the engineering invariants, architecture rules, benchmarking standards, and multi-agent optimization protocol for **FInfer**. All coding and optimization agents working in this repository must follow these guidelines.

---

## 1. Project Scope & Toolchain Invariants

- **Core stack**: Pure C++20 + CUDA (zero Python runtime dependencies in inference or serving paths). Python is restricted to offline reference comparisons and standalone benchmark clients (`scripts/`).
- **Build hygiene**:
  - Host C++ compiles with `clang++` under `-Wall -Wextra -Werror` (**zero warnings**).
  - CUDA compiles with `nvcc` (`-O3 --use_fast_math`).
  - Keep `compile_commands.json -> build/compile_commands.json` intact so `clangd` navigation always works.
- **Verification baseline**: Run `ctest --test-dir build --output-on-failure` after every code change and ensure 100% pass before committing.
- **Minimalism**: Ship the smallest complete change that solves the problem. Avoid speculative abstractions. Mark intentional trade-offs or deferred work with `// ponytail:` comments so technical debt stays discoverable.

---

## 2. Roofline Modeling (L1 / L2) & Simulation-First Workflow

Before writing kernel or scheduler optimizations, establish quantitative bounds for the active target GPU and model:

1. **L1 physical ceiling**: Derive theoretical compute and memory bandwidth ceilings for the **actual runtime dtype and environment** (verify real tensor-core throughput per dtype—e.g. BF16 vs FP16 rate differences—and real usable VRAM under the host OS/virtualization layer, leaving safety headroom to avoid OOM).
2. **L2 zero-overhead operator-flow ceiling**: Sum ideal per-operator compute and memory traffic across the model graph to separate algorithmic/fusion gaps from framework overhead.
3. **Simulate before deploying**: Prototype scheduling policies, prefix-cache eviction, and parallel topologies in the same-code discrete-event simulator (`finfer-sim` / `SimBackend`), continuously calibrated against real GPU profiles.

---

## 3. Inter-Process Communication (One Process Per GPU)

FInfer separates the **Head** (HTTP, tokenization, scheduling, prefix cache metadata) from **Workers** (one OS process per GPU). IPC must follow these rules:

| Concern | Required Design | Forbidden Anti-Pattern |
|---|---|---|
| **Control handshake** | Unix Domain Socket (UDS) for SHM descriptor exchange and readiness handshake | Polling temporary files |
| **Hot-path command/answer** | POSIX shared memory (SHM) with **bounded lock-free SPSC ring buffers** supporting in-flight pipelining and backpressure | Single-slot overwrite shared memory (drops commands on back-to-back submits) |
| **FD multiplexing** | Linux **`epoll`** (`epoll_create1(EPOLL_CLOEXEC)`) | `select()` or `poll()` |
| **Wait backoff** | **Three-tier backoff** (brief spin -> `sched_yield()` -> microsecond sleep) to keep lockstep RTT in the single-digit microsecond range | Sleeping immediately (`usleep`) on every wait (inflates RTT by ~50x) |
| **Timeout & crash detection** | Every blocking wait must accept a timeout (`ErrorCode::Timeout`) and detect peer death via `waitpid(WNOHANG)`, `kill(pid, 0)`, and a shared `closed` flag | Unbounded wait loops that hang Head forever if a Worker crashes |

---

## 4. Online Serving Architecture (`finfer-serve`)

### 4.1 Non-Blocking Network & Protocol Layer
- Single-threaded non-blocking **`epoll`** event loop (`EPOLLIN` / `EPOLLOUT` / `EPOLLRDHUP`, `TCP_NODELAY`, `SIGPIPE` ignored). Use `epoll_wait(..., 0)` while GPU work is active to overlap network I/O with stepping, and short timeouts when idle.
- On client disconnect, immediately mark the request aborted and reclaim waiting/active slots and KV pages.
- Provide OpenAI / vLLM-compatible endpoints:
  - `POST /v1/chat/completions` and `POST /v1/completions` with streaming SSE (`data: ...`, `[DONE]`, final `usage` object) and non-streaming JSON.
  - Accept `messages`, string `prompt`, `prompt_ids`, and **vLLM-style integer arrays `prompt: [id, ...]`** so external benchmark clients run identically against both `finfer-serve` and `vllm serve`.
  - Use a pure C++ Byte-Level BPE tokenizer with a streaming UTF-8 byte buffer so multi-byte characters never split mid-codepoint across SSE frames.

### 4.2 Continuous Batching & Hybrid Prefix Caching
- **Chunked prefill + continuous batched decode**: Interleave prefill chunks with CUDA-graphed batched decode steps; keep at most one prefill in flight to prevent long-prefill head-of-line stalls while advancing all active decode slots.
- **Hybrid Radix Prefix Cache** (for hybrid linear-attention + full-attention models):
  - Pair a refcounted, LRU-evicted paged KV pool with a GPU-resident linear-state (e.g. GDN/Mamba) checkpoint pool using D2D save/restore.
  - Checkpoint long prompts every `ckpt_stride` aligned tokens; for short multi-turn chat prompts, anchor a checkpoint at the first shared block boundary (system prompt) and final page-aligned boundary so Turn 2 and concurrent requests hit immediately without fragmenting long-context prefill chunks.
- **Memory-safe admission**: Require `free_or_evictable_pages >= unmatched_prompt_pages + ceil(max_tokens / page_size)` before admitting a request so burst spikes cannot exhaust the KV pool mid-decode.
- **Optional P99 fairness**: Prefix-locality admission maximizes throughput and median latency, but can delay 0%-hit cold requests during sharp bursts. Keep waiting-queue aging (starvation prevention) as an **optional scheduling knob** enabled when strict P99 TTFT SLAs require it.

### 4.3 Live Observability & Web Workbench
- Expose `GET /health`, `GET /v1/models`, `GET /v1/metrics`, `POST /v1/profile-ops`, and serve the live workbench UI at `GET /` (`web/index.html`).
- `/v1/metrics` must report live throughput, TTFT/TPOT percentiles, prefix cache hit rate, KV/state pool utilization, **per-stage engine overhead** (`tokenize`, `sched_radix`, `ipc_overhead`, `ckpt_save`, `ckpt_restore`, `prefill_gpu`, `decode_gpu`, `sse_flush`), recent step timeline, and **GPU per-operator attribution**.

---

## 5. Fair Online Benchmarking Standards

When comparing `finfer-serve` against full-optimization `vllm serve` or other serving stacks:

1. **Standalone external HTTP/SSE client**: Always benchmark over real sockets using an independent client (`scripts/bench_serving.py`). Never compare in-process C++ offline runs against another engine's HTTP server.
2. **Realistic, identical workloads**: Use real multi-turn/agentic workloads respecting the model's max context limit (e.g. `workloads/agentx_128_ctx32k.jsonl`, >100 requests) with deterministic block-level token expansion so every engine sees the exact same prefix-sharing structure.
3. **Time-varying fluctuating load**: Do not rely solely on static `QPS = inf` batch runs. Benchmark dynamic arrival schedules over time—multi-phase QPS waves + Gamma burstiness (`--schedule wave`), vLLM-style Poisson/Gamma (`--schedule gamma`), or scaled trace replay (`--schedule trace`)—using a **fixed `--seed`** so every engine receives the exact same arrival timeline.
4. **Full-opt baseline & exclusive GPU**: Enable all production optimizations on the baseline engine (prefix caching, state alignment, chunked prefill, CUDA graphs, matching `dtype`, `max-model-len`, `max-num-seqs`). Run one server at a time with exclusive GPU ownership and warmup.
5. **Complete metric reporting**: Report success/failure count, duration, peak concurrency, request/output/total throughput, **TTFT / TPOT / ITL / E2EL (mean, p50, p90, p99)**, and **time-windowed fluctuation tables** showing surge congestion and valley recovery—never omit unfavorable tail percentiles.

---

## 6. Autonomous Agent Optimization Loop

Every optimization iteration must follow **Profile -> Attribute -> Choose Strategy -> Implement -> Gate -> Benchmark**:

1. **Profile before editing**: Use `finfer-profile` / `/v1/profile-ops` and engine stage timings to identify real bottlenecks against L1/L2 ceilings. Do not spend effort on sub-2% paths.
2. **Libraries vs. custom kernels**:
   - Use mature libraries (`cuBLASLt` with shape autotuning, FlashAttention/FLA primitives) for compute-bound dense GEMMs or standard attention blocks where they already approach L1/L2.
   - Write fused custom CUDA kernels for memory-bound or model-specific bottlenecks (e.g. low-batch weight-reuse GEMV, fused GQA Split-KV decode, paged tiled prefill, chunkwise/SMEM linear-attention kernels, fused projections/norms, multi-stage argmax) to eliminate intermediate VRAM round-trips.
3. **Co-design kernels and engine**: Align kernel optimizations with real workload traits (e.g. pairing paged 32K prefill & Split-KV kernels with hybrid KV+state prefix caching and chunked scheduling).
4. **Mandatory correctness & visual gates**:
   - **Numerical/semantic gate**: Any kernel or graph change must pass reference parity / KL-divergence & argmax stability checks and `ctest` before merging; revert immediately on regression.
   - **Frontend visual gate**: Any `web/` change must be verified in a real browser against a live `finfer-serve` instance across both desktop and narrow mobile viewports (zero console errors, zero horizontal overflow, real streaming data rendered).

---

## 7. Multi-Agent Parallel Search & Optimization Coordination

When multiple agents run in parallel to search, explore, or implement optimizations:

1. **Single shared ledger (`OPTIMIZATION_LOG.md`)**: Every agent **MUST read `OPTIMIZATION_LOG.md` at the root of the repository before starting work**, and **MUST append/update its entry before finishing** (whether the experiment succeeded, was neutral, or was reverted).
2. **Claim before editing (conflict avoidance)**: Before modifying code, check active claims in `OPTIMIZATION_LOG.md` and record your own active scope (target files, kernel/subsystem, hypothesis) so two agents never optimize the same kernel or make conflicting edits to shared files.
3. **Log every attempt, including negative results**: Each entry in `OPTIMIZATION_LOG.md` must record:
   - **ID / Date / Agent or Commit**
   - **Scope & Files Touched** (kernel / scheduler / IPC / serving)
   - **Hypothesis & Optimization Applied** (what changed and why)
   - **Measured Effect** (exact before vs. after numbers, hardware & workload, pass/fail on numerical & `ctest` gates)
   - **Decision** (`KEPT`, `REVERTED`, or `IN_PROGRESS`) and short takeaway so other agents never repeat dead-end ideas.
4. **No silent overwrites**: If an experiment is superseded or rolled back, mark its status rather than deleting the row—failed paths are high-value signal for parallel search.

---

## 8. Reporting Standard

Every delivery report must include reproducible commands, measured before/after (or baseline) metrics, and an explicit note on **what was skipped/not checked** plus **known risks or edge cases**.
