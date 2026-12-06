# FInfer Optimization Log (`OPTIMIZATION_LOG.md`)

Shared coordination ledger for all autonomous and parallel agents. **Read this file before starting any search or optimization task, claim your scope while in progress, and log every result (`KEPT` or `REVERTED`) to prevent duplicate or conflicting work.**

---

## Active Claims

| Agent / Branch | Target Scope & Files | Hypothesis | Status |
|---|---|---|---|
| _(none)_ | — | — | — |

---

## Completed Experiments & Milestones

| ID | Commit | Scope & Key Files | Optimization Applied | Measured Effect & Gate | Decision |
|---|---|---|---|---|---|
| OPT-01 | `88eb825` | Roofline + Sim calibration (`profiles/`, `src/sim/`) | Calibrated RTX 4060 Laptop (BF16 half-rate TC, WSL2 6.93 GiB usable VRAM) + Qwen3.5-0.8B L1/L2 bounds against live GPU runs | Sim error aligned to real GPU; established L1/L2 targets; `ctest` pass | `KEPT` |
| OPT-02 | `6a65354` | CUDA decode kernels (`src/models/qwen35_08b_cuda.cu`) | Split-KV flash-decode, SMEM Split-V GDN, 2-stage argmax, `B==1` `lm_head` dispatch | Significant decode latency drop across small batches; numerical parity pass | `KEPT` |
| OPT-03 | `b1a3318` | CUDA prefill + decode kernels (`src/models/qwen35_08b_cuda.cu`) | FLA Chunkwise WY Tensor Core GDN, TC Grouped-GQA prefill, fused QKV/GDN projections, multi-row `uint4` GEMV, `cuBLASLt` shape autotuner | Beat full-opt vLLM across all 6 decode+prefill shapes (`6.58–6.85` vs `9.46 GPU·s`); KL gate `0/80` flips | `KEPT` |
| OPT-04 | `67ff251` | Engine + 32K kernels (`qwen35_08b_cuda.{hpp,cu}`, `apps/finfer_agentx_main.cpp`) | 64-tok Paged KV + 4x-GQA Split-KV + 32K Paged Tiled TC Prefill + GPU GDN Checkpoint Pool + Hybrid Radix Prefix Cache | AgentX-128 (32K): `117.66s` / `283.6 tok/s` (throughput) & `132.05s` / `49.3ms` TPOT p50 (balanced) vs full-opt vLLM `148.63s` / `224.5 tok/s` / `65.6ms` | `KEPT` |
| OPT-05 | `33b6c4b` | SHM IPC (`include/src/runtime/shm_ipc.*`) | Bounded lock-free SPSC rings (`cap=16`), 3-tier spin backoff, timeouts, peer crash detection | Eliminated command-overwrite & hang bugs; fixed 50us-sleep RTT regression (`134us -> ~3us`); 4/4 IPC tests pass | `KEPT` |
| OPT-06 | `724a950` | Online serving + UI (`apps/finfer_serve_main.cpp`, `src/runtime/bpe_tokenizer.*`, `web/index.html`) | `epoll` IPC/HTTP + streaming SSE + pure-C++ BPE + continuous batching + Hybrid Radix Cache (Block-0 anchor for short chat) + live telemetry UI | `0.84s` boot, 4x SSE burst `0.72s` (`14–15ms` min TTFT on hit); verified desktop & `390x844` mobile | `KEPT` |
| OPT-07 | `72a2ba4` | Online wave-QPS benchmark (`scripts/bench_serving.py`, `apps/finfer_serve_main.cpp`) | Standalone vLLM-compatible HTTP/SSE wave-QPS client; added `prompt:[ids]`, `usage` tail frame, KV admission headroom guard | AgentX-128 wave QPS (`1.2`, `burst=0.5`, `seed=42`): `128/128` ok, `83.1%` prefix hit; TTFT p50 `1.86s` vs vLLM `4.17s` (2.24x), TPOT p50 `39.2ms` vs `52.4ms`; note TTFT p99 `17.9s` vs `16.3s` (no aging yet) | `KEPT` |

---

## Known Open Opportunities (Unclaimed)

- **Optional waiting-queue aging** (`apps/finfer_serve_main.cpp`): Add configurable wait-time aging to prefix-locality admission to curb TTFT P99 spikes on 0%-hit cold requests during QPS surges.
- **HTTP/1.1 Keep-Alive** (`apps/finfer_serve_main.cpp`): Reuse client TCP sockets instead of `Connection: close` under very high QPS.
- **BPE tokenizer unit tests** (`tests/`): Add dedicated CTest coverage for `BpeTokenizer` and `Utf8StreamBuffer` edge cases.
