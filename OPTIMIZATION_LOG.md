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
| OPT-08 | `0aead9d` / `ae72229` | Qwen3-0.6B W8A8 + QuaRot + KV8-block (`qwen3_w8a8_cuda.{hpp,cu}`, `safetensors.*`, `bpe_tokenizer.*`, `json.*`, `finfer_serve_main.cpp`) | Fused SM89 W8A8 (`__dp4a` GEMV + `cuBLASLt` IMMA), 56 online R3/R4 Block-128 FWHT, 2D `[16,64]` INT8 Paged KV, sharded `compressed-tensors` loader, pure-attention prefix cache, fixed clang/g++ `JsonValue` COMDAT ABI mismatch | 16/16 PyTorch BF16 parity (`KL=0.0115`); `B=1 ctx=512` `4.02ms` (`248.6 tok/s`); W2 chat `901.5 tok/s` vs vLLM BF16 `767.0`; `14/14` ctest pass | `KEPT` |
| OPT-09 | `ae72229` / `cdcc340` | Qwen3-0.6B W8A8 kernel + scheduler opt (`qwen3_w8a8_cuda.cu`, `finfer_serve_main.cpp`) | 4×2 GQA SMEM-tiled prefill attention, GQA-2× KV reuse + 16-split Flash-Decoding, single-call `cuBLASLt` INT8 `lm_head` (`B>8`), 1.5s FIFO starvation aging | `B=1 ctx=512` `3.75ms` (`267 tok/s`, `KL=0.0036`); GSM8K(1319) w/ NativeGPTQ(Math+Wiki): `61.64%` vs BF16 `63.31%` (`-1.67pp`, `2,145` vs `1,270 tok/s`, **1.69×**); W2 chat `979.0` vs vLLM `767.0 tok/s` (**+27.6%**, ITL p50 `17.56ms` vs `30.32ms`); W1 wave P99 TTFT `25.3s->17.1s` (still slower than vLLM `9.5s` due to scalar prefill attn) | `KEPT` |
| OPT-10 | `2995f64` / `ae72229` / `cdcc340` | Qwen3-0.6B W8A8 Roofline + SM89 TC INT8 FlashAttention + Modular `server/` (`models/qwen3_06b_w8a8.*`, `src/sim/cost_model.cpp`, `src/models/qwen3_w8a8_cuda.cu`, `server/{common,qwen3_06b_w8a8,qwen35_08b_bf16}/`, `web/index.html`) | Added exact Qwen3-0.6B W8A8+QuaRot+KV8 L1/L2 Roofline graph + real per-op profiler; implemented SM89 Tensor Core INT8 `Q@K^T` + FP16 `P@V` FlashAttention (`O[8]`/`Q[8]` in registers, 25.3 KiB SMEM, 32-lane parallel online softmax); refactored server into shared skeleton + dedicated per-(model, quant) subfolders & binaries | `16/16` PyTorch BF16 parity (`KL=0.0060`); `attn_prefill_kv8` `33.85->5.52ms` (6.13× at `ctx=512`), `230.19->30.24ms` (7.61× at `ctx=2560`); `B=1` decode `3.63ms` (`275.7 tok/s`); **W1 Wave QPS**: Mean TTFT `137.1ms` vs vLLM `1596.0ms` (**11.6×**), P99 TTFT `854ms` vs `9514ms` (**11.1×**), TPOT p50 `20.5ms` vs `54.2ms` (**2.64×**); **W2 Chat (conc=32)**: `1,753.9` vs vLLM `767.0 out tok/s` (**2.29×**), P99 ITL `38.2ms` vs `136.7ms` (**3.58×**); `15/15` ctest pass | `KEPT` |
| OPT-11 | `2995f64` / `ae72229` / `cdcc340` | Qwen3-0.6B BF16 dedicated engine + server (`models/qwen3_06b_bf16.*`, `include/src/models/qwen3_bf16_cuda.*`, `server/qwen3_06b_bf16/`, `tests/test_qwen3_bf16_cuda.cpp`) | Vectorized `uint4` multi-row BF16 GEMV (`M<=8`), cached-heuristic `cuBLASLt` BF16 TC GEMM w/ fused residual (`M>8`), SM89 TC FlashAttention (`16.8 KiB` union SMEM, in-register `O[8]`/`Q[8]`), GQA-2× 16-split Flash-Decoding, CUDA Graph, dedicated `finfer-serve-qwen3-06b-bf16` | `16/16` PyTorch BF16 parity (`KL=0.00101`); `B=1 ctx=512` `6.30–6.73ms` (vs L3 `6.09ms`), `B=32 ctx=512` `10.46ms` (`3,059 tok/s`), `prefill512` `29.1ms`; **W2 Chat (conc=32)**: `1,148.8` vs vLLM BF16 `767.0` (**1.50×**) vs FInfer W8A8 `1,753.9` (W8A8 **+52.7%** over FInfer BF16); **W1 Wave QPS (equal ~3.6GiB KV budget)**: BF16 `512` pages `43.7%` hit (`Mean TTFT 3.01s`, `TPOT p50 35.1ms`) vs W8A8 `1024` pages `78.1%` hit (`Mean TTFT 137ms`, `TPOT p50 20.5ms`); `16/16` ctest pass | `KEPT` |

---

## Known Open Opportunities (Unclaimed)

- **Optional waiting-queue aging** (`apps/finfer_serve_main.cpp`): Add configurable wait-time aging to prefix-locality admission to curb TTFT P99 spikes on 0%-hit cold requests during QPS surges.
- **HTTP/1.1 Keep-Alive** (`apps/finfer_serve_main.cpp`): Reuse client TCP sockets instead of `Connection: close` under very high QPS.
- **BPE tokenizer unit tests** (`tests/`): Add dedicated CTest coverage for `BpeTokenizer` and `Utf8StreamBuffer` edge cases.
