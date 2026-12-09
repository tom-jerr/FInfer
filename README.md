<p align="center">
  <img src="docs/assets/logo.svg" width="360" alt="FInfer — Future Inference">
</p>

<p align="center">
  <strong>FInfer (Future Inference)</strong> — Pure C++20 + CUDA LLM inference, serving, and simulation engine.
</p>

---

## Overview

**FInfer** (*Future Inference*) is a zero-Python-runtime inference and online serving stack written in **C++20** and **CUDA**, co-designed with L1/L2 roofline modeling, a same-code discrete-event simulator (`finfer-sim`), and custom fused GPU kernels.

### Key Features

- **Pure C++20 + CUDA Runtime**: Zero Python dependencies in inference or serving (`clang++ -Wall -Wextra -Werror`, `nvcc -O3 --use_fast_math`), including a native Byte-Level BPE tokenizer with streaming UTF-8 buffering (`src/runtime/bpe_tokenizer.cpp`).
- **One-Process-Per-GPU IPC**: Head/Worker separation over Unix Domain Sockets + POSIX shared memory (`src/runtime/shm_ipc.cpp`) with bounded lock-free SPSC rings, 3-tier spin backoff, timeouts, and peer crash detection.
- **Custom Fused CUDA Kernels**: FLA Chunkwise WY Tensor Core GDN, Grouped-GQA Tensor Core prefill, 4x-GQA Split-KV decode, fused projections, multi-row `uint4` GEMV, and `cuBLASLt` shape autotuning (`src/models/qwen35_08b_cuda.cu`).
- **Hybrid Radix Prefix Cache**: 64-token paged KV pool paired with a GPU-resident GDN linear-state checkpoint pool and Block-0 anchor caching for multi-turn / agentic workloads.
- **Online Serving & Live UI**: Single-threaded `epoll` HTTP/SSE server (`finfer-serve`) with OpenAI/vLLM-compatible endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/metrics`, `/v1/profile-ops`) and a built-in web workbench (`web/index.html`).
- **Simulation-First Workflow**: Calibrated hardware profiles (`profiles/`), parallel topology advisor, and trace-driven simulator (`finfer-sim`).

## Benchmark Highlights

Measured on **Qwen3.5-0.8B (BF16)**, **RTX 4060 Laptop (SM89)** (from `OPTIMIZATION_LOG.md`):

| Workload                                 | Metric                |                       FInfer |           vLLM (full-opt) |
| ---------------------------------------- | --------------------- | ---------------------------: | ------------------------: |
| **AgentX-128 (32K ctx)**                 | Throughput / Duration |  **283.6 tok/s** (`117.66s`) | `224.5 tok/s` (`148.63s`) |
| **AgentX-128 (Wave QPS=1.2, burst=0.5)** | TTFT p50              | **1.86s** (**2.24x** faster) |                   `4.17s` |
| **AgentX-128 (Wave QPS=1.2, burst=0.5)** | TPOT p50              |                   **39.2ms** |                  `52.4ms` |

For **Qwen3-0.6B W8A8+GPTQ+QuaRot+KV8-Block vs FInfer BF16 vs vLLM BF16** (L1/L2 roofline bounds, SM89 Tensor Core INT8 FlashAttention, full 1,319-problem GSM8K accuracy, and online serving benchmarks), see [docs/qwen3_06b_w8a8_vs_bf16_report.md](docs/qwen3_06b_w8a8_vs_bf16_report.md).

## Quick Start

### Build & Test

```bash
cmake -B build -DCMAKE_CXX_COMPILER=clang++
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Online Serving (`finfer-serve`)

```bash
./build/finfer-serve --model-dir <path/to/model> --port 8000
# Open http://localhost:8000 for the live telemetry workbench
```

### Wave-QPS Benchmark (`scripts/bench_serving.py`)

```bash
python3 scripts/bench_serving.py \
  --url http://localhost:8000 \
  --workload workloads/agentx_128_ctx32k.jsonl \
  --schedule wave --seed 42
```

### Discrete-Event Simulator (`finfer-sim`)

```bash
./build/finfer-sim --model qwen35-0.8b --profile profiles/rtx4060_laptop_sm89_calibrated.json --plan
```

## Autonomous Optimization: KDA + Codex Judge (`kda/`)

FInfer integrates an evidence-first **Kernel Design Agents (KDA)** + **Humanize/Codex RLCR Judge** workflow for both **GPU kernels** and **engine subsystems** (scheduler, radix prefix cache, KV pool), with deterministic anti-hacking / anti-special-case gates (`kda/judge/check_contract.py`) and read-only independent `codex exec` review (`kda/judge/run_judge.sh`).

### Setup Optional Knowledge & Profiling Skills

```bash
mkdir -p third_party
git clone --depth 1 https://github.com/mit-han-lab/ncu-report-skill.git third_party/ncu-report-skill
git clone --depth 1 https://github.com/mit-han-lab/KernelWiki.git third_party/KernelWiki
```

For local RTX 4060 Laptop (`sm_89`, WSL2) Nsight Compute notes, see [docs/ncu_sm89_wsl2.md](docs/ncu_sm89_wsl2.md).

### Kernel KDA Example (`kda/kernels/gdn_int8_q8kv8`)

Symmetric frozen-baseline vs. candidate harness (identical ABI, stream, preallocated buffers, and `nvcc` flags) with independent FP32 oracle, 14 production/regression cases, interleaved CUDA-Event timing, and NCU profiling:

```bash
# 1. Build & run 14/14 correctness/regression gate + interleaved A/B benchmark
make -C kda/kernels/gdn_int8_q8kv8 run

# 2. Collect Nsight Compute profile (follow Profile -> Diagnose -> Plan)
ncu --set detailed --import-source yes --launch-skip 4 --launch-count 4 \
  -o kda/kernels/gdn_int8_q8kv8/profile/run_custom.ncu-rep \
  kda/kernels/gdn_int8_q8kv8/build/bench_gdn --profile-solution 512

# 3. Run static contract gate + independent read-only Codex Kernel Judge
./kda/judge/run_judge.sh kda/kernels/gdn_int8_q8kv8 kernel
```

### Engine KDA Example (`kda/engine/sched_radix_kv`)

Evaluates general `src/core/` optimizations (scheduler, radix eviction, KV pool) against QPS-driven **Public Dev + Hidden Holdout + Chaos + 24-Point Parameter Sweep** workloads in `finfer-sim`, enforcing immutable path locks, complexity/branch budgets, and zero workload-specific special cases:

```bash
# 1. Generate Dev(2) + Holdout(4) + Chaos(2) + Sweep(24) QPS traces
python3 kda/engine/sched_radix_kv/bench/gen_workloads.py

# 2. Rebuild & run all CTests + 32-trace finfer-sim evaluation
cmake --build build -j && ctest --test-dir build --output-on-failure
python3 kda/engine/sched_radix_kv/bench/eval_suite.py --tag cand --sweep \
  --out kda/engine/sched_radix_kv/docs/cand.json

# 3. Run static anti-special-case gate + independent read-only Codex Engine Judge
./kda/judge/run_judge.sh kda/engine/sched_radix_kv engine
```

See [kda/README.md](kda/README.md) for task templates (`kda/templates/`) and contract rules.

## Project Layout

```text
apps/          CLI entrypoints (finfer-serve, finfer-sim, finfer-profile, finfer-bench, finfer-agentx, finfer-test)
server/        Modular per-(model, quant) serving binaries + shared epoll/SSE/SHM skeleton (server/common/)
include/       Public C++20 headers (finfer/core, hal, models, runtime, sim)
src/           Core scheduler, prefix/state pools, SHM IPC, BPE tokenizer, CUDA HAL & kernels, simulator
models/        Model graph definitions (Qwen3.5-0.8B, Qwen3.5-35B-A3B, Qwen3-0.6B BF16/W8A8, toy hybrid MoE)
kda/           Kernel & engine KDA workspaces, task contracts, anti-hack static gate, and Codex Judge rubrics
profiles/      Calibrated & analytical GPU roofline profiles
web/           Live telemetry & serving workbench UI (index.html)
workloads/     Agentic / multi-turn benchmark workloads
scripts/       Standalone HTTP/SSE benchmark client (bench_serving.py)
tests/         CTest unit & CUDA parity test suite
```

## Acknowledgments

- **[kern](https://github.com/pegainfer-project/kern)**: Core inspiration for agent-native, per-model/per-GPU minimal inference architecture and autonomous kernel-engine co-design.
- **KDA & Agentic Profiling Ecosystem**: [NVlabs/kda](https://github.com/NVlabs/kda), [BBuf/KDA-Pilot](https://github.com/BBuf/KDA-Pilot), [mit-han-lab/ncu-report-skill](https://github.com/mit-han-lab/ncu-report-skill), [mit-han-lab/KernelWiki](https://github.com/mit-han-lab/KernelWiki), and [PolyArch/humanize](https://github.com/PolyArch/humanize).
- **Related Projects**: [vLLM](https://github.com/vllm-project/vllm) (PagedAttention & OpenAI-compatible serving/benchmarking baseline), [SGLang](https://github.com/sgl-project/sglang) (RadixAttention prefix caching), and [FlashAttention](https://github.com/Dao-AILab/flash-attention) / [FLA](https://github.com/fla-org/flash-linear-attention) (Tensor Core GQA and Chunkwise WY linear-attention primitives).
