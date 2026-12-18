<p align="center">
  <img src="docs/assets/logo.svg" width="360" alt="FInfer — Future Inference">
</p>

<p align="center">
  <strong>FInfer V2 (Future Inference)</strong> — Rust 控制面 + Python/FlashInfer 执行面 + SM89 AdaLLM 原生 CUDA 算子栈（NVFP4 Weight · FP8 KV Cache · DSpark 投机解码）。
</p>

---

## 1. 整体架构：Rust 控制面 + Python 执行面 + SM89 CUDA

**FInfer V2**（分支 `v2-rust-python`）将在线服务与控制调度完全迁移至纯 Rust，并通过 PyO3 零分配 ABI（`_finfer_core*.so`）驱动 Python/PyTorch/FlashInfer/SM89 AdaLLM 执行面，同时内建 L1/L2 Roofline 建模与 `finfer-sim` / AISim 仿真校验闭环：

![FInfer V2 架构图](docs/assets/finfer_v2_architecture.png)

### 核心工程不变量（[AGENTS.md](AGENTS.md)）

1. **控制面模型与后端完全无关**：`crates/finfer-core` 与 `crates/finfer-control` 不含任何模型名称分支（如 `qwen`/`deepseek`）或后端专有字段，全部通过 `PlanHeader`（64B 对齐，`abi_version = 0x4649_0002`）与 `PlanLayout`（128B 对齐偏移）交互。
2. **Rust 严格零 `libtorch` 链接**：`finfer-py`（`_finfer_core*.so`）、`finfer-frontend` 与 `finfer-tokenizer` 均不依赖 `libtorch`（由 [scripts/build_v2_ext.sh](scripts/build_v2_ext.sh) 经 `ldd` 强制门禁）。
3. **前瞻拒绝与零分配热路径**：`Scheduler` 在写入 `PlanRing`（`K = 4`）前先校验 FSM、`SyncRule` 与 `CacheManager::try_reserve_all` 多状态页预留，失败零页泄漏；在途追踪采用固定 `[InFlightSlot; 4]` 与 `(SlotId, Generation)` ABA 防护。
4. **纯 Rust HTTP/SSE 服务与分词**：`finfer-frontend`（Axum）与 `finfer-tokenizer`（`tokenizers 0.22` + `StreamDetokenizer`）通过 UDS / `TCP_NODELAY` 二进制 IPC 对接 Python worker，支持 OpenAI `/v1/chat/completions`、`/v1/completions`、thinking/tool-call 流式解析与内置 Chat UI。
5. **单线程 Depth=1 GPU–CPU 重叠调度**：`DeferredDecodeEntry` 与双 pinned 缓冲配合 CUDA Graph 回放，把第 `N` 轮的 CPU 提交/校验完全隐藏在第 `N+1` 轮 GPU 计算之下。

---

## 2. 性能基准与 vLLM 对比（RTX 4060 Laptop 8 GiB, SM89）

### 2.1 Dense 模型端到端对比：FInfer V2 vs MiniInfer vs vLLM（Qwen3-0.6B BF16）

测试负载：`tau_bench_airline` 多轮 Agent 对话（来源：[OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md#L33-L34)）。

| 工作负载 | 指标 | FInfer V2 (Overlap) | MiniInfer | vLLM | Sim L2 理论上限 |
|---|---|---:|---:|---:|---:|
| **s8 / t3 / m32** (`OPT-16`) | 输出吞吐 (`tok/s`) | **497.66**（达 L2 上限 **98.0%**） | `441.55` | `419.89` (**+18.5%**) | `507.8` |
| **s8 / t3 / m32** (`OPT-16`) | TTFT p50 / TPOT p50 | `147.96 ms` / **`9.73 ms`** | — | — | — |
| **s16 / t3 / m64** (`OPT-16`) | 输出吞吐 (`tok/s`) | **700.32** | `683.87` | `530.35` (**+32.0%**) | — |
| **s16 / t3 / m64** (`OPT-16`) | TTFT p50 / TPOT p50 | **`76.93 ms`** / **`9.85 ms`** | `83.9 ms` (OPT-15) | `83.8 ms` | — |

> 注：V1 纯 C++20 架构的历史 vLLM 对比（如 `Qwen3.5-0.8B` AgentX-128 `283.6 vs 224.5 tok/s`、`Qwen3-0.6B W8A8` `1,753.9 vs 767.0 tok/s`）见 [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md#L21-L29)（对应 V1 `agentic-l2` 工作树）。

### 2.2 Qwen3-4B-NVFP4 + FP8 KV + DSpark 投机解码演进（RTX 4060 Laptop SM89）

| 阶段 / 配置 | 测试场景 | 实测吞吐 (`tok/s`) | 关键延迟与接受率指标 | 数据来源 |
|---|---|---:|---|---|
| **AdaLLM 初始路线 (CuTeDSL KV append)** | `tau_bench_airline` `8×3×32` `c=4` | `81.95`（首轮） | 首轮 TTFT/TPOT p50 `809.02 / 20.62 ms` | [qwen3_4b_nvfp4_aisim.md](reports/qwen3_4b_nvfp4_aisim.md#L38-L49) |
| **原生 FP8 KV append + 原生 FP8 量化** | `tau_bench_airline` `8×3×32` `c=4` | `145.61`（首）/ `161.83`（暖） | 首轮 TTFT/TPOT p50 `161.52–177.51 / 20.57–20.88 ms` | [qwen3_4b_nvfp4_nsight.md](reports/qwen3_4b_nvfp4_nsight.md#L25-L32) |
| **R2 GEMV (`ROWS=2`) + Prefill 预解码 GEMM** | `tau_bench_airline` `8×3×32` `c=4` | `168.18`（冷）/ `179.78`（暖） | 暖轮 TPOT p50 **`17.76 ms`** | [qwen3_4b_nvfp4_limit_r2.md](reports/qwen3_4b_nvfp4_limit_r2.md#L70-L78) |
| **纯目标模型基线（无投机）** | `tau_bench_airline` `32×3×64` `c=4` | `211.59` | — | [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md#L44) |
| **DSpark 8K 短表 (`OPT-25 / OPT-26`)** | `tau_bench_airline` `32×3×64` `c=4` | `256.30` → `296.12 / 297.97` | 4-conc 条件接受率 `64.73%–64.85%`，`2.69 tok/req/step` | [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md#L44) |
| **DSpark 最终版 (`OPT-27`～`OPT-29`)** | `tau_bench_airline` `32×3×64` `c=4` | **315.52**（均值，最高 **`325.28`**） | 条件接受率 **`67.92%`**、首跳 **`70.18%`**、TPOT p50 **`10.88 ms`** | [report.md](profiles/bench_results/pd27/report.md#L37-L62) |
| **离线单流 (`bs=1`, `128 tok`, 全词表)** | 8-Prompt 离线生成 | **171.1**（4图）/ **176.8**（`WHILE+SWITCH`） | 相对纯目标 `71.9 tok/s` 加速 **2.38× / 2.46×**（`α = 0.857`） | [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md#L44) |

---

## 3. NVFP4 Weight + FP8 KV Cache 实现（AdaLLM SM89）

FInfer V2 针对 SM89（RTX 4060 Laptop，实测可持续带宽 `~207–212 GB/s`、可持续 FP8 算力 `~50–53.8 TFLOP/s`）从零构建了独立的 `libfinfer_adallm.so` 原生 CUDA 算子库，端到端打通 **`compressed-tensors` `nvfp4-pack-quantized` 权重** 与 **16-token 分页 FP8 E4M3 KV Cache**：

![NVFP4 Weight + FP8 KV Cache 端到端数据流](docs/assets/nvfp4_fp8_pipeline.png)

### 3.1 NVFP4 权重 × 动态 FP8 激活投影（[nvfp4_fp8_gemm_sm89.cu](csrc/adallm/nvfp4_fp8_gemm_sm89.cu)）

- **原生打包与 Reciprocal Scale 处理**：[qwen3.py](python/finfer/models/qwen3.py) 中的 `AdaLLMNVFP4LinearAdapter` 直接加载 4-bit E2M1 打包权重 `[N, K/2]`、Block-16 FP8 E4M3 块尺度 `[N, K/16]` 以及 `1 / weight_global_scale`，Qwen3-4B 权重体积压至 **`2.628 GiB`**（36 层单步投影读量 `2.044 GB`），`lm_head` 保持 BF16（`0.778 GB/步`）。
- **Decode GEMV（`M ≤ 7`）**：使用 `ld.global.cs.v4.u32` 流式权重加载绕过 L1 污染激活，并支持 `ROWS=2`（`M ≤ 4`）复用激活转换与 `__hfma2` 块内乘加。在 `Qwen3-4B-NVFP4` 冷 L2 下 16/16 形状全面超越 BF16 **`1.46–3.16×`**（`gate_up` `M=4` 达 **`208.7 GB/s = 84.3% DRAM SOL`**，暖 L2 达 **`4.41–5.85×`**）。
- **验证 / 中等 Prefill（`M = 8..384`）**：基于 `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` 与双缓冲 `cp.async`，在寄存器内以 `__byte_perm` 直接将 FP4 解包为带尺度的 FP8（零寄存器溢出），配合 `GROUP_M` 2D L2 swizzle 与 `M=17..32` 自适应 Split-K（`M=33..96` 宽 `gate_up` `N ≥ 15360` 关闭 Split-K，`M=97..384` 保留寄存器解包免权重全局内存往返）。
- **大 Batch Prefill（`M > 384`）**：先由 `nvfp4_decode_weights_sm89_kernel` 预解码为 FP8 scratch（**`90.55% DRAM SOL`**），再运行 `ldmatrix.x4` 纯 FP8 GEMM。在 `M=1328, N=19456, K=2560` 上总计 **`2.98 ms`**（`0.275 + 2.708 ms`，**`48.9 TFLOP/s`**），与不含反量化的 cuBLAS FP8（`3.215 ms`）相当。
- **真实 Checkpoint 精度对齐**：`127/127` 行 logits 对照全量基线 `torch.equal=True`、`top-1 127/127`（最小余弦 `0.99998009`）。

### 3.2 FP8 E4M3 Paged KV Cache 与 SM89 注意力（[fp8_kv_attention_sm89.cu](csrc/adallm/fp8_kv_attention_sm89.cu)）

- **16-Token 分页 FP8 KV 池**：将 Qwen3-4B（36 层 × 8 KV heads × `head_dim=128`）每 token KV 占用从 BF16 `144 KiB` 降至 **`72 KiB`**（显存容量翻倍、`B=4` decode 逻辑 KV 读量从 `~860 MB/步` 减半至 **`~430 MB/步`**）。
- **原生融合写入消除主线程瓶颈**：`fp8_paged_kv_append_sm89_kernel` 用单次 kernel launch 完成 BF16→E4M3 饱和转换、分页面散射并跳过 `scratch_page_id`；替换早先 CuTeDSL 入口后，每步主线程 KV 写入耗时从 **`407.03 ms` 骤降至 `0.59 ms`**（NCU 单核 `31.90 μs`，`80.72% DRAM SOL`）。
- **GQA=4 自适应 Split-KV Decode 与因果 Prefill 注意力**：Decode 采用 8 线程 subwarp `uint4` 加载 + `exp2f` + 自适应 `num_splits ∈ {1, 2, 4, 8}`，`B=8, Ctx=4096` 耗时 `394.8 vs 672.0 μs`（比 FlashInfer BF16 快 **`1.70×`**，带宽达 **`170.3 GB/s = 96.5% L1 BW`**）；Prefill/Verify 采用 SM89 `m16n8k32` 因果分块 TC 注意力（`19.5–22.1 TFLOP/s`），支持 `B=1` 投机验证跨 SM 拆分。

---

## 4. DSpark 投机解码与四并发 PD 共置调优（`OPT-22`～`OPT-30`）

为突破 `Qwen3-4B-NVFP4` 在单步带宽受限下的延迟瓶颈，V2 集成 5 层非因果草稿模型 **DSpark-block7**（`gamma=7`），并完成五项核心协同优化（完整代码剖析与消融见 **[docs/dspark_v2_deep_dive.md](docs/dspark_v2_deep_dive.md)**）：

| 优化项 | 关键实现 | 实测收益与取舍 |
|---|---|---|
| **并行验证（4 图 + 32 行）** | 4 路并发共 `4×8=32` 行一次目标前向验证；共享 `_graph_pool` 捕获草稿骨干、Markov 尾部、目标前向（`lm_head` 直写 `verify_logits`）、接受与写 KV 四张独立 CUDA Graph | 单步 `24.49 ms`（达 `212 GB/s` 带宽上限的 **86.9%**）；不拆成 16 行（仅省 `2.5%`）或两次前向（防重扫 `2.82 GB` 权重）；四图与单图同延（`25.66 vs 25.88 ms`）但兼容动态预算与采样 |
| **GPU–CPU 交互** | 在途 decode 期间新请求到达时，Rust 排除在途槽位在第二 `PlanRing` 槽位提交独立 prefill 至**同一主计算流**；`_copy_stream` 仅 `wait_event(ev_N)` 回读前轮 decode | `655` 步间空隙仅 `0.41%`；连续 **`483` 个 decode 步之间 GPU 空隙合计仅 ~`0.8 ms`**；`11` 次独立到达重叠回读（7 分段图 / 4 eager） |
| **Mixed Batching** | 在途 decode 用完整图，新到达 prefill 用 37 段分段图（`buckets 7..128`，含 `min_tokens` 分桶保护、`pad` 隔离与 `scratch_page_id` 越界屏蔽）；同步就绪请求保留 packed mixed | 自适应保留 packed mixed `326.52 / 332.45 tok/s` 优于强制全拆分 `320.53 / 328.67 tok/s`；加 `336..512` 大桶耗 `+360 MiB` 反降至 `320.11 tok/s` 已回退 |
| **8K 短词表输入与回退** | 启动期 CPU mmap 切片加载 DSpark 自训练的 `8192` shortlist + `mask_token_id` 输入嵌入（`40.00 MiB`）及 `lookup` 表（`1.16 MiB`），词表外锚点由 `torch.where` 自动回退目标模型嵌入 | 仅增 **`41.16 MiB`** 显存（vs 全表 `742 MiB`），4 路满并发条件接受率 **`64.69% → 67.92%`**，首跳命中 **`64.51% → 70.18%`**，有效 token **`2.686 → 2.917`** |
| **无原子 FP8 量化** | `pairs ≤ 8192` 单 CTA 融合；`pairs > 8192` 分 `{32, 64, 96}` 块由 Stage 1 `uint4` 读并覆盖写入 `amax[blockIdx.x]`，Stage 2 全 warp L1 广播 + `__reduce_max_sync` 量化 | `32×4096` 激活量化从 **`12.90 μs → 3.21 μs`**（**4.02×**），彻底消除 `cudaMemsetAsync` 与 `atomicMax` 竞争 |

<p align="center">
  <img src="docs/assets/dspark/01_parallel_verify_4graphs.png" width="49%" alt="并行验证四张独立 CUDA Graph">
  <img src="docs/assets/dspark/02_gpu_cpu_overlap_sequence.png" width="49%" alt="GPU-CPU 事件交互与侧流回读">
</p>

> 更多图表（Mixed Batching 流程与 Excalidraw 源文件、8K 输入回退路由、FP8 量化与 GEMM 分发图）请查看 [docs/dspark_v2_deep_dive.md](docs/dspark_v2_deep_dive.md)。

---

## 5. Quick Start

### 5.1 构建 Rust 二进制、PyO3 扩展与 SM89 CUDA 算子库

```bash
# 1. 构建纯 Rust HTTP 前端与 Tokenizer 服务
cargo build --release --offline --bin finfer-frontend --bin finfer-tokenizer-server

# 2. 构建 PyO3 控制面扩展并自动校验 ldd 零 libtorch 链接
bash scripts/build_v2_ext.sh

# 3. 编译 SM89 AdaLLM CUDA 算子库 (libfinfer_adallm.so)
bash scripts/build_adallm_kernels.sh
```

### 5.2 运行测试与静态门禁

```bash
cargo test --workspace --offline
cargo clippy --workspace --all-targets --offline -- -D warnings
PYTHONPATH=python .venv/bin/pytest -q tests
```

### 5.3 启动在线服务（支持标准启动与 DSpark 投机启动）

```bash
# 方式 A：精简 CLI 启动 Qwen3-4B-NVFP4（默认端口 30000，UDS IPC）
./finfer serve --model /home/lzy/models/Qwen3-4B-NVFP4 --port 30000

# 方式 B：启用 DSpark-block7 四并发投机 + 8K 短词表 + 分段 Prefill 图
.venv/bin/python scripts/build_dspark_vocab.py \
  --model /home/lzy/models/Qwen3-4B-NVFP4 \
  --data-file workloads/agentx_128_ctx32k.jsonl \
  --size 8192 --out /tmp/dspark_8k.json

.venv/bin/python scripts/serve_v2.py \
  --model /home/lzy/models/Qwen3-4B-NVFP4 --served-model-name qwen3-4b-nvfp4 \
  --host 127.0.0.1 --port 18147 --max-num-seqs 8 --max-context-len 2304 --max-prefill-tokens 2048 \
  --draft-model /home/lzy/models/Qwen3-4B-DSpark-block7 --draft-vocab-json /tmp/dspark_8k.json \
  --cuda-graph-buckets 1 2 3 4 --prefill-graph-buckets 7 16 32 64 96 128 \
  --draft-graph-mode split --spec-burst-steps 1
```

---

## 6. Project Layout

```text
crates/
  finfer-core/       ABI 契约 (64B PlanHeader / 128B PlanLayout)、配置与 SyncRule 校验
  finfer-control/    调度器 (Scheduler/FSM)、RadixCache、多状态 CacheManager、ABA InFlightSlot
  finfer-py/         PyO3 绑定 (_finfer_core*.so) 与零分配 PlanRing 写入器
  finfer-sim/        L1/L2 Roofline 解析模型与 AISim 0.14.0 仿真桥接
  finfer-tokenizer/  纯 Rust 分词服务与 UTF-8 流式 StreamDetokenizer
  finfer-frontend/   纯 Rust Axum OpenAI HTTP/SSE 服务、Chat UI 与 UDS/TCP IPC 客户端
  finfer-log/        vLLM 风格毫秒级日志基础设施
csrc/adallm/         SM89 AdaLLM CUDA 核 (NVFP4×FP8 GEMV/GEMM、FP8 KV Attn、DSpark 核与无原子量化)
python/finfer/
  builder.py         EngineBuilder 启动期装配、对齐/VRAM 校验与自适应策略选择
  models/            Qwen3 与 DSparkDraftModel (8K 短词表/输入嵌入切片与回退)
  adapters/          AdaLLM / FlashInfer 注意力与线性算子适配器、KVStoreAdapter
  runtime/           Executor (Depth=1 重叠调度、完整/分段 CUDA 图)、KVPool、PlanRing
  speculative/       DSparkRunner (4 图协同验证、侧流 Event 回读、动态预算规划)
  server/            多进程 IPC Worker (miniinfer_ipc_worker.py)
scripts/             构建、serving 启动器 (serve_v2.py / finfer.py)、核函数与 HTTP 基准脚本
docs/                架构/调优深度解析 (dspark_v2_deep_dive.md) 与可视化资产 (docs/assets/)
reports/             NVFP4 + FP8 KV 屋顶线、NCU/Nsight 分析与端到端实验报告
profiles/            SM89 标定配置与原始基准日志 (含 pd27/ 报告与 NCU 归因)
tests/               Pytest 数值一致性、CUDA 图零分配、DSpark 与 E2E 回归测试
```

---

## 7. Acknowledgments

- **[kern](https://github.com/pegainfer-project/kern)**：per-model / per-GPU 极简推理架构与软硬件协同设计灵感来源。
- **[vLLM](https://github.com/vllm-project/vllm)** & **[SGLang](https://github.com/sgl-project/sglang)**：PagedAttention、RadixAttention 与 OpenAI 兼容评测基线。
- **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)** & **[FlashAttention](https://github.com/Dao-AILab/flash-attention)**：Paged 注意力与采样原语。
- **Rust & Profiling 生态**：[PyO3](https://github.com/PyO3/pyo3)、[Axum](https://github.com/tokio-rs/axum)、[HuggingFace tokenizers](https://github.com/huggingface/tokenizers)、[mit-han-lab/ncu-report-skill](https://github.com/mit-han-lab/ncu-report-skill)、[mit-han-lab/KernelWiki](https://github.com/mit-han-lab/KernelWiki)。
