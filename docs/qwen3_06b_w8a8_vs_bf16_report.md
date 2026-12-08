# Qwen3-0.6B W8A8+QuaRot+KV8-Block 量化与 FInfer 框架侧优化评估报告

> **硬件平台**：NVIDIA GeForce RTX 4060 Laptop GPU（SM89 Ada Lovelace，24 SMs，256.03 GB/s GDDR6，BF16 半速 TC `29.86 TFLOPS`，INT8/FP8 TC `119.44 TOPS`，WSL2 可用显存 ~6.93 GiB）
> **模型**：`Qwen3-0.6B`（28 层全注意力 GQA，`H=1024`，`I=3072`，`QHeads=16`，`KvHeads=8`，`HeadDim=128`，`Vocab=151,936`，`rope_theta=1e6`）
> **关联优化记录**：`OPTIMIZATION_LOG.md`（`OPT-08` ~ `OPT-11`）

---

## 1. 量化方案与全量 GSM8K 精度对比

### 1.1 量化配方（QuanTools `compressed-tensors` 导出）

- **权重与激活（W8A8 INT8）**：全部 **197/197（100%）** `nn.Linear` 层（含 `lm_head`）采用 per-channel 对称 INT8 权重 + 动态 per-token 对称 INT8 激活；`model.embed_tokens` 保留 BF16（离线融合 Stage-0 `R1(1024)`）。
- **旋转平滑（QuaRot R1–R4）**：
  - `R1(1024)` 全局旋转与 `R2(128)` Attention `v_proj/o_proj` 旋转离线无损融合入权重；
  - 56 处在线分块 Hadamard 变换（28 层 `R3` post-RoPE Q/K + 28 层 `R4` `mlp.down_proj`，`block_size=128`，`seed=0`），由 `config.json["quantization_config"]["quantools_transforms"]` 声明并由 FInfer 寄存器级单 warp FWHT 融合执行。
- **KV Cache**：2D 动态 per-block `[16, 64]` 对称 INT8 KV Cache（`hook_point: post_rope`，每 token 仅 `57.6 KB`，相比 BF16 `114.7 KB/tok` 显存减半，且与 `kPageSize=64` 整除对齐，Prefix Cache 零跨页 scale 耦合）。
- **校准与权重优化**：
  - 构建无测试集泄漏的 50/50 混合校准集（WikiText-2 train + 官方 GSM8K `train`，`mixed_wiki_gsm8k_calib_128x512.pt`，有效使用 `32×512 = 16,384` tokens）。
  - 使用 QuanTools GPU 原生 `NativeGPTQBackend`：流式累积每层真实激活 Hessian $H = \frac{2}{N}X^T X$ → 激活加权 MSE 最优 per-channel 截断 scale 搜索 → `actorder=True` Cholesky GPTQ 误差补偿 + `error_propagation=true`。

### 1.2 全量 GSM8K 精度与数值一致性结果

评测设置：官方 GSM8K 测试集全量 **1,319 题**，统一使用 HF `AutoTokenizer` 预分词的完全一致 `prompt_ids`（`enable_thinking=False`，greedy `temperature=0`，`max_tokens=512`，并发 24，独占 GPU）。

| 方案 | GSM8K 正确 / 总数 | 准确率 | 与 BF16 差值（绝对 / 相对） | 16 步 Top-20 KL vs PyTorch BF16 | 全量耗时 | 实测输出吞吐 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **官方 BF16 `Qwen3-0.6B` (`vllm serve`)** | 835 / 1319 | **63.31%** | 基准 | — | 241.7 s | 1,269.6 tok/s |
| **FInfer BF16 (`finfer-serve-qwen3-06b-bf16`)** | —（与官方同权重） | — | — | `0.00101`（16/16 exact） | — | — |
| 初版 RTN W8A8+QuaRot+KV8 (`finfer-serve` OPT-08) | 785 / 1319 | 59.52% | -3.79 pp / -5.99% | `0.01148`（16/16 exact） | 149.0 s | 2,017.5 tok/s（1.59×） |
| **终版 NativeGPTQ(Math+Wiki)+QuaRot+KV8 (`finfer-serve` OPT-09/10)** | **813 / 1319** | **61.64%** | **-1.67 pp / -2.64%（绝对与相对均 < 3%）** | **`0.00597`**（16/16 exact） | **141.9 s** | **2,144.6 tok/s（1.69×）** |

> 离线 WikiText-2 (`64×512`) 消融参考：BF16 `PPL=24.325` → 朴素 W8A8 `25.453 (KL=0.0780)` → QuaRot R1–R4 W8A8 `24.665 (KL=0.0111, Top1=94.56%)`。权重体积由 `1,433.7 MB` 降至 `867.1 MB`。

---

## 2. L1 / L2 / L3 Roofline 理论上限与逐算子实测对比

硬件配置取自 `profiles/rtx4060_laptop_sm89_calibrated.json`：
- **L1（纯硬件天花板）**：`100%` 算力/带宽效率，0 launch 开销（INT8 TC `119.44 TOPS`、BF16 TC `29.86 TFLOPS`、带宽 `256.03 GB/s`）。
- **L2（校准效率上限）**：`compute_eff=0.948`、`bw_eff=0.88`，0 launch 开销。
- **L3（含发射税上限）**：含 CUDA Graph（`graph_launch=15us` + `2us/op`）或 Eager（`6.36us/op`）发射开销。

模型计算图见 `models/qwen3_06b_bf16.cpp` 与 `models/qwen3_06b_w8a8.cpp`；对应单元测试为 `test_qwen3_bf16_cuda` 与 `test_rtx4060_qwen3_06b_w8a8_roofline`。

| 阶段 / 形状 | **BF16 L1 / L2 / L3** | **FInfer BF16 实测** | **W8A8+KV8 L1 / L2 / L3** | **FInfer W8A8 实测 (OPT-10)** | W8A8 vs BF16 实测加速 |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Decode `B=1, ctx=512`** | 4.90 / 5.56 / 6.09 ms | **6.30 ms** (`158.6 tok/s`, 96.7% L3) | 2.46 / 2.80 / 3.32 ms | **3.63 ms** (`275.7 tok/s`, 91.5% L3) | **1.74×** |
| **Decode `B=32, ctx=512`** | 12.35 / 14.03 / 14.56 ms | **10.46 ms** (`3,059 tok/s`, L2 Cache 命中) | 6.32 / 7.18 / 7.70 ms | **7.90 ms** (`4,051 tok/s`) | **1.32×** |
| **Decode `B=32, ctx=2048`** | 34.37 / 39.05 / 39.58 ms | — | 17.37 / 19.74 / 20.26 ms | — | 理论 **1.98×** |
| **Prefill `L=512, ctx=512`** | 19.74 / 21.12 / 22.74 ms | **29.12 ms** (`17.6k tok/s`) | 6.86 / 7.57 / 9.19 ms | **19.18 ms** (`26.7k tok/s`) | **1.52×** |
| **Prefill `L=512, ctx=2560`** | 23.77 / 25.37 / 26.98 ms | **63.58 ms**（Attn 42.72 ms） | 7.66 / 8.38 / 9.99 ms | **44.98 ms**（Attn 30.24 ms） | **1.41×** |

---

## 3. FInfer 框架侧与算子侧核心优化演进

### 3.1 CUDA 融合算子演进（`src/models/qwen3_w8a8_cuda.cu` & `src/models/qwen3_bf16_cuda.cu`）

1. **OPT-08 — W8A8+QuaRot+KV8 基础融合闭环**：
   - `ShardedSafetensors` 多 shard `compressed-tensors` 加载器（`I8` dtype + `model.safetensors.index.json`）；`BpeTokenizer` 自动识别 Qwen3 / Qwen3.5 特殊 token ID；修复 `clang++` 与 `nvcc/g++` 混编下 `JsonValue` 内联 `static const` 容器的 COMDAT `.rodata` ABI 段错误（移至 `src/core/json.cpp`）。
   - 单 warp 寄存器内 Block-128 Sylvester FWHT（`warp_fwht128`，零 SMEM 额外访存），直接融合至 `QK-Norm + RoPE + R3 + 2D [16,64] INT8 KV Store` 及 `SwiGLU + R4 + INT8 Quant`；支持增量 prefill / decode 跨 16-token 块边界时的 KV scale 原地重缩放。
   - 小 batch（`M <= 8`）向量化 `int4` `__dp4a` 权重复用 GEMV；大 batch（`M > 8`）缓存启发式的 `cuBLASLt` INT8 Tensor Core IMMA（支持 CUDA Graph 捕获无重查启发式）。
2. **OPT-09 — Decode KV 带宽、Batched `lm_head` 与调度优化**：
   - **GQA-2× KV 复用 + 16-Split Flash-Decoding**：单 warp 同时计算同一 KV head 对应的 2 个 Q head，将长上下文 Decode KV DRAM 带宽直接减半。
   - **单次 Tensor Core `lm_head`**：扩容 `d_gemm_i32` 消除 `B > 8` 时的 4 次 `lm_head`（155 MB）重复读权重。
   - **纯注意力前缀缓存 + 1.5s FIFO 防饥饿 aging**：针对纯注意力模型跳过 GDN checkpoint 拆分与 IPC 往返，实现全 64-token 粒度 KV 复用并抑制波峰冷请求 TTFT 饥饿。
3. **OPT-10 — SM89 Tensor Core INT8 FlashAttention（突破长上下文 Prefill 瓶颈）**：
   - Roofline 剖析发现 `L=512, ctx=2560` 时标量 `attn_prefill_kv8` 单项独占 **230.19 ms（94.33%）**。
   - 实现 `k_q3_attn_prefill_kv8_tc`：`32×2` GQA = 64 queries/block、`Bc=16` 与 `kKvBlockT=16` 精确 1:1 对齐；`Q_i8 @ K_i8^T` 走 SM89 **INT8 WMMA (`16×16×16 s8→s32`)** 并按 `d=0..63 / 64..127` 精确还原 2D block scale，`P @ V` 走 **FP16 WMMA (`16×16×16 f16→f32`)**；`O[8]` 与 `Q[8]` 全程驻留寄存器，SMEM 压至 `25.3 KiB`（3–4 blocks/SM），配合 32-lane 无分支死锁全并行在线 Softmax。
   - **实测加速**：`attn_prefill_kv8` 在 `ctx=512` 从 `33.85 → 5.52 ms`（**6.13×**），在 `ctx=2560` 从 `230.19 → 30.24 ms`（**7.61×**），长上下文总 Prefill 从 `244.0 → 45.0 ms`（**5.43×**）。
4. **OPT-11 — 对等优化的 `Qwen3-0.6B BF16` 引擎**：
   - 同步应用 `uint4` 多行 GEMV、融合残差 `cuBLASLt` BF16 TC GEMM、`16.8 KiB` union SMEM Tensor Core FlashAttention 与 GQA-2× 16-split Flash-Decoding，作为同框架下的严格 BF16 对照基线。

### 3.2 模块化 `server/` 目录架构

将原单体 `apps/finfer_serve_main.cpp` 拆分为“通用服务骨架 + 按 `(模型, 量化)` 独立子目录与独立二进制”：

```text
server/
  common/
    serve_skeleton.hpp       # 通用 epoll HTTP/SSE + SHM IPC + Continuous Batching + Radix Prefix Pool + Metrics 骨架
  qwen3_06b_w8a8/
    traits.hpp, main.cpp     # 独立目标：build/finfer-serve-qwen3-06b-w8a8
  qwen3_06b_bf16/
    traits.hpp, main.cpp     # 独立目标：build/finfer-serve-qwen3-06b-bf16
  qwen35_08b_bf16/
    traits.hpp, main.cpp     # 独立目标：build/finfer-serve-qwen35-08b-bf16
apps/
  finfer_serve_main.cpp      # 兼容自动分发入口（35 行）
web/
  index.html                 # 实时按 /v1/metrics 动态展示当前加载模型与算子耗时剖析
```

---

## 4. 三方在线 Serving 服务指标对比

所有测试均在 RTX 4060 Laptop 上 **单服务独占 GPU**、开启 warmup，通过独立客户端 `scripts/bench_serving.py` 发送完全一致的请求序列与随机种子（`seed=42`）。同约 `3.6 GiB` KV 显存预算下：BF16 分配 `512` 页（32,768 tokens），INT8 KV 分配 `1024` 页（65,536 tokens）。

### 4.1 W2：无前缀高并发 32 Chat（128 reqs，`in=128..1016`，`out=128..384`，`0%` 前缀命中）

| 指标 | 官方 BF16 `vllm serve` | FInfer BF16 (`OPT-11`) | **FInfer W8A8+KV8 (`OPT-10`)** | W8A8 vs FInfer BF16 | W8A8 vs vLLM BF16 |
| --- | :---: | :---: | :---: | :---: | :---: |
| 成功数 / 总耗时 | 128/128 · 43.33 s | 128/128 · 28.93 s | **128/128 · 18.95 s** | **1.53× 更快** | **2.29× 更快** |
| **输出吞吐 (out tok/s)** | 766.97 | 1,148.84 | **1,753.90** | **+52.7%** | **+128.7% (2.29×)** |
| **总吞吐 (total tok/s)** | 2,435.36 | 3,647.93 | **5,569.17** | **+52.7%** | **+128.7% (2.29×)** |
| Mean / p50 / p90 / p99 **TTFT (ms)** | 359.4 / 189.2 / 1032.0 / 1527.2 | 323.7 / 131.5 / 1057.9 / 1901.0 | **232.4 / 81.0 / 837.3 / 1355.4** | p50 快 **1.62×** | p50 快 **2.34×** |
| Mean / p50 / p90 / p99 **TPOT (ms)** | 36.47 / 36.27 / 42.35 / 48.30 | 24.50 / 25.43 / 26.52 / 27.09 | **15.76 / 16.19 / 17.02 / 17.69** | p50 快 **1.57×** | p50 快 **2.24×** |
| p50 / p90 / p99 **ITL (ms)** | 30.32 / 55.73 / 136.65 | 20.53 / 47.61 / 62.66 | **13.21 / 29.65 / 38.19** | p99 快 **1.64×** | p99 快 **3.58×** |
| Mean / p50 / p99 **E2EL (s)** | 9.79 / 9.50 / 16.30 | 6.64 / 6.41 / 11.22 | **4.30 / 4.14 / 7.29** | 快 **1.54×** | 快 **2.28×** |

### 4.2 W1：多轮共享前缀 Wave QPS 波动压测（128 reqs，`QPS=4.0`，`burst=0.5`，`wave_amp=0.75`，`ctx<=3829`）

| 指标 | 官方 BF16 `vllm serve` | FInfer BF16 (`512` 页) | FInfer W8A8 (`OPT-09` 标量 Attn) | **FInfer W8A8 (`OPT-10` TC FlashAttn)** | OPT-10 vs FInfer BF16 / vLLM BF16 |
| --- | :---: | :---: | :---: | :---: | :---: |
| 前缀缓存命中率 | — | 43.7%（触发驱逐） | 78.1% | **78.1%（零驱逐）** | +34.4 pp vs BF16 |
| 总耗时 (s) / 峰值并发 | 67.31 s / 46 | 67.75 s / 41 | 70.89 s / 51 | **65.36 s / 35** | 排队积压显著最低 |
| Mean / p50 / p90 / p99 **TTFT (ms)** | 1596 / 326 / 4689 / 9514 | 3006 / 385 / 12103 / 14330 | 4501 / 2996 / 12441 / 17079 | **137.1 / 84.1 / 238.3 / 854.3** | Mean 快 **21.9×** / **11.6×** |
| Mean / p50 / p99 **TPOT (ms)** | 53.68 / 54.20 / 79.40 | 30.72 / 35.05 / 44.91 | 69.48 / 64.15 / 153.24 | **20.56 / 20.50 / 39.79** | p50 快 **1.71×** / **2.64×** |
| p50 / p90 / p99 **ITL (ms)** | 47.32 / 90.49 / 242.21 | 26.56 / 67.37 / 97.27 | 32.82 / 198.18 / 598.99 | **16.56 / 35.54 / 87.41** | p99 快 **1.11×** / **2.77×** |
| Mean / p99 **E2EL (s)** | 10.39 / 20.60 | 8.02 / 22.23 | 15.74 / 31.16 | **3.51 / 8.74** | Mean 快 **2.28×** / **2.96×** |

### 4.3 结论拆解

1. **框架本身收益（FInfer BF16 vs vLLM BF16）**：在相同 BF16 权重下，FInfer 凭借纯 C++20 `epoll` + 零拷贝 SHM IPC + 融合算子 + CUDA Graph，在 W2 高并发场景吞吐领先 vLLM **1.50×**（`1,148.8` vs `767.0 tok/s`），P99 ITL 降低 **2.18×**。
2. **纯粹量化收益（FInfer W8A8+KV8 vs FInfer BF16）**：无前缀纯计算/带宽场景（W2）再叠 **+52.7%（1.53×）** 吞吐与 **1.54×–1.64×** 延迟下降；多轮长上下文场景（W1）中，INT8 KV Cache 带来 **2× 等显存缓存容量**，彻底避免前缀驱逐，叠加 SM89 INT8 Tensor Core FlashAttention 将 Mean TTFT 压低 **21.9×**、P99 TTFT 压低 **16.8×**。
3. **综合收益（FInfer W8A8+KV8 vs vLLM BF16）**：在 GSM8K 全量准确率仅差 `-1.67 pp`（`61.64%` vs `63.31%`）的前提下，W2 输出吞吐达 vLLM BF16 的 **2.29×**，W1 波峰 Mean/P99 TTFT 领先 **11.1×–11.6×**，GSM8K 全量评测吞吐领先 **1.69×**。

---

## 5. 复现与启动命令

```bash
# 1. 编译与全套 16 项回归 / Roofline / 数值一致性测试
cmake --build /home/lzy/FInfer/build -j
ctest --test-dir /home/lzy/FInfer/build --output-on-failure

# 2. 启动 Qwen3-0.6B W8A8+GPTQ+QuaRot+KV8-block 独立服务（内置 Web Chat UI: http://127.0.0.1:18080/）
/home/lzy/FInfer/build/finfer-serve-qwen3-06b-w8a8 \
  --model-dir /home/lzy/QuanTools/runs/qwen3_06b/final_w8a8_gptq_math_quarot_kv8/output \
  --host 0.0.0.0 --port 18080 --max-seqs 32 --max-ctx 8192 --kv-pages 1024 --chunk 512

# 3. 启动 Qwen3-0.6B BF16 独立服务（内置 Web Chat UI: http://127.0.0.1:18082/）
/home/lzy/FInfer/build/finfer-serve-qwen3-06b-bf16 \
  --model-dir /home/lzy/models/Qwen3-0.6B \
  --host 0.0.0.0 --port 18082 --max-seqs 32 --max-ctx 8192 --kv-pages 512 --chunk 512
```
