# FInfer V2 DSpark 四并发验证与 PD 共置：代码级深度解析与示意图

> 本文基于本仓库（分支 `v2-rust-python`，`OPT-22` 至 `OPT-30`）源码与实测报告（[report.md](../profiles/bench_results/pd27/report.md)、[REPORT.md](../profiles/bench_results/pd27/ncu_quant32/REPORT.md)）整理，硬件环境为 RTX 4060 Laptop 8 GiB（WSL2 / SM89），模型为 `Qwen3-4B-NVFP4` + `DSpark-block7`（`gamma=7`、`width=8`，8,192 短词表 vs 目标 151,936 词表）。

---

## 全景概览：五项优化如何协同工作

| 模块 | 核心机制 | 关键代码路径 | 实测收益 / 约束 |
|---|---|---|---|
| **1. 并行验证** | 一次目标模型前向验证四路共 32 行，保留四张独立 CUDA Graph | [dspark.py](../python/finfer/speculative/dspark.py#L1085-L1436), [qwen3.py](../python/finfer/models/qwen3.py#L802-L831) | 32 行单步 `24.49 ms`（达带宽上限 `86.9%`），比 16 行仅多 `2.5%`，避免重扫 `2.82 GB` 权重 |
| **2. GPU–CPU 交互** | 双槽 `PlanRing` + 单计算流 + `_copy_stream` 仅等前一轮 decode Event | [executor.py](../python/finfer/runtime/executor.py#L786-L890), [dspark.py](../python/finfer/speculative/dspark.py#L2538-L2590) | 连续 `483` 个 decode 步之间 GPU 空隙合计约 `0.8 ms`；`11` 次独立 prefill 提前重叠提交 |
| **3. Mixed batching** | 在途 decode 用完整图、新到 prefill 用 37 段分段图；同步就绪保留 packed mixed | [scheduler.rs](../crates/finfer-control/src/scheduler.rs#L1277-L1351), [qwen3.py](../python/finfer/models/qwen3.py#L677-L776) | 自适应 packed mixed `326.52/332.45` vs 强制全拆分 `320.53/328.67 tok/s`；大桶加 360 MiB 反降速 |
| **4. 提高接受率** | 8K 小词表加载 DSpark 自训练输入 embedding + mask，词表外锚点回退目标模型 | [dspark.py (model)](../python/finfer/models/dspark.py#L394-L548) | 条件接受率 `64.69% → 67.92%`，首跳命中 `64.51% → 70.18%`，额外显存 `41.16 MiB` |
| **5. FP8 量化与 GEMM** | `<8192` 单块融合；`>8192` 分块无原子写部分极大值 + L1 warp 归约；SM89 分层 GEMM | [nvfp4_fp8_gemm_sm89.cu](../csrc/adallm/nvfp4_fp8_gemm_sm89.cu#L32-L166), [ops.py](../python/finfer/kernels/adallm/ops.py#L131-L148) | `32×4096` 量化 `12.90 μs → 3.21 μs`（`4.02×`），消除 `atomicMax` 与 `cudaMemsetAsync` |

---

## 1. 并行验证：四路共 32 行一次目标前向 + 四张独立 CUDA Graph

![并行验证与四张独立 CUDA Graph](assets/dspark/01_parallel_verify_4graphs.png)

### 1.1 为什么一次验证 32 行（`B=4 × width=8`）？

在 DSpark（`gamma=7`）投机解码中，每条活跃请求每步需要向目标模型提交 `1` 个 anchor token + `7` 个草稿提议 token = `8` 行。在 4 路并发（`B=4`）时，虽然同一请求内部 Markov 采样存在前后 token 的串行依赖，但**四路请求之间完全相互独立**。因此 `DSparkRunner` 将 4 条请求的 `4 × 8 = 32` 行直接打包为一次目标模型前向计算。

从 [report.md](../profiles/bench_results/pd27/report.md#L7-L31) 的带宽屋顶线分析可见：
- **单步总访存估算（`4.509 GB`）**：目标 NVFP4 投影及块尺度 `2043.74 MB` + 目标 BF16 `lm_head` `777.91 MB` + 草稿 5 层 BF16 `1009.25 MB` + 草稿短表头/Markov W2 `46.14 MB` + 辅助隐层 KV 投影 `117.96 MB` + 两套历史 KV `514.19 MB`。
- **屋顶线 vs 实测**：按实测可持续带宽 `212 GB/s` 计算，理论下界为 `4.509 GB / 212 GB/s = 21.27 ms`；32 行四图实测 `24.49 ms`，达到带宽参考速率的 **86.9%**。
- **对比 16 行或拆成两次前向**：降到 16 行仅能节省约 `2.5%` 时间（`24.49 → 23.86 ms`），而一旦把 32 行拆成两次目标前向，就必须额外再扫描一次目标权重（约 `2.82 GB`），得不偿失。因此默认保留 32 行一次性验证。

### 1.2 四张独立 CUDA Graph 的捕获与直写优化

在 [`DSparkRunner.capture_graphs()`](../python/finfer/speculative/dspark.py#L1085-L1436) 中，初始化阶段按 `buckets` **降序**（如 `4, 3, 2, 1`，确保如 Markov 等共享 scratch 缓冲区按最大 batch 尺寸分配）在同一个 `self._graph_pool` 下捕获四张独立图：

1. **`_draft_backbone_graphs[bs]`（`5.45 ms`）**：执行 [`forward_block_hidden_device`](../python/finfer/speculative/dspark.py#L1194-L1205)（5 层非因果注意力，处理 `bs × 7` 个位置）并经过短表输出头得到 `base_logits`。
2. **`_draft_greedy_tail_graphs[bs]`（`0.20 ms`）**：执行 [`sample_markov_greedy`](../python/finfer/speculative/dspark.py#L1207-L1219) 依次生成 7 个提议 token，并计算 `compute_confidence`。
3. **`_verify_forward_graphs[(bs, total_rows, mode)]`（`18.42 ms`）**：先准备目标 KV 元数据（`prepare_verify_device` / `prepare_verify_device_packed`），再调用 [`Qwen3.forward_step_verify_graph()`](../python/finfer/models/qwen3.py#L802-L831)。注意其中优化：当 `lm_head` 为 `TorchLinearAdapter` 且 dtype 匹配时，直接传入 `out=logits_out_buf[:nnz]` 原地写入图缓冲区，省去了 `32 × 151,936` BF16 logits 的额外拷贝。
4. **`_verify_greedy_epilogue_graphs[(bs, total_rows, mode)]`（`0.58 ms`）**：执行 [`dspark_greedy_accept_truncate`](../python/finfer/speculative/dspark.py#L1341-L1393) 完成最长前缀匹配、EOS/最大长度截断，随后仅将接受位置通过 `write_context_kv_device[_packed]` 写入草稿 KV 池。

```python
# python/finfer/models/qwen3.py:827-830
if isinstance(self.lm_head, TorchLinearAdapter) and hidden.dtype == logits_out_buf.dtype:
    self.lm_head(hidden, out=logits_out_buf[:nnz])
else:
    logits_out_buf[:nnz].copy_(self.lm_head(hidden))
```

**为什么保留四张独立图而不是合成一张？**  
实验在启用 `--single-graph` 开关（[`self._greedy_graphs`](../python/finfer/speculative/dspark.py#L1417-L1426)）时对比了四图与单图：同轮对比为 `24.48 ms` vs `24.51 ms`，额外 10 轮复测为 `25.66 ms` vs `25.88 ms`。二者延迟几乎一致，但四图天然解耦了草稿与验证阶段，可以灵活切换 `compact` / `cap-accept` 动态验证行预算桶（`tiers`）以及非贪心随机采样尾部。

---

## 2. GPU–CPU 交互：独立 Prefill 提前提交 + 侧流仅等前轮 Decode Event

![GPU-CPU 交互时序图](assets/dspark/02_gpu_cpu_overlap_sequence.png)

```mermaid
sequenceDiagram
    autonumber
    participant R as Rust Scheduler (PlanRing)
    participant P as Python Executor
    participant M as GPU Main Compute Stream
    participant C as GPU _copy_stream (D2H)

    rect rgb(239, 246, 255)
        Note over R,C: 连续 Decode 重叠 (Depth=1): 483 步空隙合计 ~0.8 ms
        P->>M: 发射 Decode N (buf=0, 4张图) + record(ev_N)
        P->>R: complete_decode_deferred_blocks(N) + schedule_step(N+1)
        R-->>P: 返回同构 Decode N+1 (slot/gen 匹配)
        P->>M: 切换 buf=1，紧跟入队 Decode N+1
        M-->>C: _copy_stream.wait_event(ev_N) (不被 N+1 阻塞)
        C-->>P: 拷贝 buf=0 到 pinned memory 并 sync
        P->>R: patch_deferred_decode_blocks(N) 提交真实长度
    end

    rect rgb(236, 253, 245)
        Note over R,C: 新请求到达时 Decode N 仍在途 (can_overlap=False)
        P->>R: schedule_step(allow_mixed=False) 排除在途槽位
        R-->>P: 在 PlanRing 第二槽位返回独立 Prefill
        P->>M: 在同一 Main Stream 紧跟 Decode N 提交 Prefill + record(ev_P)
        M-->>C: _drain_pending_spec_decode() 仅 wait_event(ev_N)
        C-->>P: 立即回读 Decode N 结果 (Prefill 继续在 GPU 上跑)
        P->>R: 提交 Decode N，下一轮再 wait_event(ev_P) 收取 Prefill
    end
```

### 2.1 连续 Decode 的 Depth=1 重叠与零空隙秘诀

在 [`Executor._step_overlap_spec()`](../python/finfer/runtime/executor.py#L786-L890) 中，执行器通过双缓冲（`buf_idx = 0 / 1`）与延迟提交（`complete_decode_deferred_blocks` + `patch_deferred_decode_blocks`）把 CPU 调度与上一轮 GPU 计算彻底重叠：
1. GPU 主计算流正在执行第 `N` 轮 Decode 时，CPU 先在 Rust 侧将第 `N` 轮标记为“暂记延后完成”，随即向 Rust 申请第 `N+1` 轮计划。
2. 当活跃请求集合与 `(slot, gen)` 完全一致时，CPU 直接切换至另一半缓冲区 `1 - prev.buf_idx`，**立刻把第 `N+1` 轮的 4 张图入队到 GPU 主计算流**。
3. 随后才在 [`_finalize_device_blocks`](../python/finfer/runtime/executor.py#L552-L588) 中读取第 `N` 轮的输出。

### 2.2 独立 Prefill 提前提交与 `_copy_stream` 侧流解耦

当第 `N` 轮 Decode 仍在 GPU 上执行时，如果此时有新请求进入（`len(_active_by_slot) != len(prev.recs)` 导致 `can_overlap=False`），老逻辑会先原地死等 Decode `N` 完成再调度新 Prefill，在 GPU 上留出一条 CPU 调度空隙。

优化后的 [`_step_overlap_spec()`](../python/finfer/runtime/executor.py#L801-L829) 做了关键改造：
- **双槽 `PlanRing` 提前入队**：只要没有在途取消且存在不在 `prev.req_ids` 中的新活跃请求，Executor 立刻调用 `self.core.schedule_step(epoch, allow_mixed=False)`。Rust 调度器的 [`StepPlan::check()`](../crates/finfer-control/src/scheduler.rs#L500-L508) 会自动跳过所有已在 `in_flight` 中的槽位，只在第二个 `PlanRing` 槽位中为新请求生成独立 `Prefill` 计划。
- **同一主计算流，无双流写竞争**：该独立 `Prefill` 紧跟在 Decode `N` 之后提交到**同一个** CUDA 主计算流（`Main Stream`），按顺序安全复用共享暂存区（scratch/KV buffers），最后由 [`_queue_samples()`](../python/finfer/runtime/executor.py#L766-L783) 把首 token 复制到 pinned memory 并记录 `ev_P`。
- **回读侧流只等 `ev_N`**：接着调用 `_drain_pending_spec_decode()` 回读 Decode `N`。由于 [`DSparkRunner.read_device_tokens()`](../python/finfer/speculative/dspark.py#L2538-L2590) 使用了独立的 `self._copy_stream`，它只执行 `copy_stream.wait_event(after_event)`（即仅等待 Decode `N` 的 `ev_N`，而不调用 `wait_stream(main_stream)`），因此**不会等待已经入队的 `Prefill` 结束**！Prefill 在主计算流上持续运行的同时，CPU 已经取回 Decode `N` 的 token 并完成提交，下一轮再通过 [`_drain_pending_decode()`](../python/finfer/runtime/executor.py#L694-L711) 等待 `ev_P`。

**实测数据（[report.md](../profiles/bench_results/pd27/report.md#L66-L69)）**：
- `655` 个步骤之间全部 GPU 事件空隙仅约 `75.6 ms`（占 `18.59 s` 总时长的 **0.41%**）；
- 其中连续 **`483` 个 decode 步骤**之间的 GPU 空隙合计仅约 **`0.8 ms`**；
- 共捕获 `11` 次独立新请求到达重叠回读（其中 `7` 次命中分段图，`4` 次走 eager）。

---

## 3. Mixed Batching：在途用完整图、新到用分段图、同步就绪保留 Packed Mixed

![Mixed Batching 调度与 37 段图架构](assets/dspark/03_mixed_batching_flow.png)

> 注：本图同时提供可编辑 Excalidraw 源文件：[03_mixed_batching_flow.excalidraw](assets/dspark/03_mixed_batching_flow.excalidraw)。

### 3.1 37 段 Prefill CUDA Graph 的构造与安全边界

在 [`Qwen3.capture_prefill_graphs()`](../python/finfer/models/qwen3.py#L677-L735) 中，为桶大小 `buckets = (7, 16, 32, 64, 96, 128)` 捕获分段图（每个桶共 `36 + 1 = 37` 段）：
- **前 36 段（`segments[0..35]`）**：捕获每层 Transformer 的 Norm + QKV 投影（或注意力输出投影与 MLP）；段与段之间在图外执行动态长度的 `kv_store_adapter.append_kv` 与 `attention_adapter.forward`，这样既能利用图消除算子启动开销，又能适应变长的 Paged KV 与因果注意力。
- **第 37 段（`segments[36]`）**：捕获最后一层 Norm + 辅助隐层输出，并在图内直接调用 `consume_aux`（即 [`DSparkRunner.inject_prefill_device`](../python/finfer/speculative/dspark.py#L1542-L1557)）把目标模型辅助隐层投影写入草稿 KV 池。
- **两条关键安全性防御**：
  1. **Pad 防 FP8 尺度污染**（[qwen3.py L750-759](../python/finfer/models/qwen3.py#L750-L759)）：由于 NVFP4 的激活量化会对整个桶（如 `bucket=64`）求 `amax`，真实行 `nnz < bucket` 时，必须用 `graph.input_ids[:1]` 和 `out[:1]` 填充尾部 `nnz:` 行，防止陈旧的 padding 数据污染整张激活表的 FP8 缩放因子；同时注意力与 KV 写入只切到 `[:nnz]`。
  2. **草稿 KV 越界隔离与 `min_tokens` 下界**（[dspark.py L1547-1557](../python/finfer/speculative/dspark.py#L1547-L1557)、[qwen3.py L727-729](../python/finfer/models/qwen3.py#L727-L729)）：在 `inject_prefill_device` 中，将超出 `qo_indptr_gpu[batch]` 的填充行显式屏蔽并映射到 `pool.scratch_page_id`；同时 [`_pick_prefill_graph`](../python/finfer/runtime/executor.py#L1158-L1162) 强制检查 `graph.min_tokens <= num_tokens <= bucket`，其中 `min_tokens` 对齐至 NVFP4 内核分发边界 `(1, 8, 17, 33, 65, 97, 385)`，避免 padding 跨越边界导致 GEMV/Split-K 归约顺序改变。

### 3.2 为什么保留同步 Packed Mixed，而不强制全部拆分，也不加 336–512 大桶？

在 Rust 调度器 [`schedule_step_with_mixed()`](../crates/finfer-control/src/scheduler.rs#L1305-L1316) 中：当没有在途 decode（即 P 与 D 在同一调度轮次同步就绪）且 `allow_mixed=True` 时，允许将未满批的 decoding 请求（每个请求带 1 行）与新到的 prefill chunk 打包进同一个 `StepMode::Mixed` 计划，同样复用分段图路径（`78` 次同步 packed mixed 中 `64` 次命中分段图，`14` 次回退 eager）。

`OPT-30` 对此进行了两项关键消融（均已记录并回退多余尝试）：

| 实验对照 | 引擎吞吐 (`tok/s`) | 分段图命中 / 额外显存 | 结论 |
|---|---:|---|---|
| **自适应（在途拆分 + 同步保留 Packed Mixed）** | **326.52 / 332.45** | `71 / 90` (`196 MiB`) | **保留（最优）** |
| **强制全部拆分 P 与 D** | `320.53 / 328.67` | — | 收益更差，多了独立调度与权重重扫 |
| **增加大桶 `[336, 384, 448, 512]`** | `320.11` (对照 `329.51`) | `88 / 90` (**`+360 MiB`** → `556 MiB`) | 显存暴涨且吞吐反降，`REVERTED` |

---

## 4. 提高接受率：8K 短词表加载 DSpark 输入 Embedding 与 Mask，词表外回退

![8K 短词表输入 Embedding 与回退路由](assets/dspark/04_dspark_8k_embed_fallback.png)

### 4.1 为什么原有共享词表限制了接受率？

DSpark-block7 是一个 5 层非因果（block-diffusion/mask-prediction）草稿模型，每步输入长度为 `gamma=7` 的序列：`[anchor_token, MASK, MASK, MASK, MASK, MASK, MASK]`。在早先版本（`OPT-22`）中，草稿仅替换了 8K 短词表输出头（projection + Markov W2），输入端直接复用目标模型 Qwen3-4B 的 `_shared_embed_tokens`。然而：
- DSpark 自身 checkpoint 中训练了独立的 `embed_tokens.weight`（尤其是 **`mask_token_id` 对应的嵌入向量**，每步 7 个位置中有 6 个都是它！）；
- 若将完整 `[151,936, 2560]` BF16 输入表直接加载上 GPU，需要额外消耗约 **742 MiB** 显存，对 8 GiB 显存极其不友好。

### 4.2 `41.16 MiB` 轻量级切片 + CUDA Graph 安全的 `torch.where` 回退

[`DSparkDraftModel.load_weights()`](../python/finfer/models/dspark.py#L435-L450) 与 [`_embed_block()`](../python/finfer/models/dspark.py#L540-L548) 用最小显存解决了这个问题：

1. **启动期 CPU mmap 精准切片**：从 CPU mmap 的 `embed_tokens.weight` 中，仅抽取 `8,192` 个 shortlist ID 以及（若不在其中的）`mask_token_id`，共 `8,193` 行上传至 GPU（`8193 × 2560 × 2 B = 41,948,160 B ≈ 40.00 MiB`）。
2. **构建 O(1) ID 映射表**：在 GPU 上保存一个 `lookup` 张量（`[151936]` `int64`，`1,215,488 B ≈ 1.16 MiB`），词表外位置填 `-1`，词表内位置填紧凑行号 `0..8192`。两项合计精确占用 **`43,163,648 B ≈ 41.16 MiB`**（对应 [`estimate_weight_bytes()`](../python/finfer/models/dspark.py#L394-L404) 中的显存预算）。
3. **运行时无分支回退**：
   ```python
   # python/finfer/models/dspark.py:540-548
   def _embed_block(self, input_ids: torch.Tensor) -> torch.Tensor:
       assert self._shared_embed_tokens is not None
       shared = F.embedding(input_ids, self._shared_embed_tokens)
       if self._draft_embedding is None:
           return shared
       rows, lookup = self._draft_embedding
       ids = lookup[input_ids]
       # Any target token, including one outside the shortlist, may be the anchor.
       return torch.where((ids >= 0).unsqueeze(-1), F.embedding(ids.clamp_min(0), rows), shared)
   ```
   因为第 0 列的 `anchor` 可能来自目标模型全词表中的任意生僻词，一旦 `ids < 0`，`torch.where` 自动从目标模型的 `_shared_embed_tokens` 回退；而全张量定长操作无需任何 host 分支，**完全兼容 CUDA Graph 捕获**。

### 4.3 消融实验数据（`OPT-28`）

| 实验配置 | 首个提议命中率 | 条件接受率 | 有效 token / 请求 / 步 | 说明 |
|---|---:|---:|---:|---|
| 基线（全共享目标输入嵌入） | `64.51%` | `64.69%` (`3175/4908`) | `2.686` | `OPT-26` |
| 仅替换 Mask 嵌入 | — | `65.86%` | — | 验证 Mask 对齐贡献显著 |
| 同时替换短表输入 + 短表输出头 | — | `66.98%` | — | 输出头替换反略逊于目标切片 |
| 仅替换输入嵌入（原型） | — | `67.84%` | — | — |
| **最终方案（8K 输入 + Mask + 锚点回退）** | **`70.18%`** | **`67.92%`** (`3305/4866`) | **`2.917`** | 保留目标切片输出头，端到端 HTTP `298.34 → 315.52 tok/s` |

---

## 5. FP8 动态量化（12.90 μs → 3.21 μs）与 SM89 NVFP4×FP8 GEMM

![FP8 动态量化与 SM89 NVFP4xFP8 GEMM 分发](assets/dspark/05_fp8_quant_and_gemm.png)

### 5.1 为什么 `32 × 4096` 动态量化曾高达 `12.90 μs`？

在 `Qwen3-4B-NVFP4` 的 32 行并行验证中，36 层每层有 4 次线性层激活量化（共 144 次/步），输入形状固定为 `32 × 4096`（即 `pairs = 65,536` 个 `__nv_bfloat162` 对）。旧版量化存在两大瓶颈：
1. **额外清零节点**：每次量化前都先调 `cudaMemsetAsync(amax, 0, sizeof(*amax), stream)`，在 CUDA Graph 中多出一个独立的 memset 节点开销；
2. **原子竞争或单 SM 瓶颈**：多 CTA 对同一全局 `amax` 地址做 `atomicMax` 产生严重串行竞争；而早期单 CTA 方案则让 RTX 4060 的 24 个 SM 中有 23 个处于闲置状态。

### 5.2 新版双阶段无原子、无清零量化器（`3.21 μs`，4.02× 加速）

在 [`finfer_adallm_fp8_activation_quantize_v2`](../csrc/adallm/nvfp4_fp8_gemm_sm89.cu#L989-L1005) 与 [`quantize_fp8_e4m3_native`](../python/finfer/kernels/adallm/ops.py#L131-L148) 中：
- **工作区扩展**：`workspace = torch.empty(1 + 96, dtype=torch.float32)`，第 0 个 word 存输出 `scale`，后 `96` 个 word 存各 block 的 partial `amax`。
- **小尺寸融合路径（`pairs <= 8192`）**：启动单个 `1024` 线程 CTA（`fp8_activation_quantize_1blk_sm89_kernel`），利用 `uint4`（16B = 4 个 `bf162`）向量化加载、共享内存完成两阶段归约后直接写入 `uint2`（8B = 8 个 `fp8`），单次启动完成。
- **中大尺寸双阶段路径（`pairs > 8192`，对 `32×4096` 取 `blocks = 64`）**：
  1. **Stage 1（`fp8_activation_amax_sm89_kernel<<<64, 256>>>`）**：每线程以 `uint4` 读取 4 对 BF16，利用 `(packed & 0x7fffu)` 屏蔽符号位直接做无符号整型比较，块内 `warp_max` + 共享内存归约后，**每个 block 直接写回自己的槽位 `amax[blockIdx.x] = bits`**。因为每次 launch 都会覆盖全部 `blocks` 个槽位，**彻底消除了 `cudaMemsetAsync` 和 `atomicMax`**！
  2. **Stage 2（`fp8_activation_cast_sm89_kernel<<<64, 256>>>`）**：每个 warp 利用 L1 缓存广播读取全部 `64` 个 partial（`amax[0..63]`），用 SM89 硬件指令 `__reduce_max_sync(0xffffffffu, bits)` 瞬间算出全局最大值并换算 `step = max(1e-12f, maximum) / 448.0f`；随后再次 `uint4` 读入、`__nv_fp8x2_e4m3` 转换、`uint2` 写回全局内存。

在 [ncu_quant32/REPORT.md](../profiles/bench_results/pd27/ncu_quant32/REPORT.md#L7-L20) 中：
- 同一张 CUDA Graph 内实测从 `12.90 μs` 降至 **`3.21 μs`**（若扩到 `128` blocks 为 `3.19 μs`，边际收益仅 `0.02 μs`，故保留 `64` blocks）；
- NCU 隔离回放显示两阶段分别为 `3.680 μs`（37 寄存器，DRAM 读占比 33.21%）与 `3.936 μs`（24 寄存器，L2 命中 38.11%），36 层 144 次量化总耗时由 `~1.86 ms` 压缩至 **`~0.46 ms`**。

### 5.3 SM89 NVFP4×FP8 GEMM 分发阶梯（`OPT-26 / OPT-27`）

在 [`finfer_adallm_nvfp4_fp8_linear`](../csrc/adallm/nvfp4_fp8_gemm_sm89.cu#L1007-L1102) 中，针对不同 `M` 行数（对应 decode、32 行投机验证、mixed/prefill 桶）精准分发不同 tile 与 Split-K 策略：
- **`M = 1..7`**：带宽受限，走 `__ldg` + `__hfma2` 优化的 `nvfp4_fp8_gemv_sm89_kernel`（`M≤4` 每 warp 2 行，`M=5..7` 每 warp 1 行）。
- **`M = 8..16`**：`<16, 32, 128, 1, 4>`，不开启 Split-K（`ALLOW_SPLIT_K=false`）。
- **`M = 17..32`（32 行并行验证主力）**：`N <= 2560` 用 `<32, 32, 256>`，`N > 2560` 用 `<32, 64, 128>`，**开启自适应 Split-K**（当 `tiles < 5 * SM && K >= 2048` 时拆分至最多 `8` 份写入 4 MiB graph-safe 暂存并由 `nvfp4_splitk_reduce_sm89_kernel` 归约）。
- **`M = 33..96`**：针对宽矩阵 `N >= 15360`（`gate_up` 投影）重分片为 `<64/96, 64, 128>` 并**关闭 Split-K**（因为宽 `N` 本身已能铺满 24 个 SM，避免多余归约与读流量）；其余 `N` 保持 Split-K。
- **`M = 97..384`**：`<128, 64, 64>` 关闭 Split-K，**坚持寄存器内在线解包 NVFP4**，避免先写回解包后的全量 FP8 权重再读回的内存往返开销。
- **`M > 384`**：仅当 `M` 足够大能均摊权重解码成本时，才调用 `nvfp4_decode_weights_sm89_kernel` 预解码到 FP8 scratch 并执行 `<64, 128, 64>` GEMM。

结合上述量化与 GEMM 优化，4 路 32 行并行验证的单步目标前向由 `19.20 ms` 降至 `18.42 ms`，整步从 `25.51 ms` 降至 **`24.49 ms`**；四轮交替盲测 HTTP 服务吞吐由 `298.34 tok/s` 提升至 **`315.52 tok/s`**（`+5.76%`），TPOT 中位数均值从 `11.66 ms` 降至 **`10.88 ms`**。
