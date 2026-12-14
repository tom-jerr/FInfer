# FInfer Architecture V2（Rust + Python）精简可组合设计文档

> **状态**：待评审（Phase 1：M1–M5 垂直闭环）  
> **日期**：2026-12-13  
> **仓库策略**：保留 `/home/lzy/FInfer` 当前 `agentic-l2`（C++20 V1）分支与未提交改动不受污染；实施时从 `master` 切新分支 `v2-rust-python`（推荐通过独立 git worktree `/home/lzy/finfer-v2`）新建 `crates/` 与 `python/finfer/`，参考但不强耦合 `MiniInfer`。

---

## 1. 架构定位与核心思想（Intent & Principles）

FInfer V2 的核心目标是构建一个**高内聚、低耦合、组件可插拔组合**的 Rust + Python 推理底座，使接入新模型（如 `Qwen3`、`Qwen3.5 Hybrid`、`DeepSeek V3`）、切换并行策略或替换算子后端时无需修改控制面核心代码：

1. **Rust 独立控制面组件（100% 模型/并行无关）**：
   - `RequestFSM`（请求生命周期状态机）、`CacheManager`（统一 KV/Recurrent/Window 页槽与前缀复用）、`Scheduler`（连续批处理调度器）是**彼此独立、可单独测试和替换**的组件。
   - **事前拒绝（Upfront Rejection）**：所有 FSM 合法性校验、同步组约束校验与多状态资源配额预留全部在**生成执行计划之前**完成；条件不满足直接拒绝或退回排队，绝不发出半预留或非法计划，因此运行期无需复杂的事后多态事务回滚状态机。
2. **即插即用并行策略（`ParallelStrategy`）**：
   - 给定模型与并行策略后，由 `ParallelStrategy` 插件负责权重切分、线性层通信包装，并向控制面输出一份轻量的 `SyncRule`（同步顺序与空 Rank 策略），不把并行拓扑逻辑硬编码进调度器或模型定义。
3. **零拷贝通用计划传递（Pinned `PlanRing`）**：
   - Rust 将 **100% 通用调度事实**（槽位、世代、长度、token、增量页表更新、通用状态操作）直接原地写入 Python 预分配的 Pinned 字节缓冲，**不含任何特定算子后端（如 FlashInfer）专属字段**，彻底告别 `PyDict` 查找与 NumPy 逐字段拷贝。
4. **薄 Adapter 执行面（Python）**：
   - 现有后端（FlashInfer、PyTorch/cuBLAS、未来 DeepGEMM/DeepEP/FLA-GDN）只需一层薄 Adapter 将通用 `PlanView` 转成自身所需输入即可工作。换模型时只需按“**Model + StateSpec + ParallelStrategy + Adapters**”组合；等真正从 Profile 观测到某处是瓶颈时，再按需升级或替换单个 Adapter（例如升级 FlashInfer 版本，或通过可选扩展槽位从 Rust 透传派生字段）。

### 六条工程红线

1. **控制面模型/后端无关**：Rust `crates/finfer-core` 与 `crates/finfer-control` 禁止出现模型名枚举或特定算子后端字段。
2. **启动期完成装配与校验**：所有结构匹配、对齐、显存预算与通信顺序冲突均在 `EngineBuilder.build()` 时拦截，热路径零字符串/哈希表查找。
3. **事前校验 + 零分配热路径**：计划生成失败零状态泄漏；运行期在途槽位仅使用固定大小数组 `[InFlightSlot; K]`（仅 `Free` / `InFlight` 两态）+ 取消掩码，禁止每步堆分配事务对象。
4. **零 `libtorch` 链接**：`finfer-py` 动态库通过 `ldd` 强制校验不链接 `libtorch`。
5. **复用成熟算子优先**：Phase 1 直接复用 **`flashinfer-python==0.7.7`** 与 PyTorch/cuBLAS（包括 FlashInfer 的 Paged Attention、KV Append、RoPE、RMSNorm 与无排序采样算子），不提前手写大融合 Triton 核。
6. **测试与数值门禁先行**：所有控制面改动须过 DST 确定性仿真；所有模型/Adapter 改动须过 L0 PyTorch 参考对齐。

---

## 2. 第一期范围（M1–M5 垂直闭环）与非目标

### Phase 1 Goals（M1–M5）

| 里程碑 | 核心交付 |
|---|---|
| **M1** | `finfer-core` + `finfer-control` 独立组件（`RequestFSM`、`Scheduler`、固定 `[InFlightSlot; 4]` 环与 `(SlotId, Generation)` 防 ABA）+ `finfer-control/tests/dst.rs`（`proptest` DST）+ `finfer-sim`（以 **NVIDIA AISim (`ai-dynamo/aisim`)** 为仿真主体，注入 FInfer 自研 `finfer-control` 调度与 KV/State 管理逻辑） |
| **M2** | 独立 `CacheManager`（`StateSpec`：`AppendOnly` Paged KV、`Recurrent` FixedSlot、`SlidingWindow`）+ 多状态 `RadixCache`（返回 `RestorePlan`，在 `proptest` DST 与 `finfer-sim` AISim Replay 中验证 `qwen3.5-0.8B` 3 状态与原子准入/事前拒绝） |
| **M3** | 64B 固定 `PlanHeader` + 100% 通用 `PlanLayout` + `finfer-py` 零拷贝 Pinned `PlanRing`（`torch.uint8` pinned buffer，`ldd` 验证零 `libtorch` 依赖） |
| **M4** | Python 薄执行底座与 Adapters：`KVStoreAdapter`（静态 KV 池 + 轻量增量页表更新 + `flashinfer.page.append_paged_kv_cache` / `flashinfer.rope`）、`AttentionAdapter`（`FlashInferAttentionAdapter` 0.7.7 + `TorchRefAttentionAdapter`）、`NormAdapter`（`flashinfer.norm.rmsnorm` / `fused_add_rmsnorm`）、`LinearAdapter`、`SamplerAdapter`（`flashinfer.sampling`） |
| **M5** | `EngineBuilder(...).build()` 启动期薄装配校验 + `ParallelStrategy` 接口（真机 `SingleGPU`；单测/DST 覆盖 `TensorParallel` 与 `AttentionDP+EP` 同步规则）+ RTX 4060 真机跑通 `/home/lzy/models/Qwen3-0.6B`（BF16） |

### Non-Goals（Phase 1 明确不做）

- 重型 7 步图编译器、3 层 IR、`EffectSpec` 别名图、Metadata DAG 成本编译、9 分区 Arena 规划器。
- 9 态运行期重型 `StepTransaction` 状态机；大融合 Triton Metadata/Sampling 内核；L4 Persistent Kernel；自动优化搜索闭环。
- CUDA Graph Capture 与 `max_in_flight > 1` Host/Device Overlap（M6；当前 `PlanRing` 与 Adapter 接口保持平滑兼容）。
- `qwen3.5-0.8B` 真实 GPU Hybrid Kernel 执行（M7；Phase 1 在 `proptest` DST 与 `finfer-sim`（AISim Replay + `finfer-control`）中验证其控制面多状态恢复逻辑）。
- 多卡真实 NCCL/DeepEP、跨进程 UDS+SHM IPC（M8–M9）、MTP GPU 投机执行（M10）、PD TransferEngine（M11）、INT8/FP8 量化（M12）、HTTP/SSE 服务。

---

## 3. 环境约束与仓库策略（Constraints）

- **代码隔离**：不动 `agentic-l2` 当前工作区；实施时基于 `master` 建分支 `v2-rust-python`（推荐独立 git worktree `/home/lzy/finfer-v2`），并在新分支维护适配 Rust + Python 的 `AGENTS.md`（若需提交 `docs/superpowers/`，在 V2 分支调整 `.gitignore`）。
- **已验证本机环境**：
  - Rust：`rustc 1.98.1`、`cargo`（`~/.cargo/registry/cache` 已离线缓存 `pyo3 0.29`、`numpy 0.29`、`serde 1.0`、`serde_json 1.0`、`bytemuck 1.25`、`bitflags 2.13`、`proptest 1.11`）。
  - Python：由于 `flashinfer-python==0.7.7` 要求 Python `>= 3.11`，而本机 `uv` 已就绪 `cpython-3.12.12`，V2 在 `/home/lzy/finfer-v2/.venv` 创建独立 Python 3.12 虚拟环境（安装 `torch` cu128、`flashinfer-python==0.7.7`、`safetensors`、`tokenizers`、`transformers`、`pytest`），不污染 `/home/lzy/MiniInfer/.venv`。
  - 扩展构建：未安装 `maturin`，使用 `scripts/build_v2_ext.sh`（`PYO3_PYTHON=/home/lzy/finfer-v2/.venv/bin/python cargo build --release -p finfer-py --offline` + 拷贝 `.so` + `ldd` 零 `libtorch` 校验）。
- **硬件与首模型实测参数**：
  - GPU：RTX 4060 Laptop（`8188 MiB`，SM89）。
  - `/home/lzy/models/Qwen3-0.6B`：`model_type="qwen3"`，`bfloat16`，`hidden_size=1024`，`intermediate_size=3072`，`num_hidden_layers=28`，`num_attention_heads=16`，`num_key_value_heads=8`，`head_dim=128`（含 Q/K RMSNorm `q_norm`/`k_norm`），`rms_norm_eps=1e-6`，`rope_theta=1000000`，`vocab_size=151936`，`tie_word_embeddings=true`，`max_position_embeddings=40960`。
  - 显存预算：8188 MiB 中 BF16 权重占 ~1.5 GB，预留 ≥ 1.5 GB 给系统/WSL2/PyTorch 上下文，静态 KV 与执行缓冲上限控制在 `≤ 4.5 GB`。

---

## 4. 方案对比与选型（Approaches）

在讨论过程中围绕两个关键维度做了方案取舍并定型：

1. **仓库与 IPC 形态**：选择 **4-Crate 紧致 Rust 工作区 + 进程内 PyO3 Pinned `PlanRing`**，而不采用首日 15 Crate + 跨进程 UDS/SHM（开发与调试负担过重），也不采用纯 Rust + CUDA Driver API（放弃 PyTorch/FlashInfer/Triton 生态）。`PlanRing` 从第一天即为定长字节槽位 ABI，M8 迁往 POSIX SHM 时无需改写协议。
2. **控制/编译器重量与 Adapter 分工**：选择 **极简可组合版**（Rust 产出 100% 通用调度事实 + Python 启动期薄装配校验 + 薄后端 Adapter），裁掉先前过度设计的 7 步图编译器、9 态事务机和自研 Triton 元数据大融合核。各算子优先直接封装 **`flashinfer-python 0.7.7`** 原生算子（`BatchPrefill/Decode`、`append_paged_kv_cache`、`apply_rope`、`rmsnorm`、`sampling`）；`FlashInferAttentionAdapter` 在 `prepare()` 里按需处理长度索引，未来如在极小 batch Profile 出瓶颈，再通过 `PlanLayout` 可选扩展槽位由 Rust 透传即可。

---

## 5. 组件架构与仓库布局

```mermaid
flowchart LR
    Builder["EngineBuilder.build()\n启动期薄装配与校验"] -. "冻结 RuntimeConfig + PlanLayout" .-> Control
    Builder -. "分配 Pinned Ring + KV Pool + Shard Weights" .-> Exec

    subgraph Control["Rust 控制面（模型/并行无关，py.allow_threads 释放 GIL）"]
        FSM["RequestFSM"]
        Cache["CacheManager + RadixCache"]
        Sync["SyncRule"]
        Sched["Scheduler（事前拒绝 -> Typestate 校验 -> 写 Ring）"]
        FSM --> Sched
        Cache --> Sched
        Sync --> Sched
    end

    Ring["Pinned Host PlanRing（K=4 定长字节槽位，100% 通用事实）"]

    subgraph Exec["Python 执行面（薄组合 + 现成后端 Adapter）"]
        Model["Model（如 Qwen3）"]
        Par["ParallelStrategy（SingleGPU / TP / DP+EP）"]
        Adapters["Adapters（FlashInfer / PyTorch / KVStore / Sampler）"]
        Model --- Par
        Model --- Adapters
    end

    Sched -- "Field<T> 原地写" --> Ring
    Ring -- "Zero-Copy Tensor Views" --> Exec
    Exec -- "completion(sampled_tokens, status)" --> Sched
```

### 5.1 Rust 4-Crate 结构

| Crate | 核心模块 | 职责 |
|---|---|---|
| `crates/finfer-core` | `ids`, `abi`, `state`, `sync`, `config` | `SlotId`/`Generation`/`ReqId`；64B `PlanHeader`、`PlanLayout`、`Field<T>`、`ExtensionFieldSpec`；`StateSpec`/`RestorePlan`；`SyncRule`/`CollectiveSchedule`；`RuntimeConfig` |
| `crates/finfer-control` | `fsm`, `cache`, `scheduler`, `coordinator` (+ `tests/dst.rs`) | 三个严格解耦组件：`RequestFSM`、`CacheManager`（含 `RadixCache`）、`Scheduler`（含事前拒绝检查、原子预留、`[InFlightSlot; 4]` 环状态）与 `GroupCoordinator`；`tests/dst.rs` 承载纯 Rust 离线 `proptest` DST（单状态、Hybrid 3 状态、事前拒绝无泄漏、取消/ABA、多 Rank 同步死锁检测） |
| `crates/finfer-sim` | `aisim_adapter`, `perf_bridge`, `replay_harness` | 以 **NVIDIA AISim (`ai-dynamo/aisim` / `aisim_core`)** 为仿真主体：复用 AISim 的 `aisim_core::replay`（确定性虚拟时钟、Trace/Workload 回放、聚合/PD 分离拓扑与 `ReplayReport`）与 `aisim_core::perfmodel`（硬件与算子步级时延预测），**将其内部调度器与 KV 缓存记账替换为 FInfer 自己的 `finfer-control`（`RequestFSM` + `CacheManager`/`RadixCache` + `Scheduler` + `GroupCoordinator`）**，保证线上控制面与离线仿真 100% 同源码无漂移；通过 `third_party/aisim`（`upstream-aisim` feature）挂接上游 `aisim_core`，并保留与 AISim `ReplaySpec`/`PerfModel`/`ReplayReport` 同构的最小离线回放驱动以确保无网 `cargo test --offline` 100% 可跑 |
| `crates/finfer-py` | `ring_writer`, `bindings` | PyO3 `cdylib`：接收 `RuntimeConfig` + Pinned `torch.uint8` raw pointer；暴露 `submit_request`、`cancel_request`、`schedule_step`、`complete_step`（内部 `py.allow_threads` 释放 GIL） |

### 5.2 Python 包结构（`python/finfer/`）

```text
python/finfer/
├── __init__.py
├── builder.py                     # EngineBuilder 薄装配校验 + Engine.generate()
├── specs.py                       # StateSpec / ModelConfig / RuntimeConfig / ExtensionFieldSpec
├── parallel/
│   ├── base.py                    # ParallelStrategy 协议与 SyncRule 导出
│   ├── mesh.py                    # DeviceMesh 与重叠通信组定义
│   ├── single_gpu.py              # SingleGPU（Phase 1 真机默认）
│   ├── tensor_parallel.py         # TensorParallel（切分与通信规则，单测/DST 验证）
│   └── attention_dp.py            # AttentionDP + MoE EP 通信与空 Rank 规则（单测/DST 验证）
├── adapters/
│   ├── base.py                    # AttentionAdapter / KVStoreAdapter / NormAdapter / LinearAdapter / SamplerAdapter 协议
│   ├── attention_flashinfer.py    # FlashInfer 0.7.7 Adapter（预分配缓冲 + batch_invariant 支持）
│   ├── attention_torch_ref.py     # 纯 PyTorch PagedAttention 参考兜底
│   ├── norm.py                    # flashinfer.norm.rmsnorm / fused_add_rmsnorm 封装
│   ├── linear_torch.py            # PyTorch/cuBLAS Linear（支持 ParallelStrategy 包装）
│   ├── kv_store.py                # 增量页表应用 + flashinfer.page.append_paged_kv_cache / rope
│   └── sampler.py                 # flashinfer.sampling（Top-K/Top-P/Min-P）+ Greedy/确定性采样
├── runtime/
│   ├── plan_ring.py               # Pinned torch.uint8 Ring 分配与零拷贝 Slice Views
│   ├── kv_pool.py                 # GPU 静态 Paged KV Cache 与 PageTable 缓冲
│   └── executor.py                # 外层步进循环：schedule_step -> GPU Forward -> complete_step
└── models/
    └── qwen3.py                   # Qwen3-0.6B 声明式 Model 组装 + Safetensors 加载
```

---

## 6. 五个关键接口设计

### 6.1 独立组件边界与“事前拒绝”机制（`RequestFSM` + `CacheManager` + `Scheduler`）

#### 组件 1：`RequestFSM`
显式状态：`Queued -> Admitted -> Prefilling -> Decoding -> Finished | Cancelled | Rejected`，并支持受控抢占回退 `Prefilling | Decoding -> Preempted -> Queued`（**设计者裁定**：采用**重算式抢占**——释放活跃 KV/State 页槽并保留请求在 Rust 侧的 prompt + 已生成 token 历史，重新排队后借助 `RadixCache` 恢复前缀并重算尾段；同时在准入阶段保留 `free_or_evictable >= unmatched_pages + min_decode_headroom` 门限减少突发抖动）。任何未在转移表中的非法转换直接返回 `Err(FsmError)`，独立可单测，不依赖 KV 池实现。

#### 组件 2：`CacheManager`（通用多状态 + `RadixCache`）
- **`StateSpec`**：声明 `kind`（`AppendOnly` | `SlidingWindow` | `Recurrent` | 预留 `Derived`/`Immutable`/`Speculative`）、`storage`（`Paged { page_size, bytes_per_page }` | `FixedSlot { bytes_per_slot, ckpt_slots }`）、`rollback`（`Truncate` | `CheckpointOrRecompute`）、`prefix`（`PageAligned` | `CheckpointBoundary` | `NonReusable`）。
- **两段式原子预留**：`try_reserve_all(&[(StateId, Demand)]) -> Result<ReservationReceipt, OutOfMemory>`。按序预留全部状态；任意一个状态不足时立即回滚前面已分配的配额并返回 `Err(OutOfMemory)`，保证**失败零泄漏**。
- **多状态前缀匹配与 3 状态语义（设计者裁定）**：
  - `match_prefix() -> RestorePlan` 对每个可复用状态取可用前缀位置，返回一致短板 `resume_position = min_s(available_pos(s))`、`restore_ops` 与 `recompute_from`，并支持成本门控 $C_{\mathrm{reuse}} < C_{\mathrm{recompute}}$。
  - 针对 `qwen3.5-0.8B` 的 3 状态组合：`SlidingWindow`（如 `conv_state`，宽度 4）与 `Recurrent`（`gdn_state`）同样绑定 `PrefixReusePolicy::CheckpointBoundary`，在 `ckpt_stride` 边界协同落盘，从而一致回退到 `6144`。
  - 当 `resume_position`（`6144`）低于 `AppendOnly` KV 命中（`8192`）时，新请求**只引用 `RadixCache` 中 `[0..6144)` 的共享前缀页，从 `6144` 起分配独立新页（COW/Append）**，绝不截断或覆写 `RadixCache` 里 `[6144..8192)`，避免影响并发共享 `8192` 的其他请求。
  - 运行中到达 `ckpt_stride` 边界时，若公共 Checkpoint 池已满（先尝试 LRU 驱逐未被引用的旧 Checkpoint；若全部被活跃占用），则**跳过本次可选 Checkpoint 落盘而不阻断当前 Decode 步**（活跃请求状态与可选前缀 Checkpoint 解耦）。

#### 组件 3：`Scheduler`（事前拒绝 + 无堆分配环槽）
1. **编译期零开销 Typestate**：`schedule_step()` 内使用 `DraftPlan -> CheckedPlan -> ReservedPlan`（Zero-sized phantom markers）：
   - 先过 `RequestFSM` 合法性 + `SyncRule`（如多 Rank 组是否对齐、空闲 Rank 是否需要 Dummy）；
   - 再调用 `CacheManager::try_reserve_all()` 一次性预留本步全部增量页/槽（`page_size=16` 时 Decode 每 16 步有 15 步 `need_pages == 0`，只做一次整数检查）；
   - **任一步检查失败即事前拒绝（退回排队或触发抢占），绝不向 `PlanRing` 写任何字节**。
2. **极简在途管理（2 状态固定数组）**：仅当全部校验与预留通过后，写入 `PlanRing[ring_idx]` 并更新 `[InFlightSlot; 4]`（仅 `Free` 或 `InFlight { step_id, entries, cancel_mask }` 两态）。
3. **取消与回收**：若请求在在途期间被取消，只设置 `cancel_mask` 对应位并递增该请求槽位的 `Generation`（防 ABA）。`complete_step()` 检查 `cancel_mask`：被取消请求直接丢弃其采样 token 并归还 `CacheManager` 全量页/槽；正常请求推进 `committed_len` 并置回 `Free`。
4. **外层步进循环与分离步态**：Python `executor.py` 持有外层循环（`schedule_step` → GPU 执行 → `complete_step`）。Phase 1 默认 `max_in_flight = 1` 且分离 Chunked Prefill 步（`StepMode::Prefill`）与 Decode 批步（`StepMode::Decode`），保留 `K=4` `PlanRing` 供 M6 直接开启 Overlap。

---

### 6.2 即插即用 `ParallelStrategy` 接口

```python
class ParallelStrategy(Protocol):
    mesh: DeviceMesh
    def shard_weight(self, weight_name: str, tensor: torch.Tensor) -> torch.Tensor: ...
    def wrap_linear(self, role: str, layer: nn.Module) -> nn.Module: ...
    def export_sync_rule(self) -> SyncRule: ...
```

- **职责分离**：Model 只按逻辑角色命名线性层（如 `"qkv_proj"`、`"o_proj"`、`"gate_up_proj"`、`"down_proj"`）；切分维度（Column/Row Parallel）和通信插入（`AllReduce` / `AllToAll`）全由 `ParallelStrategy` 在启动期封装，不污染模型组网代码。
- **`SyncRule`（即插即用同步契约与多 Rank 归属，设计者裁定）**：
  - **控制面实例归属**：每个独立 DP Rank 拥有自己的 `Scheduler + CacheManager` 实例（与 M8 每 GPU 一进程天然同构，无需改写控制面），通过轻量 `GroupCoordinator` 聚合各 Rank 的 `StepIntent` 并统一签发 `collective_epoch`；同一 TP 组共享一个 `Scheduler` 决议（组内全员同步执行）。
  - **DP + EP 步态兼容**：在同一 `collective_epoch` 内，各 DP Rank 可以独立跑 `Prefill` 或 `Decode`，**当且仅当**对应执行程序声明了兼容的 `CollectivePhase` 序列（相同 `order`、`group_id` 与操作次序）；空闲 Rank 按 `IdlePolicy` 参与（`SkipWhenGroupIdle` | `ParticipateWithZeroCount` | `ParticipateWithDummyBatch` | `ParticipateWithPadding`）。
  - **静态死锁不变式**：`EngineBuilder.build()` 强制校验同一 `DeviceMesh` 下所有跨 Rank 并发执行组合的不可跳过集合通信序列 `(order, group_id, operation)` 完全一致，且 `SkipWhenGroupIdle` 仅允许在该通信组**全体成员**均空闲时生效，从而在启动期彻底拦截跨通信器死锁。
- **Phase 1 覆盖**：真机默认使用 `SingleGPU`；`TensorParallel` 与 `AttentionDP+EP` 通过 Python 单元测试与 `finfer-sim` DST 验证同步规则与防死锁检查。

---

### 6.3 零拷贝通用 `PlanRing` ABI（Rust → Python）

#### 64 字节固定头（无动态偏移表）

```rust
#[repr(C, align(64))]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PlanHeader {
    pub step_id: u64,
    pub collective_epoch: u64,
    pub runtime_generation: u64,
    pub step_mode: u32,        // 0 = Idle, 1 = Prefill, 2 = Decode (flags 预留混合标志)
    pub layout_id: u32,
    pub num_requests: u32,
    pub num_tokens: u32,
    pub num_page_updates: u32,
    pub num_state_ops: u32,
    pub flags: u32,            // HAS_PREFILL | HAS_DECODE | IS_DUMMY
    pub abi_version: u32,      // 0x4649_0002
    pub _reserved: [u32; 2],   // 补齐严格 64 字节
}
const _: () = {
    assert!(core::mem::size_of::<PlanHeader>() == 64);
    assert!(core::mem::align_of::<PlanHeader>() == 64);
};
```

#### 100% 通用核心字段（`CoreOffsets` —— 零 FlashInfer 专属字段）

同一 `runtime_generation` 内偏移由启动期 `PlanLayout` 冻结（`slot_bytes` 按 128B 对齐）：
- `req_slots: [u32; max_batch]`（当前参与请求槽位）
- `req_generations: [u32; max_batch]`（ABA 防护世代）
- `q_lens: [u32; max_batch]`（本步每个请求计算 token 数：Decode 为 1，Prefill 为 chunk 长度）
- `seq_lens: [u32; max_batch]`（包含本步之后各请求的逻辑总长度）
- `token_ids: [u32; max_tokens]`（本步输入 token ID：Prefill 填 chunk token，Decode 填上步生成 token）
- `page_delta_req_slots / page_delta_logical_pages / page_delta_physical_pages: [u32; max_page_updates]`（增量页表分配）
- `state_op_codes / state_op_slots / state_op_args: [u32; max_state_ops]`（通用状态操作，预留给未来 GDN Checkpoint Save/Restore 或重置）

**可选扩展槽位**：`PlanLayout.extensions` 保留编译期注册的 `ExtensionFieldSpec`（含声明 producer/consumer）。默认全空；若未来升级或实测特定后端极小 batch 确实需要 Rust 直接透传派生数组，仅由该 Adapter 声明开启对应扩展字段，绝不污染通用核心 ABI。

#### 零拷贝实现路径

Python 在启动期分配一块 `K * slot_bytes`（`K = 4`）的 Pinned Host `torch.uint8` Tensor，将 `data_ptr()` 与 `slot_bytes` 传入 `finfer-py`；Rust 通过编译期计算好偏移的 `Field<T>` 句柄直接原地写字节；Python 侧用启动期预切分好的 `torch.Tensor` 视图（按固定字节偏移 view 到同一 pinned buffer）直接读取或单次异步拷贝上卡，零 `PyDict`、零临时对象分配。

---

### 6.4 Python 薄 Adapter 接口（现成后端即插即用）

1. **`AttentionAdapter`**：
   ```python
   class AttentionAdapter(Protocol):
       def prepare(self, plan_view: PlanView, page_table_gpu: torch.Tensor) -> None: ...
       def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   kv_cache: torch.Tensor, layer_idx: int, out: torch.Tensor) -> None: ...
   ```
   - **`FlashInferAttentionAdapter`**：对接 **`flashinfer-python==0.7.7`**。初始化时创建预分配缓冲模式的 `BatchPrefillWithPagedKVCacheWrapper` 与 `BatchDecodeWithPagedKVCacheWrapper`（支持 `use_cuda_graph=True` 及静态 `float_workspace_buffer` / `paged_kv_*_buffer` 消除每步 `cudaMalloc`，并可透传 `batch_invariant=True` 验证批无关确定性）。`prepare()` 直接读取 Pinned Host `plan_view.seq_lens` 与 `plan_view.q_lens` 在 CPU 侧算得轻量 `[batch+1]` `kv_indptr`/`qo_indptr`/`kv_last_page_len`（微秒级、**零 GPU→CPU 同步**），并由 GPU `page_table_gpu` 收集 `kv_indices` 后调用 `wrapper.plan()`。
   - **`TorchRefAttentionAdapter`**：纯 PyTorch 参考实现，作为精度 Oracle 与新模型/新算子兜底。
2. **`KVStoreAdapter`**：
   - `apply_page_deltas(plan_view, page_table_gpu)`：仅当 `plan_view.num_page_updates > 0` 时，按增量 delta 更新 GPU 常驻 `page_table_gpu`。
   - `append_kv(k, v, plan_view, page_table_gpu, kv_cache, layer_idx)`：直接封装 **`flashinfer.rope`**（如 `apply_rope` / `apply_rope_with_cos_sin_cache_inplace`）与 **`flashinfer.page.append_paged_kv_cache`**。
3. **`NormAdapter`、`LinearAdapter` & `SamplerAdapter`**：
   - `NormAdapter` 封装 **`flashinfer.norm.rmsnorm`**（同时服务隐藏层 RMSNorm 与 Qwen3 `q_norm`/`k_norm`）及 **`fused_add_rmsnorm`**；
   - `LinearAdapter` 封装 PyTorch/cuBLAS 线性层（可被 `ParallelStrategy.wrap_linear()` 无感替换）；
   - `SamplerAdapter` 封装 **`flashinfer.sampling`**（无排序 Top-K / Top-P / Min-P CUDA 原语）与 Greedy/确定性种子采样（直接写回输出缓冲区供 `complete_step()` 读取）。

---

### 6.5 启动期薄装配与校验（`EngineBuilder.build()`）

`EngineBuilder` 不做重型图编译或复杂 IR 重写，启动期只执行四项明确职责：
1. **能力与契约校验**：核对模型参数（`head_dim`、层数、dtype）、`StateSpec` 与后端 `page_size` 兼容性、4060 显存容量上限（`≤ 4.5 GB` 缓存/工作区）、以及 `ParallelStrategy.export_sync_rule()` 的静态通信顺序一致性。
2. **冻结 `PlanLayout` 与 `RuntimeConfig`**：计算并校验 `CoreOffsets` 与可选扩展偏移（128B 对齐），生成 `RuntimeConfig` 一次传入 Rust 初始化控制面。
3. **静态资源预分配**：分配 Pinned Host `PlanRing`（`K=4`）、GPU `kv_cache`、GPU `page_table_gpu` 以及 Adapter 所需静态工作区缓冲（运行期不再动态扩容）。
4. **模型权重加载与策略组装**：通过 `safetensors` 加载权重并调用 `ParallelStrategy.shard_weight()` 切分，完成模型层与各薄 Adapter 的绑定。

---

## 7. 验收门禁（M1–M5）

| 里程碑 | 自动化验收标准 |
|---|---|
| **M1** | `cargo test --workspace --offline` 与 `cargo clippy --workspace --all-targets -- -D warnings` 全部通过；`finfer-control` `proptest` DST（1000+ 随机到达/取消/抢占序列）零非法 FSM 转移、零资源泄漏、零槽位 ABA 错误；`finfer-sim` 通过 NVIDIA AISim Replay + `StepPerfModel` + FInfer `Scheduler`/`CacheManager` 离线闭环测试（输出 `ReplayReport` TTFT/TPOT 且 `leaked_pages == 0`） |
| **M2** | `proptest` DST 与 `finfer-sim`（AISim Replay）验证 `qwen3.5-0.8B` 3 状态配置（`AppendOnly` + `Recurrent` + `SlidingWindow`）：1）任一状态不足时原子拒绝、零配额泄漏；2）KV=8192 而 GDN=6144 时 `RestorePlan` 返回 `resume_position=6144`；3）`rg` 检查 `crates/finfer-core` 与 `crates/finfer-control` 零模型名硬编码 |
| **M3** | `PlanHeader` 编译期 64B 大小/对齐断言通过；Rust 写入 Pinned `PlanRing` 与 Python Zero-Copy 视图读出字节 100% 一致；`ldd` 验证 `finfer_py*.so` 零 `libtorch` 依赖；热路径无 `PyDict` |
| **M4** | `FlashInferAttentionAdapter` 与 `TorchRefAttentionAdapter` 在 Prefill/Decode 随机变长批下输出对齐（BF16 cosine similarity $\ge 0.999$）；`KVStoreAdapter` 增量页表更新单测全过；连续 100 步 Decode 期间显存分配增量为 0 |
| **M5** | `EngineBuilder(model=Qwen3(...), parallel=SingleGPU(), attention=FlashInfer()).build()` 在 RTX 4060 上端到端跑通 `/home/lzy/models/Qwen3-0.6B`：支持连续批处理、Chunked Prefill、Radix 前缀命中及请求取消；Greedy 解码与 HuggingFace 参考在短/长 prompt 及多轮共享前缀下 **首 64 个输出 token 100% 一致** |

---

## 8. 留给实现者决定的事项（Left to the Builder）

1. Rust Crate 内部子文件拆分与私有辅助结构体命名。
2. `KVStoreAdapter` 内部使用向量化 PyTorch 索引还是轻量 Triton kernel（只要通过 M4 数值与零显存增长测试）。
3. 演示脚本与性能对比脚本的 CLI 参数及日志输出格式。
4. `FsmError`、`CacheError`、`BuildError` 的人类可读错误提示文本。
