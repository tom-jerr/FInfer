# FInfer Qwen4-35B-A3B-FP8 runtime plan (2x RTX 4090)

Status: **M1 + M2 complete**. M1 validated the real 33-shard checkpoint; M2 implements GDN
layer 0 in CUDA and matches a PyTorch reference (T=1 exact, T=512 max abs 0.0078 < 2e-2).
M3+ are not implemented yet. This document fixes the architecture, kernel
strategy, profiling method, and acceptance gates so the runtime work does not drift.

## 1. Current state

`finfer-qwen4-inspect` (`apps/finfer_qwen4_inspect.cpp`) opens all 33 safetensors shards,
parses `config.json`, validates every required tensor/dtype/shape for the 40-layer graph and
the 128-shard PLE table, and produces the TP/EP memory plan:

```
shards=33 tensors=64361 valid=yes
Config: layers=40 (30 GDN / 10 sparse-attn) hidden=2048 experts=256 top8 moe_inter=512
        heads=16/2 head_dim=256; GDN K/V heads=16/32 dim=128; HC=4x256; ngram=3 split=128
Bytes: total=56.03 GiB dense=6.09 expert=30.01 ngram(host)=19.07 mtp=0.85 GiB
Plan TP2+EP2 per rank: dense=3.05 expert=15.00 HBM=18.05 GiB | host ngram=9.54 GiB
```

vLLM reports 18.15 GiB/rank (weights + non-torch) and a 56.03 GiB checkpoint; the 0.10 GiB
delta is vLLM's non-torch allocations. `tests/test_qwen4_checkpoint.cpp` pins these numbers.
The pinned-host PLE table is exactly `128 * 1,250,028 * 128 = 20,480,458,752` bytes (19.07 GiB).

## 2. Runtime architecture

```
finfer-serve (Head: HTTP/SSE, tokenizer, scheduler, prefix-cache metadata)
        │  UDS handshake + SHM SPSC rings (existing src/runtime/shm_ipc.*)
        ├── Worker GPU0: Qwen4ModelRunner(rank=0, TP2/EP2) ── custom allreduce ──┐
        └── Worker GPU1: Qwen4ModelRunner(rank=1, TP2/EP2) ── custom allreduce ──┘
```

- One OS process per GPU (AGENTS §3). Each worker owns a `CudaContext`, its TP/EP weight
  shard, its KV/state pools, and a pinned-host `Qwen4Comm` for the 2-rank TP group; NCCL is
  not used for small decode.
- Control (prefill/decode commands, slot table, page table) goes through the existing bounded
  SPSC rings; the hot path never polls files.
- Decode is one CUDA graph per captured batch size. For **small decode (B<=8)** the TP
  boundary uses a custom 2-rank allreduce (pinned-host staging + a small kernel), not NCCL:
  the measured NCCL eager alpha is 41 us/collective (80/step = 3.3 ms) and even graph-captured
  NCCL is 9.2 us, which is too much for a 4.5 ms step. NCCL is reserved for prefill/large
  batches; every GDN/DSA/MoE local kernel is independent per rank.
- DBO: two microbatches on two streams; the custom allreduce of microbatch A overlaps
  microbatch B's GEMMs. Qwen4's PLE/QSA make vLLM reject DBO, so this is a FInfer-only
  optimization and must be numerically validated per op.


## 2b. Storage: 4 KiB KV pages and aligned checkpoint

The KV cache must be able to spill to SSD without changing the attention kernels. The unit is
always a **4096-byte page**, and every weight/KV buffer and file offset is 4 KiB-aligned.

**KV page layout (BF16, TP2):** local rank has 1 KV head, head_dim 256, K+V = 1024 B/token/layer.
A 4 KiB page holds **4 tokens of one full-attention layer**:

```
KvPage[4096] = token0: K[256] BF16 (512 B) + V[256] BF16 (512 B)
               token1: K[256] + V[256]
               token2: K[256] + V[256]
               token3: K[256] + V[256]
```

- 10 full-attention layers, so one 4-token context block is 10 pages (40 KiB).
- 4K context = 10,240 pages (40 MiB) per sequence; 32K = 81,920 pages (320 MiB) per sequence.
- FP8 KV later: 8 tokens/page, same 4 KiB page size.
- GDN recurrent state is not a KV page: 16 local V heads x 128 x 128 x FP32 = 1 MiB/layer/seq.
  If checkpointed to SSD, it uses 256 consecutive 4 KiB pages per layer.

**Page table (persisted, 4 KiB-aligned):**

```
KvStoreHeader (4096 B): magic "FQ4KVP1", version, page_bytes=4096,
                        tokens_per_page=4, num_layers=10, num_pages, table_offset
KvPageEntry (64 B):     seq_id u64, layer u32, token_start u32,
                        ssd_slot u64, flags u32 (valid/dirty/evicted), crc32c u32
```

The header and table are written in 4 KiB units; `ssd_slot * 4096` is the data offset. The data
file is a fixed-size array of 4 KiB slots. `O_DIRECT` reads/writes require the file, length and
host buffer all 4 KiB-aligned; the store uses `posix_memalign(4096)` / `cudaHostAlloc` staging.

**Checkpoint alignment:** `finfer-qwen4-pack` copies the 33 safetensors into a packed file with
every tensor offset 4 KiB-aligned and a JSON/binary manifest. The runtime uses
`CudaBuffer::alloc_aligned(bytes, 4096)` for every weight, expert and KV buffer. The original
safetensors remain readable for inspection, but the production/GDS path uses the aligned pack.

**IO path:** `liburing 2.5` is installed and verified in this container: `io_uring_queue_init(64)`
returns 0 and a 4 KiB `O_DIRECT` write/read completes with `res=4096`. `SsdKvStore` uses one
io_uring ring at QD64 with `io_uring_prep_read/write` on `O_DIRECT` fds; consecutive `ssd_slot`
runs are coalesced into one request (up to 1 MiB) while keeping 4 KiB page semantics.
Double-buffered pinned staging feeds a dedicated IO stream; `cudaMemcpyAsync` publishes pages to
the 4 KiB-aligned HBM page pool. `pread`/`pwrite` is only a fallback when `io_uring_queue_init`
fails (container seccomp/ENOSYS), and the backend is reported in metrics. `cuFileRead`/GDS is
optional behind the same interface, disabled when the filesystem does not support it.

**Hot/cold policy:** an active decode sequence's pages stay in HBM; SSD is for capacity and
cold-sequence eviction, never on the active decode critical path. Admission counts HBM pages
and evicts LRU cold sequence pages; resuming a sequence prefetches its pages one attention
layer ahead on the IO stream. The DSA decode kernel reads only HBM pages.

**Kernel layout for 128 SMs:** local 8 Q heads x head_dim 256, 1 KV head, 4 tokens/page.
The decode kernel uses 8 Q heads x 16 KV splits = 128 CTAs (one per SM), each CTA stages a
4 KiB page (4 tokens) in SMEM, runs online softmax, then combines splits. Prefill tiles 4 KiB
pages and 128x128 QK tiles. A page is never loaded per token; one 4 KiB page serves four
tokens. The last page of a sequence carries a valid-token count.

**Gates:** 100% of weight/KV buffers and pack/page-table offsets are 4 KiB-aligned; `io_uring`
is active (queue_init 0, not the pread fallback) and O_DIRECT 4 KiB write/read round-trips
byte-exact; coalesced 64-page reads are at least 2x the per-page loop; nsys shows SSD reads on
the IO stream overlapping compute and no active-decode SSD read; 4K/32K token parity is
unchanged with the paged cache.

## 3. Kernel strategy (existing backend first, custom only when it is the bottleneck)

Profiling rule: every kernel must be measured with `nsys`/`ncu` against the OPT-08 roofline
before a rewrite. `xprobe 0.7.3` is installed (`xprobe doctor` passes the CUDA checks), but
this container blocks live attach: `ptrace_scope=1`, no `CAP_SYS_PTRACE`, and
`xprobe measure --pid` fails with `PERMISSION_DENIED: ptrace seize failed: EPERM`. The
equivalent gates therefore use `nsys`/`ncu`; re-run xprobe when the container grants
CAP_SYS_PTRACE or `ptrace_scope=0`:

```bash
# whole-step timeline + kernel table (replaces xprobe's timeline view)
nsys profile --trace=cuda,nvcc,nvtx,osrt -o /tmp/qwen4_step --force-overwrite true \
  ./build/finfer-qwen4-worker --model-dir ... --decode-bench 64
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum /tmp/qwen4_step.nsys-rep

# one kernel against the roofline (replaces xprobe's counter view)
ncu --set full --kernel-name regex:qwen4_moe --launch-count 1 \
  ./build/finfer-qwen4-worker --model-dir ... --decode-bench 1
```

If `xprobe` becomes available, feed it the same worker binary and compare its counters to
`ncu`; the acceptance numbers below are the source of truth either way.

| Component | Shape / traffic | Strategy | Gate |
|---|---|---|---|
| Dense BF16 GEMM | [T,2048] x [2048,{512,4096,8192}] | cuBLASLt (existing `gemm_bf16_tn_lt`), custom uint4 GEMV for M<=4 | >=90% of 154 TF (large), >=900 GB/s at M=1 |
| GDN decode | 16 K / 32 V heads, dim 128, state 2 MiB/layer/seq | adapted Split-V SMEM kernel (done in M2) | T=1: 9.9 us (nsys) |
| GDN prefill | T up to chunk, 30 layers | M2 loop kernel is 1.894 ms at T=512 (83.8% of GPU time, 1 warp/SM); replace with FLA chunkwise WY (`k_gdn_chunk_*`) adapted dims | >=50% MFU at T=2048 |
| DSA prefill/decode | 8 local Q / 1 KV / head_dim 256, 4 KiB pages (4 tokens) | page-aware split-KV decode (8 Q x 16 splits = 128 CTAs), tiled prefill; dense for ctx<=2048, indexer beyond | attention <=15% of step at 2K; indexer <1 ms at 32K; no SSD read on active decode |
| MoE routed | 256 experts, top8, FP8 block128, inter 512 | CUTLASS 4.6 grouped GEMM (`/opt/pytorch/third_party/cutlass/include`) with blockwise scales; alignment/permute kernel; shared expert fused | >=80% of 918 GB/s weight stream at B<=8; >=40% MFU at prefill |
| HC | block_inject [4,8192], down/up [256,8192]/[8192,256], norm [8192] | one fused kernel per HC block (rmsnorm + lowrank mix + gate) | <=0.1 ms/layer at B=8 |
| PLE | 16 n-gram rows x 128 B = 2 KiB/token, host table 19.07 GiB | UVA pinned-host lookup kernel on side stream; TP reduce-scatter 4 KiB/token | fully hidden under preceding GDN compute (OPT-08: >82%) |
| LM head | [B,2048] x [124160,2048] per TP rank | uint4 GEMV for B=1, cuBLASLt for B>4 | >=900 GB/s at B=1 |
| Custom allreduce | 40 attn AR + 40 MoE combine per step | pinned-host 4 KiB kernel, no NCCL; capture in graph | alpha <10 us; B1 step <=4.46 ms |
| KV SSD pages | 4 KiB = 4 tokens/layer; 40 KiB/4-token block | O_DIRECT 4 KiB pages, coalesced pread pool, LRU evict/prefetch | 100% 4 KiB aligned; coalesced >=2x; no active-decode SSD read |
| DBO | split decode batch | 2 streams + custom allreduce pipelining | B8 step <=9.18 ms, token parity vs non-DBO |

## 4. Milestones and gates

- **M1 (done)** Checkpoint/config/placement validation; byte/rank plan matches vLLM.
- **M2 (done)** `tests/test_qwen4_gdn.cu` + `scripts/qwen4_gdn_ref.py`: GDN layer 0 with the
  real weights, 16 K heads / 32 V heads (`h_v -> h_k = h_v / 2`), causal conv + SiLU, sigmoid
  gating, FP32 delta-rule state, RMSNormGated + sigmoid output gate, out_proj. Gate: T=1
  max abs 0.00000, T=512 max abs 0.00781 (<2e-2).
- **M3** Full 40-layer forward for one token on TP2/EP2, dense DSA path (ctx<=2048), dense-all
  expert path first (correctness scaffold), logits compared to vLLM `/v1/completions` with
  `logprobs=20`. Gate: next-token argmax identical on 16/16 prompts.
- **M4** Greedy 64-token parity vs vLLM on the fixed 16-prompt set. Gate: 16/16 exact.
- **M5** 4 KiB HBM KV page pool, SSD page store + persisted page table + LRU/prefetch;
  replace dense-all experts with grouped FP8 GEMM; re-run M4; `finfer-serve` HTTP/SSE.
- **M6** CUDA graph + custom allreduce + DBO; profile against the OPT-08 table; publish B1/B8/32K
  numbers and storage metrics (HBM hit rate, coalesced IO bandwidth, active-decode SSD reads).
  Gate: token parity preserved and >=90% of the L2 operator-flow ceiling.


## 5. Numerical-parity risks

- vLLM's Qwen4 path uses Triton/FLA GDN and DSA kernels plus custom FP8 GEMM; bitwise parity
  is not achievable. Token parity relies on greedy logits staying on the same side of ties.
  M3 must dump per-layer hidden states from vLLM (Python hook) and compare, not only logits.
- FP8 block-128 scaling order (per 128x128 block, scale applied before/after accumulation)
  must match vLLM's `cutlass_scaled_mm`; validate on one expert GEMM against vLLM's op.
- TP sharding rules must match vLLM's column/row-parallel layout; M1 only validates global
  shapes. Add a per-tensor placement table before M3.
- mRoPE sections [11,11,10], partial rotary 0.25, sigmoid output gate, and HC mixing order
  are all parity-sensitive; port them from `vllm/models/qwen4_exp/nvidia/`.
- PLE table lookup uses FP8 rows and a TP reduce; the exact zero-fill/reduce order must match.

## 6. Immediate next actions

1. `finfer-qwen4-pack` + `CudaBuffer::alloc_aligned(..., 4096)`; validate every weight/KV/page-table offset is 4 KiB-aligned.
2. Add `Qwen4Placement` (row/col spans, packed QKV, EP ranges), `Qwen4RankWeights`, and `Qwen4Comm`.
3. Port/validate HC, page-aware DSA, dense-all MoE and PLE layer-by-layer, then wire the 40-layer
   runner and compare logits with vLLM. The detailed task order is in
   `docs/plans/2026-12-08-qwen4-runtime-m3-m6.md`.
