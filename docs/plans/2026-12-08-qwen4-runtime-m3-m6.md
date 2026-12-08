# FInfer Qwen4 Runtime M3–M6 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete the native C++/CUDA Qwen4-35B-A3B-FP8 runtime on 2×RTX 4090: TP2 dense + EP2 routed MoE, dense-DSA/dense-all-expert correctness path, token-for-token parity with vLLM, then the FP8 grouped-MoE + custom-allreduce + CUDA-graph + DBO performance path and HTTP/SSE serving.

**Architecture:** One `Qwen4RankRunner` per GPU (rank 0/1). Dense attention/GDN projections are TP2-sharded; routed experts are EP2 (rank 0 owns experts 0–127, rank 1 owns 128–255); HyperConnection, embeddings, LM head, router and shared expert are replicated for M3 (fits in 19.3 GiB/rank, avoids unnecessary collectives). TP boundaries use a custom `Qwen4Comm` allreduce, never NCCL for small decode. KV and checkpoint storage are built on **4 KiB pages**: BF16 TP2 KV holds 4 tokens/layer per 4096-byte page, every weight/KV buffer and file offset is 4 KiB-aligned, and the KV page pool can spill cold sequences to an O_DIRECT SSD store while active decode stays in HBM. M3/M4 use dense causal DSA (exact for ctx ≤ 2048) and dense-all-expert MoE; M5 replaces the latter with CUTLASS FP8 blockwise grouped GEMM; M6 adds a pinned-host allreduce kernel, CUDA-graph capture and dual-batch overlap. Reference dumps come from the real checkpoint and vLLM `0.1.dev26393` (TP2+EP2, `safe` profile).

**Tech Stack:** C++20, CUDA 13 (`nvcc -O3 --use_fast_math`), cuBLASLt, CUTLASS 4.6 headers (`/opt/pytorch/third_party/cutlass/include`), **liburing 2.5** (`io_uring` QD64 + O_DIRECT 4 KiB pages), existing `finfer::cuda::CudaContext`, `SafetensorsFile`, `Qwen4Checkpoint`, `scripts/vllm_py.sh`, `nsys`/`ncu` (xprobe attach is blocked by the container).

**Spec:** `docs/qwen4_runtime_plan.md`; vLLM Qwen4 source at `/root/damodel-tmp/vllm_qwen4_rootfs/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/` (`model.py`, `hyperconnection.py`, `qsa.py`, `mega_moe.py`, `ple_layer.py`) and `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`.

## Global Constraints

- Hardware: 2× RTX 4090 24 GiB, sm89, PCIe 4.0 x16, no P2P, 918 GB/s measured HBM, CUDA 13.0.
- Parallelism: TP2 for dense attention/GDN; EP2 contiguous routed experts; PP not used in this plan.
- Memory: TP2 all-dense plan is 18.05 GiB/rank. M3 replicates HC (0.64 GiB), embed + lm_head (1.89 GiB), router/shared expert; target ≤ 21.0 GiB/rank before KV/state.
- Small decode (`B <= 8`) must not use NCCL. All TP reductions go through `Qwen4Comm`; NCCL is not linked into the runtime.
- DSA: ctx ≤ 2048 uses dense causal attention (the 2048 sparse budget selects every token); ctx > 2048 is out of scope until Task 13b.
- KV storage: 4096-byte pages; BF16 TP2 page = K[4][256]+V[4][256] = 4 tokens of one layer. Every weight buffer, KV page, pack tensor offset, and page-table header/file is 4 KiB-aligned; page-table entries are 64 B inside a 4 KiB-aligned table. O_DIRECT uses 4 KiB file offset/length/host buffers; pages are coalesced into larger requests. Active decode pages stay in HBM; SSD is capacity/eviction only.
- Storage IO backend: **liburing 2.5**, one io_uring ring at QD64 with O_DIRECT; `pread`/`pwrite` is only a fallback when `io_uring_queue_init` fails (container seccomp/ENOSYS), and the active backend must be reported. Link `uring` in CMake.
- MoE: Task 7–10 use the dense-all-expert correctness path; Task 11–12 switch to FP8 block-128 grouped GEMM.
- Numerical gates: layer parity max abs < 2e-2 vs PyTorch; M3 logits argmax 16/16 vs vLLM top-20; M4 greedy 64-token exact 16/16.
- Performance gates (OPT-08): decode B1 step ≤ 4.46 ms, B8 step ≤ 9.18 ms; report L2 operator-flow ratios (B1 3.43 ms, B8 8.35 ms).
- Production code is C++/CUDA only. Python lives under `scripts/` for reference dumps only.
- Build from `build/` with `cmake -B build -G Ninja -DFINFER_ENABLE_CUDA=ON`. `clang++` is absent; g++ 13.3 is the configured host compiler. The two pre-existing failing tests (`test_cuda_hal_and_safetensors`, `test_qwen35_08b_cuda`, hardcoded `/home/lzy/...`) are out of scope; new tests must pass.
- Profiling: `xprobe 0.7.3` cannot attach (`ptrace_scope=1`, no CAP_SYS_PTRACE). Use `nsys profile --trace=cuda` + `nsys stats`, and `ncu` for single kernels.
- Do not change the OPT-08 simulator or the vLLM A/B artifacts; this plan adds a separate runtime.

## Review Focus

- **TP-boundary numerical drift / stale partials:** a wrong row/column slice or an allreduce that returns before both ranks write produces plausible but wrong logits; per-layer parity and M3/M4 gates must catch it (Tasks 2, 4, 10, 12).
- **Custom allreduce barrier deadlock or stale buffer:** one rank calls with the wrong stream or misses a call; the 100-iteration two-rank test and the decode token parity must catch it (Tasks 4, 14).
- **KV-cache position / mRoPE:** a wrong position or rotation corrupts every token after the first; DSA T=8 parity and 64-token greedy parity pin it (Tasks 6, 10).
- **PLE host-table shard zero-fill/OOB:** ids in the other TP shard must read zeros and be reduced, not read out of bounds; both-shard PLE parity pins it (Task 8).
- **Server disconnect/backpressure:** a closed client must reclaim the slot and not spin the epoll loop; the concurrent streaming/disconnect test pins it (Task 16).
- **4 KiB alignment / O_DIRECT / io_uring:** a misaligned pack offset, page-table header/file, device buffer or host staging buffer makes O_DIRECT fail (EINVAL) or silently uses buffered IO; an io_uring setup failure silently falls back to pread. The alignment, O_DIRECT round-trip and `backend()==IoUring` tests pin it (Tasks 3b, 10b).
- **Eviction/prefetch race:** evicting a page still read by attention, or publishing a prefetched page after its layer starts, yields stale/zero KV; the evict/reload concurrent test plus token parity pin it (Task 10c).

---

## Task 0: Preflight (commit the M1/M2 baseline)

**Files:**
- No code changes.

- [ ] **Step 0: Install and probe liburing**

Run: `apt-get install -y liburing-dev` and a 4 KiB `O_DIRECT` probe:
`io_uring_queue_init(64) == 0`, one `io_uring_prep_write` and one `io_uring_prep_read` of 4096 bytes, both `res == 4096`.
Expected: PASS. If `io_uring_queue_init` fails with EPERM/ENOSYS, stop and report the container restriction before starting Task 1.

- [ ] **Step 1: Confirm the dirty baseline**

Run: `git status --porcelain`
Expected: modified `CMakeLists.txt`, `OPTIMIZATION_LOG.md`, simulator files; untracked M1/M2 files (`include/finfer/models/qwen4_checkpoint.hpp`, `src/models/qwen4_checkpoint.cpp`, `apps/finfer_qwen4_inspect.cpp`, `tests/test_qwen4_checkpoint.cpp`, `tests/test_qwen4_gdn.cu`, `scripts/qwen4_gdn_ref.py`, `docs/qwen4_runtime_plan.md`, …). Do not commit `.agents/` or `skills-lock.json`.

- [ ] **Step 2: Commit or stash the M1/M2 work before Task 1**

Run: `git add <M1/M2 files> && git commit -m "feat(qwen4): checkpoint loader and GDN layer-0 parity"`
Expected: `git status --porcelain` has no M1/M2 tracked changes; untracked harness artifacts remain.

- [ ] **Step 3: Record the baseline tests**

Run: `ctest --test-dir build --output-on-failure`
Expected: `test_qwen4_checkpoint` and `test_qwen4_gdn` pass; the two pre-existing CUDA tests fail only on the absent `/home/lzy/...` weights.

---

## Task 1: Make the GDN layer reusable

**Files:**
- Create: `include/finfer/models/qwen4_gdn.hpp`, `src/models/qwen4/qwen4_gdn.cu`
- Modify: `tests/test_qwen4_gdn.cu`, `CMakeLists.txt`
- Test: `tests/test_qwen4_gdn.cu` (existing parity test)

**Interfaces:**
- Consumes: `finfer::cuda::CudaContext`, `CudaBuffer`, checkpoint tensor loading from `test_qwen4_gdn.cu`.
- Produces:
  ```cpp
  struct GdnDims { int hk; int hv; int d; int qkv_dim; int z_dim; };
  struct GdnLayerWeights {
    CudaBuffer in_qkv, in_z, in_a, in_b, conv_w, a_log, dt_bias, norm_w, out_proj;
  };
  Status qwen4_gdn_forward(const GdnLayerWeights& w, const GdnDims& dims,
                           const __nv_bfloat16* x, __nv_bfloat16* out,
                           int T, float* state, cudaStream_t stream);
  ```
  `state` is `[hv, d, d]` FP32, slot-local; the function owns projections, conv+SiLU, delta rule, RMSNormGated+sigmoid, out_proj.

- [ ] **Step 1: Run the existing parity test as the refactor guard**

Run: `./build/test_qwen4_gdn`
Expected: T=1 max 0.00000, T=512 max 0.00781, PASS.

- [ ] **Step 2: Move the kernels and host orchestration behind `qwen4_gdn_forward`**

Move `k_conv1d_silu`, `k_gdn_recurrent`, `k_rmsnorm_gate` and the projection/GEMM orchestration from `tests/test_qwen4_gdn.cu` into `src/models/qwen4/qwen4_gdn.cu`. Parameterize the constants `kHk/kHv/kD/kQkv/kZ` through `GdnDims`; the T=1/T=512 test keeps the 16/32/128 values.

- [ ] **Step 3: Rebuild and rerun the parity test**

Run: `cmake --build build -j && ./build/test_qwen4_gdn`
Expected: PASS with the same max-abs numbers.

- [ ] **Step 4: Commit**

```bash
git add include/finfer/models/qwen4_gdn.hpp src/models/qwen4/qwen4_gdn.cu tests/test_qwen4_gdn.cu CMakeLists.txt
git commit -m "refactor(qwen4): expose reusable GDN layer kernel"
```

---

## Task 2: TP/EP tensor placement

**Files:**
- Create: `include/finfer/models/qwen4_placement.hpp`, `src/models/qwen4/qwen4_placement.cpp`
- Test: `tests/test_qwen4_placement.cpp`

**Interfaces:**
- Consumes: `Qwen4Config` from `qwen4_checkpoint.hpp`.
- Produces:
  ```cpp
  struct Span { uint64_t begin = 0, end = 0; };
  struct TensorSlice {
    std::vector<Span> rows;       // packed QKV/GDN conv has 3 spans; ordinary 0/1
    Span cols;                    // {0,0} = all columns
    bool replicated = false;
    bool allreduce_after = false; // row-parallel linear: reduce partial [T, N]
  };
  class Qwen4Placement {
   public:
    static Result<Qwen4Placement> build(const Qwen4Config& cfg, uint32_t tp, uint32_t ep);
    TensorSlice slice(const std::string& tensor_name, uint32_t rank) const;
    bool is_local_expert(uint32_t rank, uint32_t expert) const;
    uint32_t local_expert_begin(uint32_t rank) const;
    uint32_t local_expert_end(uint32_t rank) const;
  };
  ```
  Rules: ColumnParallelLinear splits output rows; RowParallelLinear splits input columns and sets `allreduce_after`; QKV splits heads; GDN packed qkv splits q/k/v heads and repacks per rank; `mlp.experts.*` uses contiguous EP ranges; HC, embed_tokens, lm_head, router, shared expert are replicated in M3.

- [ ] **Step 1: Write the failing placement test**

Assert: TP2 rank0 `q_proj.weight` = rows `[0,4096)`; `o_proj.weight` = cols `[0,2048)` with `allreduce_after`; GDN `in_proj_qkv.weight` = three row spans `{[0,1024), [2048,3072), [4096,6144)}` (q/k/v heads 0..7/0..7/0..15); rank0 experts 0–127, rank1 128–255; `embed_tokens.weight` replicated; `linear_attn.conv1d.weight` channels use the same three spans.

- [ ] **Step 2: Run it to verify it fails**

Run: `./build/test_qwen4_placement`
Expected: build/link failure or assertion on missing `Qwen4Placement`.

- [ ] **Step 3: Implement `Qwen4Placement::build/slice`**

Use name-pattern matching (`.self_attn.q_proj`, `.self_attn.o_proj`, `.linear_attn.in_proj_*`, `.linear_attn.out_proj`, `.mlp.experts.`, `.attn_hyper_connection.`, `embed_tokens`, `lm_head`, …). The per-layer type comes from `cfg.layer_types`.

- [ ] **Step 4: Run the test to verify it passes**

Run: `./build/test_qwen4_placement`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add include/finfer/models/qwen4_placement.hpp src/models/qwen4/qwen4_placement.cpp tests/test_qwen4_placement.cpp CMakeLists.txt
git commit -m "feat(qwen4): TP/EP tensor placement"
```

---

## Task 3: Rank weight loader

**Files:**
- Create: `include/finfer/models/qwen4_weights.hpp`, `src/models/qwen4/qwen4_weights.cpp`
- Test: `tests/test_qwen4_weights.cu`
- Script: `scripts/qwen4_dump_slice.py` (dumps one sliced tensor as raw BF16)

**Interfaces:**
- Consumes: `Qwen4Checkpoint`, `Qwen4Placement`, `CudaBuffer`.
- Produces:
  ```cpp
  struct Qwen4RankWeights {
    static Result<std::unique_ptr<Qwen4RankWeights>> load(
        const Qwen4Checkpoint& ckpt, const Qwen4Placement& placement,
        uint32_t rank, int device_id);
    const CudaBuffer& tensor(const std::string& name) const;
    const GdnLayerWeights& gdn(uint32_t layer) const;  // Task 1 type
  };
  ```
  Device buffers hold the local slice (row/col contiguous). Replicated tensors are loaded in full. Expert tensors are loaded only for `rank`'s contiguous expert range.

- [ ] **Step 1: Write the failing loader test**

`scripts/qwen4_dump_slice.py --name model.language_model.layers.0.self_attn.q_proj.weight --rank 1 --tp 2` writes `slice.bin` (BF16, 4096×2048) plus `meta.json`. The test loads rank1 weights, copies `q_proj` back, and asserts max abs = 0 against `slice.bin`; same for `o_proj` column slice and expert 128 gate_proj.

- [ ] **Step 2: Run it to verify it fails**

Run: `python3 scripts/qwen4_dump_slice.py ... && ./build/test_qwen4_weights`
Expected: FAIL (missing loader).

- [ ] **Step 3: Implement the loader**

Use `cudaMemcpy2DAsync` for column slices with a host staging buffer; contiguous row slices use `cudaMemcpyAsync`. Preserve the checkpoint's BF16/FP8/F32 dtype; no dequantization here.

- [ ] **Step 4: Run the test to verify it passes**

Run: `./build/test_qwen4_weights`
Expected: PASS (max abs 0 for all three slices).

- [ ] **Step 5: Commit**

```bash
git add include/finfer/models/qwen4_weights.hpp src/models/qwen4/qwen4_weights.cpp tests/test_qwen4_weights.cu scripts/qwen4_dump_slice.py CMakeLists.txt
git commit -m "feat(qwen4): rank-local sliced weight loader"
```

---


## Task 3b: 4 KiB-aligned buffers + aligned checkpoint pack

**Review:** per-task — persisted format

**Files:**
- Modify: `include/finfer/hal/cuda_backend.hpp`, `src/hal/cuda/cuda_backend.cu`, `src/models/qwen4/qwen4_weights.cpp`
- Create: `apps/finfer_qwen4_pack.cpp`, `tests/test_qwen4_align.cpp`
- Test: `tests/test_qwen4_align.cpp`

**Interfaces:**
- Produces:
  ```cpp
  // In CudaBuffer:
  static Result<CudaBuffer> alloc_aligned(size_t nbytes, size_t alignment);
  ```
  `alloc_aligned` over-allocates, rounds the pointer up to `alignment`, keeps the raw pointer for `cudaFree`, and reports `bytes = nbytes`; `ptr % alignment == 0` is guaranteed.
  `finfer-qwen4-pack --in <model_dir> --out <dir> --align 4096 [--dry-run]` writes `qwen4_aligned.bin` plus `manifest.json`; every tensor `offset` is a multiple of 4096, and `bytes` is the exact tensor byte size.

- [ ] **Step 1: Write the failing alignment/pack test**

Assert 100 `CudaBuffer::alloc_aligned(4096, 4096)` pointers are 4 KiB-aligned; run `finfer-qwen4-pack --dry-run` on the real checkpoint and assert every manifest offset `% 4096 == 0`; write and read one 4096-byte page with `O_DIRECT` from `/tmp/qwen4_align.bin` using a `posix_memalign(4096)` buffer and assert byte equality.

- [ ] **Step 2: Run it to verify it fails**

Run: `./build/test_qwen4_align`
Expected: FAIL (missing `alloc_aligned`/pack tool).

- [ ] **Step 3: Implement `alloc_aligned` and the pack manifest**

`cudaMalloc(raw, nbytes + alignment)` then round `ptr`; store `raw_` in `CudaBuffer` and free `raw_`. The pack tool reads the 33 safetensors headers, sorts tensors, pads each offset up to 4096, and writes the manifest; `--dry-run` writes the manifest without the 56 GiB payload. `Qwen4RankWeights` allocates every device tensor with `alloc_aligned(...,4096)`. Add an `O_DIRECT` helper that falls back to buffered `pread` only when the filesystem returns `EINVAL` and logs the fallback.

- [ ] **Step 4: Run the test to verify it passes**

Run: `./build/test_qwen4_align`
Expected: PASS; all 100 pointers and all manifest offsets aligned; O_DIRECT round-trip byte-exact.

- [ ] **Step 5: Commit**

```bash
git add include/finfer/hal/cuda_backend.hpp src/hal/cuda/cuda_backend.cu apps/finfer_qwen4_pack.cpp tests/test_qwen4_align.cpp CMakeLists.txt
git commit -m "feat(qwen4): 4 KiB-aligned buffers and checkpoint pack"
```

## Task 4: Qwen4Comm + in-process 2-rank allreduce

**Review:** per-task — concurrency

**Files:**
- Create: `include/finfer/models/qwen4_comm.hpp`, `src/models/qwen4/qwen4_comm.cpp`
- Test: `tests/test_qwen4_allreduce.cu`

**Interfaces:**
- Produces:
  ```cpp
  class Qwen4Comm {
   public:
    virtual ~Qwen4Comm() = default;
    // Both ranks must call with the same byte count; returns after buf holds the sum.
    virtual Status allreduce_bf16(uint32_t rank, void* buf, size_t bytes,
                                  cudaStream_t stream) = 0;
  };
  class InProcessComm2 final : public Qwen4Comm {
   public:
    InProcessComm2();  // caller threads set their own CUDA device
    Status allreduce_bf16(uint32_t rank, void* buf, size_t bytes, cudaStream_t stream) override;
  };
  ```
  `InProcessComm2` allocates one pinned host buffer per rank, uses `cudaMemcpyAsync` + stream sync, a `std::barrier` for the two callers, CPU BF16 sum, and copies the result back to both ranks.

- [ ] **Step 1: Write the failing two-thread test**

Spawn two `std::thread`s, each `cudaSetDevice(0/1)`, allocates a 4 KiB BF16 buffer (rank0 all 1.0, rank1 all 2.0), calls `allreduce_bf16` 100 times, and asserts every element is 3.0 and max wall time per call < 50 µs.

- [ ] **Step 2: Run it to verify it fails**

Run: `./build/test_qwen4_allreduce`
Expected: FAIL (missing `Qwen4Comm`).

- [ ] **Step 3: Implement `InProcessComm2`**

Use `std::barrier<> sync{2}`; host sum uses float accumulation then `__float2bfloat16`. Do not call any NCCL API.

- [ ] **Step 4: Run the test to verify it passes**

Run: `./build/test_qwen4_allreduce`
Expected: PASS, 100/100 values 3.0.

- [ ] **Step 5: Commit**

```bash
git add include/finfer/models/qwen4_comm.hpp src/models/qwen4/qwen4_comm.cpp tests/test_qwen4_allreduce.cu CMakeLists.txt
git commit -m "feat(qwen4): in-process 2-rank allreduce, no NCCL"
```

---

## Task 5: HyperConnection block

**Files:**
- Create: `include/finfer/models/qwen4_hc.hpp`, `src/models/qwen4/qwen4_hc.cu`
- Script: `scripts/qwen4_hc_ref.py`
- Test: `tests/test_qwen4_hc.cu`

**Interfaces:**
- Produces:
  ```cpp
  struct HcWeights { CudaBuffer block_inject, hc_norm, input_mix_down, input_mix_up; };
  Status qwen4_hc_mix(const HcWeights& w, const __nv_bfloat16* hidden, int T,
                      __nv_bfloat16* hidden_out, __nv_bfloat16* block_input,
                      __nv_bfloat16* injection, cudaStream_t stream);
  Status qwen4_hc_combine_and_mix(const HcWeights& w, const __nv_bfloat16* hidden,
                                  const __nv_bfloat16* prev_out, const __nv_bfloat16* prev_injection,
                                  int T, __nv_bfloat16* hidden_out, __nv_bfloat16* block_input,
                                  __nv_bfloat16* injection, cudaStream_t stream);
  ```
  Shapes: hidden `[T, 8192]` (4 streams), block_input/prev_out `[T, 2048]`, injection `[T, 4]`, weights `[4,8192]`, `[8192]`, `[256,8192]`, `[8192,256]`. Port the order from `hyperconnection.py`; do not reorder norm/mix/injection.

- [ ] **Step 1: Write the failing test**

`scripts/qwen4_hc_ref.py --layer 0 --kind attn --T 1,8` dumps `x.bin`, `prev.bin`, `hidden_out.bin`, `block_input.bin`, `injection.bin`. The test runs both functions and asserts max abs < 2e-2 for each output.

- [ ] **Step 2: Run it to verify it fails**

Run: `./build/test_qwen4_hc`
Expected: FAIL (missing functions).

- [ ] **Step 3: Implement `qwen4_hc_mix` and `qwen4_hc_combine_and_mix`**

Use cuBLAS for `[T,8192] @ [8192,256]` and `[T,256] @ [256,8192]`, fused RMSNorm over the 8192 stream axis, and the sigmoid gate/injection from the reference. One kernel or a small sequence; correctness first.

- [ ] **Step 4: Run the test to verify it passes**

Run: `./build/test_qwen4_hc`
Expected: PASS, all outputs < 2e-2.

- [ ] **Step 5: Commit**

```bash
git add include/finfer/models/qwen4_hc.hpp src/models/qwen4/qwen4_hc.cu scripts/qwen4_hc_ref.py tests/test_qwen4_hc.cu CMakeLists.txt
git commit -m "feat(qwen4): HyperConnection mix/combine"
```

---

## Task 6: Dense DSA attention (decode, ctx ≤ 2048)

**Files:**
- Create: `include/finfer/models/qwen4_dsa.hpp`, `include/finfer/models/qwen4_kv_layout.hpp`, `src/models/qwen4/qwen4_dsa.cu`
- Script: `scripts/qwen4_dsa_ref.py`
- Test: `tests/test_qwen4_dsa.cu`

**Interfaces:**
- Produces:
  ```cpp
  constexpr int kKvPageBytes = 4096;
  constexpr int kKvTokensPerPage = 4;  // BF16, TP2 local 1 KV head
  struct KvPages {
    const void* data;      // page pool base, 4 KiB-aligned
    const int32_t* page_ids;  // logical page -> pool slot
    int num_pages;
    int valid_tokens_last_page;  // 1..4
  };
  struct DsaWeights {
    CudaBuffer q_proj, k_proj, v_proj, o_proj, q_norm, k_norm;
  };
  struct DsaDims { int q_heads; int kv_heads; int head_dim; int rotary_dim; };
  Status qwen4_dsa_forward(const DsaWeights& w, const DsaDims& d,
                           const __nv_bfloat16* x, const int32_t* positions,
                           const KvPages& kv, int T, int ctx,
                           __nv_bfloat16* out, cudaStream_t stream);
  ```
  `q_proj` is `[2*q_heads*head_dim, H]` (q + output gate); `k/v` are `[kv_heads*head_dim,H]`; `o_proj` `[H, q_heads*head_dim]`. `kv` is the 4 KiB page pool; a page holds 4 tokens as `K[4][256]+V[4][256]` BF16. Dense causal attention reads only HBM pages, 1/sqrt(head_dim) scale, q/k RMSNorm, mRoPE (partial rotary 0.25, sections [11,11,10] with text positions), sigmoid output gate. Local decode uses 8 Q heads x 16 KV splits = 128 CTAs; each CTA stages one 4 KiB page.

- [ ] **Step 1: Write the failing DSA parity test**

`scripts/qwen4_dsa_ref.py --layer 3 --rank 0 --tp 2 --T 1,8` dumps the local rank-0 `x`, `positions`, `kv_pages.bin` (page format above), and partial `out` (no o_proj allreduce). The test builds `KvPages` with 2 pages for T=8 and asserts max abs < 2e-2 and the same argmax of the output row. It also asserts every page address and pool slot byte offset is 4 KiB-aligned.

- [ ] **Step 2: Run it to verify it fails**

Run: `./build/test_qwen4_dsa`
Expected: FAIL (missing functions).

- [ ] **Step 3: Implement projections, q/k norm, mRoPE, causal attention, output gate, o_proj**

Port the q/gate split and mRoPE from `qsa.py`/vLLM rotary embedding. For ctx ≤ 2048 this is dense; do not call the indexer. Use cuBLAS for projections and a simple tiled attention kernel; a per-head warp kernel is acceptable for M3.

- [ ] **Step 4: Run the test to verify it passes**

Run: `./build/test_qwen4_dsa`
Expected: PASS, T=1 and T=8 < 2e-2.

- [ ] **Step 5: Commit**

```bash
git add include/finfer/models/qwen4_dsa.hpp src/models/qwen4/qwen4_dsa.cu scripts/qwen4_dsa_ref.py tests/test_qwen4_dsa.cu CMakeLists.txt
git commit -m "feat(qwen4): dense DSA decode attention with mRoPE"
```

---

## Task 7: Dense-all-expert MoE (correctness path)

**Files:**
- Create: `include/finfer/models/qwen4_moe.hpp`, `src/models/qwen4/qwen4_moe.cu`
- Script: `scripts/qwen4_moe_ref.py`
- Test: `tests/test_qwen4_moe.cu`

**Interfaces:**
- Produces:
  ```cpp
  struct MoeWeights {
    CudaBuffer router_gate;          // [256, 2048] BF16
    CudaBuffer shared_gate_up;       // [2*512, 2048] BF16
    CudaBuffer shared_down;          // [2048, 512] BF16
    CudaBuffer shared_expert_gate;   // [1, 2048] BF16
    // local routed experts, contiguous ep range:
    CudaBuffer expert_gate_up_fp8;   // [E_local, 1024, 2048] FP8
    CudaBuffer expert_down_fp8;      // [E_local, 2048, 512] FP8
    CudaBuffer expert_gate_up_scale; // [E_local, 8, 16] F32
    CudaBuffer expert_down_scale;    // [E_local, 16, 4] F32
  };
  Status qwen4_moe_routed_dense(const MoeWeights& w, const __nv_bfloat16* x, int T,
                                int local_expert_begin, __nv_bfloat16* routed_out,
                                cudaStream_t stream);
  Status qwen4_moe_shared(const MoeWeights& w, const __nv_bfloat16* x, int T,
                          __nv_bfloat16* shared_out, cudaStream_t stream);
  ```
  Router: `fused_topk` semantics from `mega_moe.py`; dequantize the local 128 experts per call to a BF16 workspace, compute all local experts, multiply by router weights, sum. Shared expert is computed separately and added **after** the routed allreduce.

- [ ] **Step 1: Write the failing MoE test**

`scripts/qwen4_moe_ref.py --layer 0 --T 1,8 --rank 0 --ep 2` dumps `x`, `routed_out` (local 128 experts, no allreduce), `shared_out`, and `topk_ids`. The test asserts max abs < 2e-2 and identical top-8 ids per token.

- [ ] **Step 2: Run it to verify it fails**

Run: `./build/test_qwen4_moe`
Expected: FAIL.

- [ ] **Step 3: Implement dequantization, router, dense-all experts, shared expert**

Build `MoeWeights` from the checkpoint's **per-expert** tensors (`mlp.experts.{e}.{gate,up,down}_proj.weight`, `weight_scale_inv`); the checkpoint does not store a contiguous 3-D expert tensor. Concatenate gate+up into the `[E_local,1024,2048]` layout.
FP8 block-128 dequant: `bf16(w[r,c]) * scale[r/128, c/128]`. Gate/up use one `[T,2048]×[2048,1024*E_local]` GEMM after dequant; down uses strided-batched GEMM. Shared expert gate is `sigmoid(x @ shared_expert_gate.T)`.

- [ ] **Step 4: Run the test to verify it passes**

Run: `./build/test_qwen4_moe`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add include/finfer/models/qwen4_moe.hpp src/models/qwen4/qwen4_moe.cu scripts/qwen4_moe_ref.py tests/test_qwen4_moe.cu CMakeLists.txt
git commit -m "feat(qwen4): dense-all-expert MoE correctness path"
```

---

## Task 8: PLE host-table lookup + projections

**Review:** per-task — security (host-table OOB on untrusted token ids)

**Files:**
- Create: `include/finfer/models/qwen4_ple.hpp`, `src/models/qwen4/qwen4_ple.cu`
- Script: `scripts/qwen4_ple_ref.py`
- Test: `tests/test_qwen4_ple.cu`

**Interfaces:**
- Produces:
  ```cpp
  struct PleWeights {
    CudaBuffer key_proj, value_proj, conv_w, norm_query, norm_key, norm_conv;
    // host table: mmap of 128 FP8 shards, [1,250,028,128] each
    const uint8_t* host_table = nullptr; size_t host_table_bytes = 0;
    CudaBuffer layer_multipliers; CudaBuffer heads_offsets; CudaBuffer heads_vocab_sizes;
  };
  Status qwen4_ple_forward(const PleWeights& w, const __nv_bfloat16* x,
                           const int32_t* token_ids, int T, uint32_t rank, uint32_t tp,
                           Qwen4Comm* comm, __nv_bfloat16* out, cudaStream_t stream);
  ```
  Each token gathers 16 heads × 128 B from the host table; ids owned by the other TP shard read zero and are reduced by `qwen4_ple`'s 4 KiB/token allreduce; then key/value/conv/norm projections produce the PLE delta added to the hidden state.

- [ ] **Step 1: Write the failing PLE test**

`scripts/qwen4_ple_ref.py --layer 1 --T 1,8 --rank 0,1 --tp 2` writes `x`, `token_ids` (include ids mapping to both shards), and `out`. The test runs rank0 and rank1 with `InProcessComm2`, asserts max abs < 2e-2 and no OOB read (run under `compute-sanitizer --tool memcheck`).

- [ ] **Step 2: Run it to verify it fails**

Run: `./build/test_qwen4_ple`
Expected: FAIL.

- [ ] **Step 3: Implement host lookup, TP zero-fill/reduce, projections**

Use `mmap` for the 128 shards; one warp per token for the 16×128 B lookup. The ngram-id computation is ported from `ngram_embedding.py` (`layer_multipliers`, `heads_offsets`, `heads_vocab_sizes`, `ngram_size=3`).

- [ ] **Step 4: Run the test to verify it passes**

Run: `./build/test_qwen4_ple && compute-sanitizer --tool memcheck ./build/test_qwen4_ple`
Expected: PASS, no memory errors.

- [ ] **Step 5: Commit**

```bash
git add include/finfer/models/qwen4_ple.hpp src/models/qwen4/qwen4_ple.cu scripts/qwen4_ple_ref.py tests/test_qwen4_ple.cu CMakeLists.txt
git commit -m "feat(qwen4): PLE host lookup and TP reduce"
```

---

## Task 9: Full 40-layer single-token forward (M3)

**Review:** per-task — concurrency

**Files:**
- Create: `include/finfer/models/qwen4_runtime.hpp`, `src/models/qwen4/qwen4_runner.cpp`, `src/models/qwen4/qwen4_lm_head.cu`
- Script: `scripts/qwen4_vllm_logits.py`
- Test: `tests/test_qwen4_model_logits.cu`

**Interfaces:**
- Produces:
  ```cpp
  struct Qwen4RuntimeOptions {
    uint32_t tp = 2, ep = 2, max_seqs = 8, max_ctx = 4096;
    bool dense_moe = true;
  };
  class Qwen4RankRunner {
   public:
    static Result<std::unique_ptr<Qwen4RankRunner>> load(
        const std::string& model_dir, uint32_t rank, int device_id,
        std::shared_ptr<Qwen4Comm> comm, const Qwen4RuntimeOptions& opts);
    Status forward_one(const std::vector<int32_t>& token_ids, int slot);
    Result<std::vector<float>> logits(int row = 0) const;
    Result<int32_t> argmax(int row = 0) const;
    Status reset_slot(int slot);
  };
  ```
  The runner loads `Qwen4RankWeights`, keeps `[T,8192]` HC state, calls HC → GDN/DSA → HC → MoE per layer, PLE at layer 1, final HC mixer, LM head. TP boundaries call `comm->allreduce_bf16`. `InProcessComm2` + two `std::thread`s in the test; each thread has its own `Qwen4RankRunner`.

- [ ] **Step 1: Write the vLLM logits reference**

`scripts/qwen4_vllm_logits.py` sends 16 fixed single-token prompts (`prompt: [id]`, `temperature=0`, `max_tokens=1`, `logprobs=20`, `return_token_ids=true`) to the `safe` server and saves `prompt_ids`, `argmax`, `top20_ids`, `top20_logprobs` to `profiles/qwen4_2x4090_ab/qwen4_vllm_logits.json`.

- [ ] **Step 2: Write the failing M3 test**

The test starts two runner threads, forwards the 16 prompt ids one by one, and asserts argmax matches 16/16 and at least 19/20 top-20 ids overlap per prompt.

- [ ] **Step 3: Run it to verify it fails**

Run: `bash scripts/vllm_py.sh scripts/qwen4_vllm_logits.py` (server once), then `./build/test_qwen4_model_logits`
Expected: FAIL (no runner / mismatch).

- [ ] **Step 4: Implement the runner, final HC mixer, embedding, LM head**

Embedding and LM head are replicated (`VocabParallelEmbedding` semantics not required for M3). `Qwen4RankRunner::forward_one` implements the layer order from `nvidia/model.py`: `attn_hc.mix` → GDN/DSA → `mlp_hc.combine_and_mix` → MoE → next layer. PLE is applied after the layer-1 attention HC, before the MLP HC, exactly as in `model.py`.

- [ ] **Step 5: Run the test to verify it passes**

Run: `./build/test_qwen4_model_logits`
Expected: 16/16 argmax, top-20 overlap ≥19/20.

- [ ] **Step 6: Commit**

```bash
git add include/finfer/models/qwen4_runtime.hpp src/models/qwen4/qwen4_runner.cpp src/models/qwen4/qwen4_lm_head.cu scripts/qwen4_vllm_logits.py tests/test_qwen4_model_logits.cu CMakeLists.txt
git commit -m "feat(qwen4): full 40-layer single-token forward"
```

---

## Task 10a: 4 KiB HBM KV page pool + greedy 64-token parity (M4)

**Files:**
- Create: `include/finfer/models/qwen4_kv_cache.hpp`, `src/models/qwen4/qwen4_kv_cache.cpp`
- Modify: `src/models/qwen4/qwen4_runner.cpp` (decode path), `include/finfer/models/qwen4_runtime.hpp`
- Script: `scripts/qwen4_vllm_tokens.py`
- Test: `tests/test_qwen4_token_parity.cu`

**Interfaces:**
- Produces:
  ```cpp
  class Qwen4KvStore;
  struct Qwen4KvCacheConfig {
    uint32_t max_slots; uint32_t max_ctx; uint32_t hbm_pages;
    Qwen4KvStore* store = nullptr;  // null = HBM-only (Task 10a)
  };
  class Qwen4KvCache {
   public:
    static Result<std::unique_ptr<Qwen4KvCache>> create(const Qwen4KvCacheConfig&, int device_id);
    Status reset_slot(int slot);
    Status append_kv(int slot, int layer, const __nv_bfloat16* k, const __nv_bfloat16* v, int pos);
    Result<KvPages> pages(int slot, int layer, int token_begin, int token_end);
  };
  ```
  The HBM pool is `hbm_pages` 4 KiB-aligned pages. `append_kv` writes 4 tokens/layer/page; `pages()` returns the `KvPages` view for DSA. GDN state is a separate per-slot buffer (30 layers × 16 local V heads × 128 × 128 FP32). Runner adds `prefill(ids, slot)` and `decode_one(token, slot, position)`.

- [ ] **Step 1: Write the vLLM token reference**

`scripts/qwen4_vllm_tokens.py` uses the same 16 prompts as Task 9, `max_tokens=64`, `temperature=0`, `ignore_eos=true`, `return_token_ids=true`, and saves `prompt_ids` + 64 `output_ids` per prompt to `profiles/qwen4_2x4090_ab/qwen4_vllm_tokens.json`.

- [ ] **Step 2: Write the failing token-parity test**

For each prompt: prefill the prompt (T up to 128), then greedy-decode until 64 tokens or the reference ends; assert every emitted token equals the reference (16/16 exact). Assert every KV page in the pool is 4 KiB-aligned and the DSA kernel never reads a page outside the pool.

- [ ] **Step 3: Run it to verify it fails**

Run: `bash scripts/vllm_py.sh scripts/qwen4_vllm_tokens.py` (server once), then `./build/test_qwen4_token_parity`
Expected: FAIL (no KV cache / divergence).

- [ ] **Step 4: Implement the 4 KiB HBM page pool and page-aware decode**

Allocate `hbm_pages * 4096` with `CudaBuffer::alloc_aligned(...,4096)`. `append_kv` stages K/V into the page layout `K[4][256]+V[4][256]`. DSA decode uses `KvPages` and the page-aware split-KV kernel from Task 6; positions feed mRoPE. No SSD yet.

- [ ] **Step 5: Run the test to verify it passes**

Run: `./build/test_qwen4_token_parity`
Expected: 16/16 exact.

- [ ] **Step 6: Commit**

```bash
git add include/finfer/models/qwen4_kv_cache.hpp src/models/qwen4/qwen4_kv_cache.cpp src/models/qwen4/qwen4_runner.cpp include/finfer/models/qwen4_runtime.hpp scripts/qwen4_vllm_tokens.py tests/test_qwen4_token_parity.cu CMakeLists.txt
git commit -m "feat(qwen4): 4 KiB HBM KV page pool and 64-token parity"
```

---

## Task 10b: SSD KV page store + persisted page table

**Review:** per-task — persisted format, concurrency

**Files:**
- Create: `include/finfer/models/qwen4_kv_store.hpp`, `src/models/qwen4/qwen4_kv_store.cpp`, `include/finfer/models/qwen4_page_table.hpp`, `src/models/qwen4/qwen4_page_table.cpp`
- Test: `tests/test_qwen4_kv_ssd.cpp`

**Interfaces:**
- Produces:
  ```cpp
  enum class KvStoreBackend { IoUring, Pread };
  class Qwen4KvStore {
   public:
    virtual ~Qwen4KvStore() = default;
    virtual Status read_pages(const uint64_t* ssd_slots, int count, void* dst, size_t dst_bytes) = 0;
    virtual Status write_pages(const uint64_t* ssd_slots, int count, const void* src, size_t src_bytes) = 0;
    virtual Status flush() = 0;
    virtual KvStoreBackend backend() const = 0;
  };
  class SsdKvStore final : public Qwen4KvStore {
   public:
    static Result<std::unique_ptr<SsdKvStore>> open(const std::string& path, uint64_t num_slots,
                                                    int io_threads = 4);
  };
  struct KvPageEntry { uint64_t seq_id; uint32_t layer; uint32_t token_start;
                       uint64_t ssd_slot; uint32_t flags; uint32_t crc32c; };
  class Qwen4PageTable {
   public:
    static Result<Qwen4PageTable> load(const std::string& path);
    Status save(const std::string& path) const;
    Status upsert(const KvPageEntry&);
    Result<KvPageEntry> find(uint64_t seq_id, uint32_t layer, uint32_t token_start) const;
  };
  ```
  `Qwen4KvStore` uses 4 KiB slots; `SsdKvStore` file/offset/length and host buffers are 4 KiB-aligned, `O_DIRECT`, coalesces consecutive `ssd_slot` runs up to 1 MiB, and uses one **liburing io_uring ring at QD64** with `io_uring_prep_read/write` and one completion thread. `backend()` returns `IoUring` when `io_uring_queue_init(64)` succeeds; `Pread` is only used after a logged `io_uring_queue_init` failure. `Qwen4PageTable` header is one 4 KiB block, entries are 64 B, the file is 4 KiB-aligned; `save` writes via a 4 KiB-aligned buffer.

- [ ] **Step 1: Write the failing SSD test**

Create a 64 MiB `SsdKvStore` under `/root/qwen4_kv_test`; write 64 pages (256 KiB) from a 4 KiB-aligned buffer with distinct byte patterns; read them back and assert byte equality and CRC32C. Assert `O_DIRECT` was used, or log `BUFFERED_FALLBACK` when the overlay filesystem returns `EINVAL`. Compare 64 individual 4 KiB reads with one coalesced 256 KiB read under QD1; assert the coalesced path is at least 2× faster **when O_DIRECT is active**, otherwise report the numbers without the ratio gate. Save a page table, reload it, and assert all entries match; assert the table header/offset alignment.

- [ ] **Step 2: Run it to verify it fails**

Run: `./build/test_qwen4_kv_ssd`
Expected: FAIL.

- [ ] **Step 3: Implement the store and page table**

`open` with `O_RDWR|O_CREAT|O_DIRECT`, `ftruncate(num_slots*4096)`; `posix_memalign(4096)` scratch; `io_uring_queue_init(64)`, coalesced `io_uring_prep_read/write` with `IOSQE_IO_LINK` batching, completion reaping; `pread` fallback only if setup fails; CRC32C per page. Link `uring` in CMake. Page table binary header/entries, 4 KiB alignment, atomic replace via temp file + `rename`.

- [ ] **Step 4: Run the test to verify it passes**

Run: `./build/test_qwen4_kv_ssd`
Expected: PASS; `backend()==IoUring`, O_DIRECT active, coalesced ≥2×, table reload exact. A `Pread` backend is a failure in this environment.

- [ ] **Step 5: Commit**

```bash
git add include/finfer/models/qwen4_kv_store.hpp src/models/qwen4/qwen4_kv_store.cpp include/finfer/models/qwen4_page_table.hpp src/models/qwen4/qwen4_page_table.cpp tests/test_qwen4_kv_ssd.cpp CMakeLists.txt
git commit -m "feat(qwen4): 4 KiB SSD KV store and persisted page table"
```

---

## Task 10c: LRU eviction, prefetch, and IO/compute overlap

**Review:** per-task — concurrency

**Files:**
- Modify: `src/models/qwen4/qwen4_kv_cache.cpp`, `include/finfer/models/qwen4_kv_cache.hpp`, `src/models/qwen4/qwen4_runner.cpp`
- Test: `tests/test_qwen4_kv_evict.cu`

**Interfaces:**
- Produces:
  ```cpp
  Status Qwen4KvCache::ensure_resident(int slot, int layer, int token_begin, int token_end,
                                       cudaStream_t compute_stream);
  Status Qwen4KvCache::prefetch(int slot, int layer, int token_begin, int token_end);
  Status Qwen4KvCache::evict_lru(uint32_t need_pages, int protect_slot);
  uint64_t Qwen4KvCache::hbm_hits() const;
  uint64_t Qwen4KvCache::ssd_reads() const;
  ```
  `hbm_pages` is the HBM budget; cold sequence pages are evicted to `SsdKvStore`; `ensure_resident` blocks only if the page is absent, otherwise it is a no-op. `prefetch` runs on the IO stream and publishes pages before the attention layer. Active decode pages are never evicted while `protect_slot` is set.

- [ ] **Step 1: Write the failing eviction/overlap test**

Configure a cache with HBM pages only enough for one 4K sequence; run sequence A for 64 tokens, then sequence B causing A's pages to evict; resume A, run 64 tokens, and assert token parity with the HBM-only run. Concurrently issue a prefetch while evicting a different slot; assert no stale/zero page and no deadlock. Run under `compute-sanitizer --tool memcheck`.

- [ ] **Step 2: Run it to verify it fails**

Run: `./build/test_qwen4_kv_evict`
Expected: FAIL.

- [ ] **Step 3: Implement LRU/eviction/prefetch**

Use a 4 KiB page LRU keyed by `(seq, layer, token_block)`; eviction writes dirty pages via `SsdKvStore::write_pages`, updates `Qwen4PageTable`, and frees the HBM slot. Prefetch reads the next attention layer's pages into free HBM slots on the IO stream, then records the page-table mapping; `ensure_resident` waits on a CUDA event if the page is still in flight. Do not evict a page referenced by an in-flight attention kernel.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./build/test_qwen4_kv_evict && ./build/test_qwen4_token_parity`
Expected: PASS, 16/16 token parity; no memory errors.

- [ ] **Step 5: Profile the IO/compute overlap**

Run: `nsys profile --trace=cuda -o /tmp/qwen4_kv_evict --force-overwrite true ./build/test_qwen4_kv_evict`; assert SSD reads appear on the IO stream, overlap with compute, and no SSD read appears on the active-decode critical path. Report HBM hit rate and coalesced IO bandwidth.

- [ ] **Step 6: Commit**

```bash
git add include/finfer/models/qwen4_kv_cache.hpp src/models/qwen4/qwen4_kv_cache.cpp src/models/qwen4/qwen4_runner.cpp tests/test_qwen4_kv_evict.cu
git commit -m "feat(qwen4): KV LRU eviction, prefetch and IO overlap"
```

---

## Task 11: FP8 blockwise single-expert GEMM

**Files:**
- Create: `src/models/qwen4/qwen4_moe_fp8.cu`, `include/finfer/models/qwen4_moe_fp8.hpp`
- Test: `tests/test_qwen4_moe_fp8.cu`
- CMake: add CUTLASS include directory `/opt/pytorch/third_party/cutlass/include`

**Interfaces:**
- Produces:
  ```cpp
  Status qwen4_fp8_gemm_block128(const void* a_bf16, const void* b_fp8, const float* b_scale,
                                 void* c_bf16, int M, int N, int K, cudaStream_t stream);
  ```
  `b_fp8` is `[N,K]` FP8 with 128×128 block scales `[N/128,K/128]`; computes `C = A @ B^T`.

- [ ] **Step 1: Write the failing GEMM test**

Compare `qwen4_fp8_gemm_block128` against dequant-to-BF16 + cuBLAS for one gate_proj shape `M=8,N=512,K=2048` and one down_proj `M=8,N=2048,K=512`; assert max abs < 2e-2.

- [ ] **Step 2: Run it to verify it fails**

Run: `./build/test_qwen4_moe_fp8`
Expected: FAIL.

- [ ] **Step 3: Implement the CUTLASS blockwise FP8 GEMM**

Use the CUTLASS 4.6 `cutlass::gemm::device::Gemm` with FP8 input, BF16 output and per-128×128 block scale application. If CUTLASS's blockwise epilogue is unavailable, use a custom epilogue kernel; do not silently dequantize to BF16 in the production path.

- [ ] **Step 4: Run the test to verify it passes**

Run: `./build/test_qwen4_moe_fp8`
Expected: PASS, both shapes < 2e-2.

- [ ] **Step 5: Commit**

```bash
git add src/models/qwen4/qwen4_moe_fp8.cu include/finfer/models/qwen4_moe_fp8.hpp tests/test_qwen4_moe_fp8.cu CMakeLists.txt
git commit -m "feat(qwen4): CUTLASS FP8 block-128 GEMM"
```

---

## Task 12: Grouped FP8 MoE + runner switch

**Files:**
- Modify: `src/models/qwen4/qwen4_moe.cu`, `include/finfer/models/qwen4_moe.hpp`, `src/models/qwen4/qwen4_runner.cpp`
- Script: reuse `scripts/qwen4_moe_ref.py`
- Test: `tests/test_qwen4_moe_grouped.cu`

**Interfaces:**
- Produces:
  ```cpp
  Status qwen4_moe_routed_grouped(const MoeWeights& w, const __nv_bfloat16* x, int T,
                                  int local_expert_begin, __nv_bfloat16* routed_out,
                                  cudaStream_t stream);
  ```
  Same output contract as `qwen4_moe_routed_dense`; runner selects it when `opts.dense_moe == false`.

- [ ] **Step 1: Write the failing grouped-MoE test**

Compare grouped vs dense-all on the same inputs for T=1,8,64 and assert max abs < 2e-2. Re-run `test_qwen4_token_parity` with `dense_moe=false` and assert 16/16.

- [ ] **Step 2: Run it to verify it fails**

Run: `./build/test_qwen4_moe_grouped`
Expected: FAIL.

- [ ] **Step 3: Implement routing alignment, grouped GEMM, combine**

Sort/permute tokens by expert (or use a grouped GEMM with per-expert offsets), run gate/up/down with the Task 11 kernel, apply router weights, scatter-add. Batch size 1 must not launch 128 empty GEMMs; use a compact grouped launch.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./build/test_qwen4_moe_grouped && ./build/test_qwen4_token_parity`
Expected: PASS, 16/16 token parity.

- [ ] **Step 5: Profile the new path**

Run: `nsys profile --trace=cuda -o /tmp/qwen4_moe_grouped --force-overwrite true ./build/test_qwen4_token_parity` and `nsys stats --report cuda_gpu_kern_sum /tmp/qwen4_moe_grouped.nsys-rep`.
Expected: grouped MoE kernels present; B1/B8 decode step measured, no worse than the dense path. Save the kernel table in the task report.

- [ ] **Step 6: Commit**

```bash
git add src/models/qwen4/qwen4_moe.cu include/finfer/models/qwen4_moe.hpp src/models/qwen4/qwen4_runner.cpp tests/test_qwen4_moe_grouped.cu
git commit -m "perf(qwen4): grouped FP8 MoE, token parity preserved"
```

---

## Task 13: Prefill kernels (chunkwise GDN, tiled DSA)

**Files:**
- Create: `src/models/qwen4/qwen4_gdn_prefill.cu`, `src/models/qwen4/qwen4_dsa_prefill.cu`
- Modify: `src/models/qwen4/qwen4_runner.cpp` (prefill path)
- Test: `tests/test_qwen4_prefill.cu`

**Interfaces:**
- Produces:
  ```cpp
  Status qwen4_gdn_prefill(const GdnLayerWeights& w, const GdnDims& d,
                           const __nv_bfloat16* x, __nv_bfloat16* out, int T,
                           float* state, cudaStream_t stream);
  Status qwen4_dsa_prefill(const DsaWeights& w, const DsaDims& d,
                           const __nv_bfloat16* x, const int32_t* positions, int T,
                           Qwen4KvCache& kv, int slot, __nv_bfloat16* out, cudaStream_t stream);
  ```
  GDN reuses `k_gdn_chunk_*` from `qwen35_08b_cuda.cu` with 16 K/32 V heads; DSA writes 4 KiB KV pages (`kv.append_kv`) and uses tiled causal attention over `T <= 2048`.

- [ ] **Step 1: Write the failing prefill test**

For T=512 and 2048, compare CUDA prefill against the loop/reference outputs: hidden max abs < 2e-2; GDN state after prefill equals the reference state within 2e-2.

- [ ] **Step 2: Run it to verify it fails**

Run: `./build/test_qwen4_prefill`
Expected: FAIL.

- [ ] **Step 3: Implement chunkwise GDN and tiled DSA prefill**

Port the existing chunkwise kernels; adjust head counts/offsets. Tiled DSA: 128×128 QK tiles, online softmax, output gate, o_proj; no indexer for T ≤ 2048.

- [ ] **Step 4: Run the test to verify it passes**

Run: `./build/test_qwen4_prefill`
Expected: PASS at T=512 and T=2048.

- [ ] **Step 5: Measure the prefill kernel**

Run: `nsys profile --trace=cuda -o /tmp/qwen4_prefill --force-overwrite true ./build/test_qwen4_prefill`; compare GDN prefill T=512 to the M2 loop (1.894 ms) and report the speedup. Target ≥ 10× for T=512.

- [ ] **Step 6: Commit**

```bash
git add src/models/qwen4/qwen4_gdn_prefill.cu src/models/qwen4/qwen4_dsa_prefill.cu src/models/qwen4/qwen4_runner.cpp tests/test_qwen4_prefill.cu CMakeLists.txt
git commit -m "perf(qwen4): chunkwise GDN and tiled DSA prefill"
```

---


## Task 13b: DSA indexer + sparse attention (ctx > 2048)

**Files:**
- Create: `src/models/qwen4/qwen4_dsa_indexer.cu`, `include/finfer/models/qwen4_dsa_indexer.hpp`
- Script: `scripts/qwen4_dsa_indexer_ref.py`
- Test: `tests/test_qwen4_dsa_long.cu`

**Interfaces:**
- Produces:
  ```cpp
  struct IndexerWeights { CudaBuffer index_qk_proj, q_layernorm, k_layernorm; };
  Status qwen4_dsa_indexer_topk(const IndexerWeights& iw, const DsaWeights& w,
                                const __nv_bfloat16* x, const int32_t* positions,
                                const KvPages& kv, int ctx, int budget,
                                int32_t* topk_ids, cudaStream_t stream);
  Status qwen4_dsa_sparse_decode(const DsaWeights& w, const DsaDims& d,
                                 const __nv_bfloat16* x, const int32_t* positions,
                                 const KvPages& kv, const int32_t* topk_ids,
                                 int ctx, int budget, __nv_bfloat16* out, cudaStream_t stream);
  ```
  Port the indexer QK/compress/top-k from `qsa_indexer.py`; the sparse attention consumes the selected 2048-token budget and the sigmoid output gate. Dense path remains for ctx ≤ 2048.

- [ ] **Step 1: Write the failing long-context test**

`scripts/qwen4_dsa_indexer_ref.py --layer 3 --ctx 4096,8192` dumps `x`, `positions`, `topk_ids`, `out`. The test asserts top-k set overlap ≥ 95% and output max abs < 2e-2.

- [ ] **Step 2: Run it to verify it fails**

Run: `./build/test_qwen4_dsa_long`
Expected: FAIL.

- [ ] **Step 3: Implement indexer top-k and sparse decode**

Port the indexer from `qsa_indexer.py`; use the compressed K cache. Decode attends to the selected tokens only. Report the indexer kernel time from nsys; target < 1 ms at 32K.

- [ ] **Step 4: Wire the sparse path for ctx > 2048 into `Qwen4RankRunner`**

Run a 4096-token prompt through the runner and compare argmax against a vLLM logits reference for that prompt; assert 1/1.

- [ ] **Step 5: Run the test to verify it passes**

Run: `./build/test_qwen4_dsa_long`
Expected: PASS at 4096 and 8192.

- [ ] **Step 6: Commit**

```bash
git add src/models/qwen4/qwen4_dsa_indexer.cu include/finfer/models/qwen4_dsa_indexer.hpp scripts/qwen4_dsa_indexer_ref.py tests/test_qwen4_dsa_long.cu CMakeLists.txt
git commit -m "feat(qwen4): DSA indexer and sparse long-context decode"
```

## Task 14: Custom allreduce kernel (small decode, no NCCL)

**Review:** per-task — concurrency

**Files:**
- Modify: `src/models/qwen4/qwen4_comm.cpp`, `include/finfer/models/qwen4_comm.hpp`
- Test: `tests/test_qwen4_allreduce.cu` (add kernel-path case), `tests/test_qwen4_token_parity.cu` (re-run)

**Interfaces:**
- Produces:
  ```cpp
  class PinnedHostComm2 final : public Qwen4Comm {
   public:
    PinnedHostComm2();
    Status allreduce_bf16(uint32_t rank, void* buf, size_t bytes, cudaStream_t stream) override;
  };
  ```
  Uses a pinned host ring, one DMA per direction, and a CUDA sum kernel (no CPU sum, no NCCL). Both ranks must call in the same layer order.

- [ ] **Step 1: Write the failing latency/correctness test**

100 iterations of 4 KiB BF16 allreduce; assert every value 3.0 (as Task 4) and median wall time < 10 µs; assert no NCCL symbols are linked (`ldd`/`nm` check in the test script).

- [ ] **Step 2: Run it to verify it fails**

Run: `./build/test_qwen4_allreduce`
Expected: FAIL (missing `PinnedHostComm2`).

- [ ] **Step 3: Implement the kernel path**

Pinned host buffer `[2][bytes]`; each rank `cudaMemcpyAsync` its buffer to host, synchronizes its stream, barrier, a 1-block CUDA kernel sums the two host buffers into both device buffers via `cudaMemcpyAsync`; barrier before the next layer. Do not use `cudaDeviceSynchronize`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./build/test_qwen4_allreduce && ./build/test_qwen4_token_parity`
Expected: latency < 10 µs, token parity 16/16.

- [ ] **Step 5: Commit**

```bash
git add include/finfer/models/qwen4_comm.hpp src/models/qwen4/qwen4_comm.cpp tests/test_qwen4_allreduce.cu
git commit -m "perf(qwen4): pinned-host allreduce kernel, no NCCL"
```

---

## Task 15: CUDA graph + DBO (M6)

**Review:** per-task — concurrency

**Files:**
- Modify: `include/finfer/models/qwen4_runtime.hpp`, `src/models/qwen4/qwen4_runner.cpp`
- Create: `src/models/qwen4/qwen4_graph.cpp`
- Test: `tests/test_qwen4_graph.cu`

**Interfaces:**
- Produces:
  ```cpp
  struct Qwen4RuntimeOptions {
    // existing fields...
    bool use_cuda_graph = false;
    bool use_dbo = false;
  };
  class Qwen4DecodeGraph {
   public:
    Status capture(Qwen4RankRunner& runner, uint32_t batch, uint32_t ctx);
    Status replay(cudaStream_t stream) const;
  };
  ```
  Decode graph: one capture per batch bucket (1,2,4,8), fixed input buffers, `cudaGraphExec`; DBO splits the batch into two microbatches on streams 0/1 and overlaps `qwen4_allreduce` of microbatch A with microbatch B's compute.

- [ ] **Step 1: Write the failing graph/DBO test**

For B=1 and B=8: run the eager decode, capture/replay the graph, assert token ids identical; run DBO and assert token ids identical to the non-DBO decode. Assert no CUDA graph capture error and no use of stale pointers after two different batches.

- [ ] **Step 2: Run it to verify it fails**

Run: `./build/test_qwen4_graph`
Expected: FAIL.

- [ ] **Step 3: Implement graph capture and DBO**

Capture the whole decode step after warmup; use fixed device pointers and `cudaGraphExecUpdate` only when shapes change. DBO uses two streams + `Qwen4Comm` barriers; no host synchronization between layers. Small decode (B≤8) uses the custom allreduce only.

- [ ] **Step 4: Run the parity and performance gates**

Run: `./build/test_qwen4_graph && ./build/test_qwen4_token_parity`
Then measure B1/B8 with `bench_decode_us` (or the new runner bench) and assert B1 ≤ 4.46 ms, B8 ≤ 9.18 ms; report the L2 ratios (3.43/8.35 ms).

- [ ] **Step 5: Commit**

```bash
git add include/finfer/models/qwen4_runtime.hpp src/models/qwen4/qwen4_runner.cpp src/models/qwen4/qwen4_graph.cpp tests/test_qwen4_graph.cu CMakeLists.txt
git commit -m "perf(qwen4): CUDA graph and dual-batch overlap"
```

---

## Task 16: HTTP/SSE server

**Review:** per-task — concurrency, security (untrusted HTTP input)

**Files:**
- Create: `apps/finfer_qwen4_serve.cpp`, `include/finfer/serve/qwen4_http.hpp`, `src/serve/qwen4_http.cpp`
- Test: `tests/test_qwen4_serve.py` (Python client, run via `scripts/vllm_py.sh`)
- Modify: `CMakeLists.txt`

**Interfaces:**
- Produces:
  ```cpp
  struct Qwen4ServeOptions {
  uint16_t port; uint32_t max_seqs; uint32_t max_ctx = 32768;
  std::string model_dir;
  std::string kv_store_path;      // SSD page file; empty = HBM-only
  uint32_t hbm_kv_pages = 0;      // 4 KiB pages reserved for KV
};
  int run_qwen4_server(const Qwen4ServeOptions&);
  ```
  Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/completions` (streaming SSE + non-streaming), `POST /v1/chat/completions` (text-only). Accept `prompt: [ids]`, `max_tokens`, `temperature=0`, `stream`, `return_token_ids`. Text prompts are out of scope (Qwen4 tokenizer not implemented); reject with 400 and a message.
  Use a single-threaded epoll loop and the `Qwen4RankRunner` pair with `dense_moe=false`, `use_cuda_graph=true`, `use_dbo=true` (Tasks 12/15), `max_ctx` from the options, and `Qwen4KvCache` backed by `SsdKvStore`/`Qwen4PageTable` (Task 10b/10c). On client disconnect, reset the slot and reclaim HBM/SSD pages. Admission evicts cold sequence pages when `hbm_kv_pages` is exhausted; active requests stay resident.

- [ ] **Step 1: Write the failing server test**

Start the server with `hbm_kv_pages` sized for one 512-token sequence and `kv_store_path=/tmp/qwen4_srv_kv`, send 2 concurrent streaming requests with fixed token-id prompts; assert 2/2 HTTP 200, SSE `data:` frames, final `[DONE]`, token IDs equal to the offline runner, and that the second sequence's pages were evicted/reloaded through the SSD store. Then disconnect one client mid-stream and assert `/health` stays 200 and the next request succeeds without a stale slot.

- [ ] **Step 2: Run it to verify it fails**

Run: `python3 tests/test_qwen4_serve.py --server ./build/finfer-qwen4-serve`
Expected: FAIL (no server).

- [ ] **Step 3: Implement the epoll server**

Reuse the request/SSE patterns from `apps/finfer_serve_main.cpp`; keep the Qwen4 engine behind a `generate(prompt_ids, max_tokens, callback)` interface. One slot per active request; `max_seqs` admission; no blocking sleep on disconnect.

- [ ] **Step 4: Run the test to verify it passes**

Run: `python3 tests/test_qwen4_serve.py --server ./build/finfer-qwen4-serve`
Expected: PASS, concurrent streaming + disconnect recovery.

- [ ] **Step 5: Commit**

```bash
git add apps/finfer_qwen4_serve.cpp include/finfer/serve/qwen4_http.hpp src/serve/qwen4_http.cpp tests/test_qwen4_serve.py CMakeLists.txt
git commit -m "feat(qwen4): OpenAI-compatible HTTP/SSE server"
```

---

## Task 17: Performance report and docs

**Files:**
- Create: `docs/qwen4_runtime_results.md`
- Modify: `OPTIMIZATION_LOG.md`, `docs/qwen4_runtime_plan.md` (mark M3–M6 done)
- Tests: re-run all Qwen4 tests; capture nsys numbers.

- [ ] **Step 1: Run the final gate**

Run:
```bash
cmake --build build -j
./build/test_qwen4_align
./build/test_qwen4_model_logits
./build/test_qwen4_token_parity
./build/test_qwen4_kv_ssd
./build/test_qwen4_kv_evict
./build/test_qwen4_moe_fp8
./build/test_qwen4_moe_grouped
./build/test_qwen4_graph
python3 tests/test_qwen4_serve.py --server ./build/finfer-qwen4-serve
ctest --test-dir build -R qwen4 --output-on-failure
```
Expected: all new Qwen4 tests pass; only the two pre-existing CUDA tests fail.

- [ ] **Step 2: Collect performance numbers**

Run `nsys profile --trace=cuda` on B1/B8 decode and prefill 2048; record per-kernel times, B1/B8 step, TTFT/TPOT, and L2 ratios. Record storage metrics: 4 KiB alignment pass, io_uring/pread backend, queue depth, O_DIRECT/buffered mode, coalesced-page read bandwidth, HBM KV hit rate, SSD read/write bytes, prefetch overlap, and whether any active-decode step issued an SSD read. Add the tables to `docs/qwen4_runtime_results.md`.

- [ ] **Step 3: Update the ledger**

Append OPT-12 with the measured B1/B8/TTFT numbers, token parity, kernel table, and decision (`KEPT`/`REVERTED` per optimization). Mark M3–M6 in `docs/qwen4_runtime_plan.md`.

- [ ] **Step 4: Commit**

```bash
git add docs/qwen4_runtime_results.md docs/qwen4_runtime_plan.md OPTIMIZATION_LOG.md
git commit -m "docs(qwen4): runtime performance results and ledger"
```
