#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "finfer/core/types.hpp"
#include "finfer/hal/cuda_backend.hpp"

namespace finfer::cuda {

struct Qwen35KernelConfig {
  bool fuse_residual_rmsnorm = false;  // Fuse x += delta; h = rmsnorm(x) (128-bit uint4)
  bool gdn_smem_splitv = false;        // 4-way Split-V SMEM-resident GDN + fused a/b + warp norm_gated
  bool attn_split_kv = false;          // 1-warp uint4 Split-KV Flash-Decoding + zero-sync prefill attn
  bool argmax_fast = false;            // 2-stage multi-block uint4 argmax over vocab
  bool lm_head_vec_gemv = false;       // Custom uint4 BF16x8 GEMV for rows_out==1 (when-dispatched vs cuBLAS)
  bool use_cuda_graph = true;
  // Round 3/4 optimizations:
  bool use_cublas_lt = false;          // Autotuned cuBLASLt 13.1 heuristics per (M,N,K)
  bool fuse_qkv_proj = false;          // Fuse GDN (qkv+z+ab -> 8224) and Attn (q+kv -> 5120) projections
  int small_batch_gemv_max_b = 0;      // Use custom weight-reuse uint4 BF16x8 GEMV for M <= this (0=off, 1 or 4)
  bool gdn_chunk_wy = false;           // FLA Chunkwise WY Tensor Core GDN for prefill (T >= 64)

  static Qwen35KernelConfig baseline() { return {}; }
  static Qwen35KernelConfig round2() {
    return {true, true, true, true, true, true, false, false, 0, false};
  }
  static Qwen35KernelConfig optimized() {
    return {true, true, true, true, true, true, false, true, 4, true};
  }
};

struct TopLogprobs {
  int32_t next_token = 0;
  std::vector<int32_t> top_ids;       // size 20
  std::vector<float> top_logprobs;    // size 20 (log_softmax)
};

struct OpBreakdown {
  double total_us = 0.0;
  std::map<std::string, double> op_us;
};

struct PagedKvConfig {
  int num_kv_pages = 0;   // 0 = flat contiguous KV cache (legacy); >0 = paged KV pool (page_size=64)
  int num_gdn_ckpts = 0;  // GPU GDN+conv1d checkpoint pool capacity (18.63 MiB/ckpt)
  int max_chunk = 1024;   // Max tokens per prefill chunk (keeps workspace compact for 32k ctx)
};

// Pure C++/CUDA Qwen3.5-0.8B BF16 inference engine (zero Python, CUDA Graph batched decode).
class Qwen35CudaEngine {
 public:
  static constexpr int kLayers = 24;
  static constexpr int kGdnLayers = 18;
  static constexpr int kFullLayers = 6;
  static constexpr int kH = 1024;
  static constexpr int kInter = 3584;
  static constexpr int kVocab = 248320;
  static constexpr int kQHeads = 8;
  static constexpr int kKvHeads = 2;
  static constexpr int kHeadDim = 256;
  static constexpr int kRotaryDim = 64;
  static constexpr int kLinHeads = 16;
  static constexpr int kLinDim = 128;
  static constexpr int kPageSize = 64;

  ~Qwen35CudaEngine();
  Qwen35CudaEngine(const Qwen35CudaEngine&) = delete;
  Qwen35CudaEngine& operator=(const Qwen35CudaEngine&) = delete;

  static Result<std::unique_ptr<Qwen35CudaEngine>> load(
      const std::string& safetensors_path, int device_id = 0,
      int max_seqs = 32, int max_ctx = 4096,
      Qwen35KernelConfig kcfg = Qwen35KernelConfig::baseline(),
      PagedKvConfig paged_cfg = {});

  const CudaContext& cuda() const { return *ctx_; }
  CudaContext& cuda() { return *ctx_; }
  const Qwen35KernelConfig& kernel_config() const { return kcfg_; }
  void set_kernel_config(Qwen35KernelConfig cfg);

  Status reset_slot(int slot_id);
  // Async slot reset (no host sync) & GPU GDN+conv checkpoint save/restore for Hybrid Prefix Caching.
  Status reset_slot_async(int slot_id);
  Status save_gdn_checkpoint(int slot_id, int ckpt_id);
  Status restore_gdn_checkpoint(int slot_id, int ckpt_id);
  // Updates page table for `slot_id` (logical page i -> physical page ID in [0, num_kv_pages)).
  Status set_page_table(int slot_id, const std::vector<int32_t>& pages);
  Status set_page_entry(int slot_id, int logical_page, int32_t physical_page);

  // Prefill a sequence of tokens for a single slot starting at start_pos (updates KV & GDN state).
  // If compute_logits is true, computes logits for the last token into device logits buffer.
  Status prefill(int slot_id, const std::vector<int32_t>& token_ids, int start_pos,
                 bool compute_logits = true);

  // Batched 1-token decode for B sequences (uses CUDA Graph when kcfg_.use_cuda_graph is true).
  Status decode_batch(const std::vector<int>& slots, const std::vector<int32_t>& token_ids,
                      const std::vector<int>& positions);

  // Reads row `row_idx` of the last computed logits [B, kVocab] and returns greedy token + top-20 logprobs.
  Result<TopLogprobs> read_top_logprobs(int row_idx = 0) const;
  Result<std::vector<int32_t>> read_argmax_batch(int B) const;

  // Benchmarks decode_batch(B, ctx) behind cold L2 flush and returns median microseconds.
  double bench_decode_us(int B, int ctx, int iters = 20, int warmup = 5);
  // Benchmarks prefill(L) behind cold L2 flush and returns median microseconds.
  double bench_prefill_us(int L, int iters = 10, int warmup = 3);
  // Profiles per-op breakdown of decode_batch(B, ctx) or prefill(L) eagerly using CUDA events.
  OpBreakdown profile_decode_ops(int B, int ctx);
  OpBreakdown profile_prefill_ops(int L);

 private:
  struct Impl;
  explicit Qwen35CudaEngine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  CudaContext* ctx_ = nullptr;
  Qwen35KernelConfig kcfg_;
};

}  // namespace finfer::cuda
