#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "finfer/core/types.hpp"
#include "finfer/hal/cuda_backend.hpp"
#include "finfer/models/qwen35_08b_cuda.hpp"

namespace finfer::cuda {

// Pure C++/CUDA Qwen3-0.6B BF16 inference engine with:
// - Vectorized uint4 multi-row BF16 GEMV (M <= 8) + cached-heuristic cuBLASLt BF16 Tensor Core GEMM (M > 8)
// - Fused QK-Norm + NeoX RoPE + 64-token Paged BF16 KV Cache
// - SM89 Tensor Core FlashAttention prefill (in-register O[8]/Q[8], 32-lane online softmax)
// - GQA-2x KV-reuse 16-split Flash-Decoding + per-batch-size CUDA Graph capture
class Qwen3Bf16CudaEngine {
 public:
  static constexpr int kLayers = 28;
  static constexpr int kH = 1024;
  static constexpr int kInter = 3072;
  static constexpr int kVocab = 151936;
  static constexpr int kQHeads = 16;
  static constexpr int kKvHeads = 8;
  static constexpr int kHeadDim = 128;
  static constexpr int kPageSize = 64;

  ~Qwen3Bf16CudaEngine();
  Qwen3Bf16CudaEngine(const Qwen3Bf16CudaEngine&) = delete;
  Qwen3Bf16CudaEngine& operator=(const Qwen3Bf16CudaEngine&) = delete;

  static Result<std::unique_ptr<Qwen3Bf16CudaEngine>> load(
      const std::string& model_dir, int device_id = 0,
      int max_seqs = 32, int max_ctx = 8192,
      PagedKvConfig paged_cfg = {}, bool use_cuda_graph = true);

  const CudaContext& cuda() const { return *ctx_; }
  CudaContext& cuda() { return *ctx_; }

  Status reset_slot(int slot_id);
  Status reset_slot_async(int slot_id);
  // Pure-attention Qwen3 has no linear-attention GDN state; no-ops for serve_skeleton parity.
  Status save_gdn_checkpoint(int /*slot_id*/, int /*ckpt_id*/) { return Status::Ok(); }
  Status restore_gdn_checkpoint(int /*slot_id*/, int /*ckpt_id*/) { return Status::Ok(); }

  Status set_page_table(int slot_id, const std::vector<int32_t>& pages);
  Status set_page_entry(int slot_id, int logical_page, int32_t physical_page);

  Status prefill(int slot_id, const std::vector<int32_t>& token_ids, int start_pos,
                 bool compute_logits = true);

  Status decode_batch(const std::vector<int>& slots, const std::vector<int32_t>& token_ids,
                      const std::vector<int>& positions);

  Result<TopLogprobs> read_top_logprobs(int row_idx = 0) const;
  Result<std::vector<int32_t>> read_argmax_batch(int B) const;
  Result<std::vector<float>> read_logits_row(int row_idx = 0) const;

  double bench_decode_us(int B, int ctx, int iters = 20, int warmup = 5);
  double bench_prefill_us(int L, int iters = 10, int warmup = 3);
  OpBreakdown profile_decode_ops(int B, int ctx);
  OpBreakdown profile_prefill_ops(int L, int start_pos = 0);

 private:
  struct Impl;
  explicit Qwen3Bf16CudaEngine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  CudaContext* ctx_ = nullptr;
};

}  // namespace finfer::cuda
