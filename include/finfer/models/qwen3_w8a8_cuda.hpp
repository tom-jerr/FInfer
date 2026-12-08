#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "finfer/core/types.hpp"
#include "finfer/hal/cuda_backend.hpp"
#include "finfer/models/qwen35_08b_cuda.hpp"

namespace finfer::cuda {

// Pure C++/CUDA Qwen3-0.6B W8A8 INT8 + QuaRot (R1/R2 offline, R3/R4 online Block-128 FWHT)
// + 2D Dynamic Per-Block [16, 64] INT8 Paged KV Cache inference engine.
class Qwen3W8A8CudaEngine {
 public:
  static constexpr int kLayers = 28;
  static constexpr int kH = 1024;
  static constexpr int kInter = 3072;
  static constexpr int kVocab = 151936;
  static constexpr int kQHeads = 16;
  static constexpr int kKvHeads = 8;
  static constexpr int kHeadDim = 128;
  static constexpr int kPageSize = 64;   // 64 tokens = 4 x 16-token KV scale blocks
  static constexpr int kKvBlockT = 16;   // 2D KV scale block along sequence dim
  static constexpr int kKvBlockD = 64;   // 2D KV scale block along head_dim (128 / 64 = 2)
  static constexpr int kKvBlocksPerPageT = kPageSize / kKvBlockT;  // 4
  static constexpr int kKvBlocksPerHeadD = kHeadDim / kKvBlockD;   // 2

  ~Qwen3W8A8CudaEngine();
  Qwen3W8A8CudaEngine(const Qwen3W8A8CudaEngine&) = delete;
  Qwen3W8A8CudaEngine& operator=(const Qwen3W8A8CudaEngine&) = delete;

  // Loads a QuanTools compressed-tensors checkpoint directory (config.json + model.safetensors.index.json + shards/).
  static Result<std::unique_ptr<Qwen3W8A8CudaEngine>> load(
      const std::string& model_dir, int device_id = 0,
      int max_seqs = 32, int max_ctx = 4096,
      PagedKvConfig paged_cfg = {}, bool use_cuda_graph = true);

  const CudaContext& cuda() const { return *ctx_; }
  CudaContext& cuda() { return *ctx_; }

  int num_r3_layers() const;
  int num_r4_layers() const;

  Status reset_slot(int slot_id);
  Status reset_slot_async(int slot_id);
  // Pure-attention Qwen3 has no linear-attention GDN state; kept as no-ops for finfer-serve parity.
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
  // Reads full float32 logits [kVocab] for row `row_idx` (for offline numerical parity tests).
  Result<std::vector<float>> read_logits_row(int row_idx = 0) const;

  double bench_decode_us(int B, int ctx, int iters = 20, int warmup = 5);
  double bench_prefill_us(int L, int iters = 10, int warmup = 3);
  OpBreakdown profile_decode_ops(int B, int ctx);
  OpBreakdown profile_prefill_ops(int L, int start_pos = 0);

 private:
  struct Impl;
  explicit Qwen3W8A8CudaEngine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  CudaContext* ctx_ = nullptr;
};

}  // namespace finfer::cuda
