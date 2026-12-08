#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "finfer/core/types.hpp"
#include "finfer/runtime/safetensors.hpp"

namespace finfer::qwen4 {

struct Qwen4Config {
  uint32_t hidden_size = 2048;
  uint32_t num_layers = 40;
  uint32_t vocab_size = 248320;
  uint32_t num_experts = 256;
  uint32_t num_experts_per_tok = 8;
  uint32_t moe_intermediate_size = 512;
  uint32_t shared_expert_intermediate_size = 512;
  uint32_t num_attention_heads = 16;
  uint32_t num_key_value_heads = 2;
  uint32_t head_dim = 256;
  uint32_t linear_num_key_heads = 16;
  uint32_t linear_num_value_heads = 32;
  uint32_t linear_key_head_dim = 128;
  uint32_t linear_value_head_dim = 128;
  uint32_t linear_conv_kernel_dim = 4;
  uint32_t hc_count = 4;
  uint32_t hc_lowrank = 256;
  uint32_t ngram_size = 3;
  uint32_t ngram_vocab_size_base = 10000000;
  uint32_t split_ngram_parts = 128;
  uint32_t heads_per_ngram = 8;
  uint32_t ple_embed_dim = 2048;
  uint32_t indexer_budget = 2048;
  uint32_t indexer_head_dim = 128;
  float rms_norm_eps = 1e-6f;
  std::vector<std::string> layer_types;  // "linear_attention" | "full_attention"

  static Result<Qwen4Config> load(const std::string& model_dir);
};

struct TensorLoc {
  uint32_t shard = 0;
  const TensorInfo* info = nullptr;
};

struct WeightPlan {
  uint32_t tp = 1;
  uint32_t ep = 1;
  uint64_t total_tensor_bytes = 0;
  uint64_t dense_bytes = 0;        // attention/GDN/HC/shared/router/embed/lm/PLE projections
  uint64_t expert_bytes = 0;       // routed expert weights + scales
  uint64_t ngram_bytes = 0;        // pinned-host PLE table
  uint64_t mtp_bytes = 0;          // optional MTP head
  uint64_t embed_lm_bytes = 0;     // subset of dense
  uint64_t dense_bytes_per_rank = 0;
  uint64_t expert_bytes_per_rank = 0;
  uint64_t embed_lm_bytes_per_rank = 0;
  uint64_t host_ngram_bytes_per_rank = 0;
  uint64_t total_hbm_bytes_per_rank = 0;
  uint64_t state_bytes_per_seq = 0;  // rough GDN+KV budget is added by the runtime
  std::vector<std::string> errors;
  bool ok() const { return errors.empty(); }
};

class Qwen4Checkpoint {
 public:
  Qwen4Checkpoint() = default;
  Qwen4Checkpoint(Qwen4Checkpoint&&) noexcept = default;
  Qwen4Checkpoint& operator=(Qwen4Checkpoint&&) noexcept = default;

  static Result<Qwen4Checkpoint> open(const std::string& model_dir);

  const Qwen4Config& config() const { return config_; }
  size_t shard_count() const { return shards_.size(); }
  size_t tensor_count() const { return tensors_.size(); }
  const std::map<std::string, TensorLoc>& tensors() const { return tensors_; }

  const TensorInfo* info(const std::string& name) const;
  const uint8_t* data(const std::string& name) const;

  // Validates every required tensor/shape/dtype for the 40-layer graph and the PLE table.
  Status validate() const;

  // Per-rank HBM/host footprint for a TP/EP layout (vLLM TP2+EP2 is tp=2, ep=2).
  WeightPlan plan(uint32_t tp, uint32_t ep) const;

 private:
  Qwen4Config config_;
  std::vector<SafetensorsFile> shards_;
  std::map<std::string, TensorLoc> tensors_;
  std::string model_dir_;
};

}  // namespace finfer::qwen4
