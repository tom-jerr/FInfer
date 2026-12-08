#include "finfer/models/qwen4_placement.hpp"

namespace finfer::qwen4 {
namespace {

constexpr uint32_t kNoIndex = ~0u;

// Parses the unsigned integer that follows `tag`, e.g. ".layers.12." -> 12.
uint32_t index_after(const std::string& name, const char* tag) {
  const size_t pos = name.find(tag);
  if (pos == std::string::npos) return kNoIndex;
  size_t i = pos + std::char_traits<char>::length(tag);
  uint32_t value = 0;
  size_t digits = 0;
  while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
    value = value * 10 + static_cast<uint32_t>(name[i] - '0');
    ++i;
    ++digits;
  }
  return digits == 0 ? kNoIndex : value;
}

// Splits `total` units into `parts` equal ranges and returns the range for `rank`.
Span uniform_span(uint64_t begin, uint64_t total, uint32_t parts, uint32_t rank) {
  const uint64_t per = total / parts;
  return {begin + per * rank, begin + per * (rank + 1)};
}

}  // namespace

Result<Qwen4Placement> Qwen4Placement::build(const Qwen4Config& cfg, uint32_t tp, uint32_t ep) {
  if (tp == 0 || ep == 0) {
    return Status::Error(ErrorCode::InvalidArg, "tp and ep must be >= 1");
  }
  if (cfg.num_experts % ep != 0) {
    return Status::Error(ErrorCode::InvalidArg, "num_experts is not divisible by ep");
  }
  if (cfg.num_attention_heads % tp != 0 || cfg.num_key_value_heads % tp != 0 ||
      cfg.linear_num_key_heads % tp != 0 || cfg.linear_num_value_heads % tp != 0) {
    return Status::Error(ErrorCode::InvalidArg, "head counts are not divisible by tp");
  }

  Qwen4Placement placement;
  placement.cfg_ = cfg;
  placement.tp_ = tp;
  placement.ep_ = ep;
  placement.experts_per_rank_ = cfg.num_experts / ep;
  return placement;
}

TensorSlice Qwen4Placement::slice(const std::string& tensor_name, uint32_t rank) const {
  TensorSlice s;
  s.replicated = true;

  // MTP head and DSA indexer are replicated in M3.
  if (tensor_name.starts_with("mtp.") || tensor_name.find(".self_attn.indexer.") != std::string::npos) {
    return s;
  }

  const uint32_t expert = index_after(tensor_name, ".mlp.experts.");
  if (expert != kNoIndex) {
    s.replicated = is_local_expert(rank, expert);
    return s;
  }

  const uint32_t layer = index_after(tensor_name, ".layers.");
  if (layer == kNoIndex || layer >= cfg_.layer_types.size()) return s;

  const auto column_parallel = [&](uint64_t total_rows) {
    s.replicated = false;
    s.rows = {uniform_span(0, total_rows, tp_, rank)};
  };
  const auto row_parallel = [&](uint64_t total_cols) {
    s.replicated = false;
    s.cols = uniform_span(0, total_cols, tp_, rank);
    s.allreduce_after = true;
  };

  const auto& cfg = cfg_;
  if (cfg.layer_types[layer] == "full_attention") {
    if (tensor_name.ends_with(".self_attn.q_proj.weight")) {
      column_parallel(2ull * cfg.num_attention_heads * cfg.head_dim);
    } else if (tensor_name.ends_with(".self_attn.k_proj.weight") ||
               tensor_name.ends_with(".self_attn.v_proj.weight")) {
      column_parallel(1ull * cfg.num_key_value_heads * cfg.head_dim);
    } else if (tensor_name.ends_with(".self_attn.o_proj.weight")) {
      row_parallel(1ull * cfg.num_attention_heads * cfg.head_dim);
    }
  } else if (cfg.layer_types[layer] == "linear_attention") {
    const uint64_t q = 1ull * cfg.linear_num_key_heads * cfg.linear_key_head_dim;
    const uint64_t v = 1ull * cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    if (tensor_name.ends_with(".linear_attn.in_proj_qkv.weight") ||
        tensor_name.ends_with(".linear_attn.conv1d.weight")) {
      // Packed q/k/v: repack one q, one k and one v head range per rank.
      s.replicated = false;
      s.rows = {uniform_span(0, q, tp_, rank), uniform_span(q, q, tp_, rank),
                uniform_span(2 * q, v, tp_, rank)};
    } else if (tensor_name.ends_with(".linear_attn.in_proj_z.weight")) {
      column_parallel(v);
    } else if (tensor_name.ends_with(".linear_attn.in_proj_a.weight") ||
               tensor_name.ends_with(".linear_attn.in_proj_b.weight")) {
      column_parallel(cfg.linear_num_value_heads);
    } else if (tensor_name.ends_with(".linear_attn.out_proj.weight")) {
      row_parallel(v);
    }
  }
  return s;
}

bool Qwen4Placement::is_local_expert(uint32_t rank, uint32_t expert) const {
  return rank < ep_ && expert >= local_expert_begin(rank) && expert < local_expert_end(rank);
}

uint32_t Qwen4Placement::local_expert_begin(uint32_t rank) const {
  return rank * experts_per_rank_;
}

uint32_t Qwen4Placement::local_expert_end(uint32_t rank) const {
  return (rank + 1) * experts_per_rank_;
}

}  // namespace finfer::qwen4
