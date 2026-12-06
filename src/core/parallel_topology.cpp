#include "finfer/core/parallel_topology.hpp"

namespace finfer {

Status SingleNodeTopology::validate() const {
  const uint32_t w = cfg_.world_size;
  if (w != 1 && w != 2 && w != 4 && w != 8) {
    return Status::Error(ErrorCode::InvalidArg, "single-node world_size must be in {1, 2, 4, 8}");
  }
  if (cfg_.attn_tp == 0 || cfg_.attn_dp == 0 || cfg_.dcp == 0 || cfg_.moe_ep == 0 || cfg_.moe_tp == 0) {
    return Status::Error(ErrorCode::InvalidArg, "parallelism degrees must be >= 1");
  }
  if (cfg_.attn_tp * cfg_.attn_dp != w) {
    return Status::Error(ErrorCode::InvalidArg, "attn_tp * attn_dp must equal world_size");
  }
  if (cfg_.moe_ep * cfg_.moe_tp != w) {
    return Status::Error(ErrorCode::InvalidArg, "moe_ep * moe_tp must equal world_size");
  }
  if (cfg_.dcp > cfg_.attn_tp || (cfg_.attn_tp % cfg_.dcp) != 0) {
    return Status::Error(ErrorCode::InvalidArg, "dcp must divide attn_tp");
  }
  return Status::Ok();
}

std::vector<uint32_t> SingleNodeTopology::ranks_in_dp_group(uint32_t dp_group) const {
  std::vector<uint32_t> ranks;
  ranks.reserve(cfg_.attn_tp);
  const uint32_t base = dp_group * cfg_.attn_tp;
  for (uint32_t i = 0; i < cfg_.attn_tp; ++i) ranks.push_back(base + i);
  return ranks;
}

uint32_t SingleNodeTopology::weight_shard_factor(WeightRole role) const {
  switch (role) {
    case WeightRole::Replicated: return 1;
    case WeightRole::Attention:
    case WeightRole::DenseOrRecurrent: return cfg_.attn_tp;
    case WeightRole::RoutedExpert: return cfg_.moe_ep * cfg_.moe_tp;
  }
  return 1;
}

}  // namespace finfer
