#pragma once

#include <cstdint>
#include <vector>

#include "finfer/core/types.hpp"

namespace finfer {

enum class WeightRole { Replicated, Attention, DenseOrRecurrent, RoutedExpert };

enum class OverlapMode { None, SharedExpert, DualBatch };

inline const char* overlap_mode_name(OverlapMode m) {
  switch (m) {
    case OverlapMode::None: return "none";
    case OverlapMode::SharedExpert: return "se_overlap";
    case OverlapMode::DualBatch: return "dbo";
  }
  return "none";
}

struct ParallelConfig {
  uint32_t world_size = 1;
  uint32_t attn_tp = 1;
  uint32_t attn_dp = 1;
  uint32_t dcp = 1;
  uint32_t moe_ep = 1;
  uint32_t moe_tp = 1;
  uint32_t pp = 1;
  OverlapMode overlap = OverlapMode::None;

  bool operator==(const ParallelConfig&) const = default;
};

class IParallelTopology {
 public:
  virtual ~IParallelTopology() = default;
  virtual const ParallelConfig& config() const = 0;
  virtual Status validate() const = 0;
  virtual uint32_t dp_group_of(uint32_t rank) const = 0;
  virtual std::vector<uint32_t> ranks_in_dp_group(uint32_t dp_group) const = 0;
  virtual uint32_t weight_shard_factor(WeightRole role) const = 0;
};

class SingleNodeTopology final : public IParallelTopology {
 public:
  explicit SingleNodeTopology(ParallelConfig cfg) : cfg_(cfg) {}

  const ParallelConfig& config() const override { return cfg_; }
  Status validate() const override;
  uint32_t dp_group_of(uint32_t rank) const override { return rank / cfg_.attn_tp; }
  std::vector<uint32_t> ranks_in_dp_group(uint32_t dp_group) const override;
  uint32_t weight_shard_factor(WeightRole role) const override;

 private:
  ParallelConfig cfg_;
};

}  // namespace finfer
