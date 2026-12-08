#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "finfer/core/parallel_topology.hpp"
#include "finfer/graph/model_graph.hpp"
#include "finfer/sim/cost_model.hpp"

namespace finfer {

struct AdvisorQuery {
  uint32_t max_world_size = 8;
  double max_tpot_ms = 50.0;
  double max_ttft_ms = 2000.0;
  uint32_t target_ctx = 4096;
  double moe_imbalance_gamma = 1.2;
};

struct ParallelCandidate {
  ParallelConfig config;
  bool feasible = false;
  uint64_t weight_bytes_per_rank = 0;
  uint64_t free_kv_bytes_per_rank = 0;
  uint64_t host_bytes_per_rank = 0;
  double decode_step_ms_b1 = 0.0;
  double max_slo_output_tok_s = 0.0;
  uint32_t max_slo_batch_per_dp = 0;
  std::string reject_reason;
};

using ModelGraphFactory = std::function<ModelGraph(const ParallelConfig&)>;

class ParallelAdvisor {
 public:
  static std::vector<ParallelCandidate> recommend(const ModelGraphFactory& factory,
                                                  const HwProfile& profile,
                                                  const AdvisorQuery& query);
  // Convenience overload: rescales a single-card template ModelGraph across candidate topologies.
  static std::vector<ParallelCandidate> recommend(const ModelGraph& template_graph,
                                                  const HwProfile& profile,
                                                  const AdvisorQuery& query);
};

}  // namespace finfer
