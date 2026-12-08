#pragma once

#include <cstdint>
#include <optional>

#include "finfer/core/parallel_topology.hpp"
#include "finfer/graph/model_graph.hpp"

namespace finfer::models {

// Builds the exact Qwen3-0.6B W8A8 INT8 + QuaRot (R1/R2 offline, 56 online R3/R4 Block-128 FWHT)
// + 2D dynamic per-block [16, 64] INT8 Paged KV Cache model graph for L1/L2 Roofline bounds.
ModelGraph build_qwen3_06b_w8a8(const ParallelConfig& topo = {},
                                std::optional<uint32_t> num_layers_opt = std::nullopt);

}  // namespace finfer::models
