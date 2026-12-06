#pragma once

#include <cstdint>
#include <optional>

#include "finfer/core/parallel_topology.hpp"
#include "finfer/graph/model_graph.hpp"

namespace finfer::models {

// Full-layer intel-ai/Qwen3.5-35B-A3B-MXFP4-FP8KV-FP8Attn-CT-AutoRound model graph.
// Pass num_layers (e.g. 4 for one 3-GDN + 1-Attn cycle) to build a pruned debug slice.
ModelGraph build_qwen35_35b_a3b_mxfp4(const ParallelConfig& topo,
                                      std::optional<uint32_t> num_layers = std::nullopt);

}  // namespace finfer::models
