#pragma once

#include <cstdint>
#include <optional>

#include "finfer/core/parallel_topology.hpp"
#include "finfer/graph/model_graph.hpp"

namespace finfer::models {

// Builds the exact Qwen3-0.6B BF16 (tie_word_embeddings=true, 28 full GQA layers, BF16 KV cache)
// model graph for L1/L2/L3 Roofline bounds.
ModelGraph build_qwen3_06b_bf16(const ParallelConfig& topo = {},
                                std::optional<uint32_t> num_layers_opt = std::nullopt);

}  // namespace finfer::models
