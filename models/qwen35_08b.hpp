#pragma once

#include <cstdint>
#include <optional>

#include "finfer/core/parallel_topology.hpp"
#include "finfer/graph/model_graph.hpp"

namespace finfer::models {

// Exact Qwen3.5-0.8B (BF16 text backbone from /home/lzy/models/qwen3.5-0.8B/config.json):
// 24 layers = 18 GDN linear-attention + 6 full GQA attention (8Q/2KV, head_dim=256, output gate),
// hidden=1024, intermediate=3584, vocab=248320 (tied embed/lm_head), total text weights = 1,504.79 MB.
ModelGraph build_qwen35_08b_bf16(const ParallelConfig& topo,
                                 std::optional<uint32_t> num_layers = std::nullopt);

}  // namespace finfer::models
