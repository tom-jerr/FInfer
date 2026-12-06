#pragma once

#include "finfer/core/parallel_topology.hpp"
#include "finfer/graph/model_graph.hpp"

namespace finfer::models {

// Small 4-layer hybrid model (3 recurrent + 1 attention, 8 MoE experts top-2) for fast CI & Phase 2 GPU oracle.
ModelGraph build_toy_hybrid_moe(const ParallelConfig& topo);

}  // namespace finfer::models
