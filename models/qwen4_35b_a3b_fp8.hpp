#pragma once

#include <cstdint>
#include <optional>

#include "finfer/graph/model_graph.hpp"

namespace finfer::models {

struct Qwen4SimOptions {
  std::optional<uint32_t> num_layers;
  bool fp8_kv_cache = false;        // BF16 KV (20 KiB/tok) vs FP8 KV (10 KiB/tok)
  bool include_mtp = false;         // +1 full_attn + MoE layer (+0.85 GiB)
  bool language_model_only = true;  // exclude 0.83 GiB ViT when true
  bool ngram_host_offload = true;   // PLE n-gram table in pinned host RAM + async prefetch
};

// Exact Qwen4-35B-A3B-FP8 architecture matched to real safetensors checkpoint:
// 40 layers = 30 Gated DeltaNet (BF16) + 10 Qwen Sparse Attention w/ Indexer (BF16, budget=2048)
// 256 routed MoE experts (FP8 E4M3, top-8, inter=512) + 1 shared expert (BF16, inter=512)
// 4-branch Hyper-Connections (hc_count=4, lowrank=256, BF16) + Layer-1 PLE (CPU 19.1 GiB ngram)
ModelGraph build_qwen4_35b_a3b_fp8(const ParallelConfig& topo,
                                   const Qwen4SimOptions& opts = {});

}  // namespace finfer::models
