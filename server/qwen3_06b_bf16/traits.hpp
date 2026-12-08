#pragma once

#include <memory>

#include "finfer/models/qwen3_bf16_cuda.hpp"
#include "server/common/serve_skeleton.hpp"

namespace finfer::server {

struct Qwen3_06B_BF16_Traits {
  static constexpr int kPageSize = finfer::cuda::Qwen3Bf16CudaEngine::kPageSize;

  static ServeConfig default_config() {
    ServeConfig cfg;
    cfg.model_dir = "/home/lzy/models/Qwen3-0.6B";
    cfg.model_id = "qwen3-0.6b-bf16";
    cfg.model_label = "Qwen3-0.6B (BF16)";
    cfg.max_seqs = 32;
    cfg.max_ctx = 8192;
    cfg.num_kv_pages = 512;  // 32,768 BF16 KV tokens (~3.58 GiB on 28-layer Qwen3-0.6B; 1/2 of INT8 KV capacity)
    cfg.num_gdn_ckpts = 0;
    cfg.chunk_size = 512;
    cfg.pure_attention = true;
    return cfg;
  }

  static finfer::Result<std::unique_ptr<finfer::cuda::Qwen3Bf16CudaEngine>> load_engine(
      const ServeConfig& cfg) {
    finfer::cuda::PagedKvConfig pcfg{
        .num_kv_pages = cfg.num_kv_pages,
        .num_gdn_ckpts = 0,
        .max_chunk = cfg.chunk_size,
    };
    return finfer::cuda::Qwen3Bf16CudaEngine::load(
        cfg.model_dir, cfg.gpu, cfg.max_seqs, cfg.max_ctx, pcfg, /*use_cuda_graph=*/true);
  }
};

}  // namespace finfer::server
