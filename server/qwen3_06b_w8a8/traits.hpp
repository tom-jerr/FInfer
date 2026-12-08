#pragma once

#include <memory>

#include "finfer/models/qwen3_w8a8_cuda.hpp"
#include "server/common/serve_skeleton.hpp"

namespace finfer::server {

struct Qwen3_06B_W8A8_Traits {
  static constexpr int kPageSize = finfer::cuda::Qwen3W8A8CudaEngine::kPageSize;

  static ServeConfig default_config() {
    ServeConfig cfg;
    cfg.model_dir = "/home/lzy/QuanTools/runs/qwen3_06b/final_w8a8_gptq_math_quarot_kv8/output";
    cfg.model_id = "qwen3-0.6b-w8a8";
    cfg.model_label = "Qwen3-0.6B (W8A8+GPTQ+QuaRot+KV8-block)";
    cfg.max_seqs = 32;
    cfg.max_ctx = 8192;
    cfg.num_kv_pages = 1024;  // 65,536 INT8 KV tokens (~3.6 GiB on 28-layer Qwen3-0.6B)
    cfg.num_gdn_ckpts = 0;
    cfg.chunk_size = 512;
    cfg.pure_attention = true;
    return cfg;
  }

  static finfer::Result<std::unique_ptr<finfer::cuda::Qwen3W8A8CudaEngine>> load_engine(
      const ServeConfig& cfg) {
    finfer::cuda::PagedKvConfig pcfg{
        .num_kv_pages = cfg.num_kv_pages,
        .num_gdn_ckpts = 0,
        .max_chunk = cfg.chunk_size,
    };
    return finfer::cuda::Qwen3W8A8CudaEngine::load(
        cfg.model_dir, cfg.gpu, cfg.max_seqs, cfg.max_ctx, pcfg, /*use_cuda_graph=*/true);
  }
};

}  // namespace finfer::server
