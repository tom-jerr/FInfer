#pragma once

#include <memory>

#include "finfer/models/qwen35_08b_cuda.hpp"
#include "server/common/serve_skeleton.hpp"

namespace finfer::server {

struct Qwen35_08B_BF16_Traits {
  static constexpr int kPageSize = finfer::cuda::Qwen35CudaEngine::kPageSize;

  static ServeConfig default_config() {
    ServeConfig cfg;
    cfg.model_dir = "/home/lzy/models/qwen3.5-0.8B";
    cfg.weights = cfg.model_dir + "/model.safetensors-00001-of-00001.safetensors";
    cfg.model_id = "qwen35-0.8b";
    cfg.model_label = "Qwen3.5-0.8B (BF16)";
    cfg.max_seqs = 16;
    cfg.max_ctx = 8192;
    cfg.num_kv_pages = 2048;   // 131,072 tokens (~1.5 GiB)
    cfg.num_gdn_ckpts = 64;    // 64 GPU GDN+conv checkpoints (~1.16 GiB)
    cfg.chunk_size = 512;
    cfg.pure_attention = false;
    return cfg;
  }

  static finfer::Result<std::unique_ptr<finfer::cuda::Qwen35CudaEngine>> load_engine(
      const ServeConfig& cfg) {
    const auto kcfg = cfg.optimized ? finfer::cuda::Qwen35KernelConfig::optimized()
                                    : finfer::cuda::Qwen35KernelConfig::baseline();
    finfer::cuda::PagedKvConfig pcfg{
        .num_kv_pages = cfg.num_kv_pages,
        .num_gdn_ckpts = cfg.num_gdn_ckpts,
        .max_chunk = cfg.chunk_size,
    };
    return finfer::cuda::Qwen35CudaEngine::load(
        cfg.weights, cfg.gpu, cfg.max_seqs, cfg.max_ctx, kcfg, pcfg);
  }
};

}  // namespace finfer::server
