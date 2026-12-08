#include <iostream>

#include "test_util.hpp"
#include "finfer/models/qwen4_checkpoint.hpp"

using namespace finfer;
using namespace finfer::qwen4;

FINFER_TEST(qwen4_checkpoint_matches_vllm_layout) {
  auto ckpt = Qwen4Checkpoint::open(FINFER_QWEN4_MODEL_DIR);
  if (!ckpt.ok()) std::cerr << ckpt.status().message << "\n";
  FINFER_CHECK(ckpt.ok());
  auto& c = ckpt.value();

  FINFER_CHECK_EQ(c.shard_count(), static_cast<size_t>(33));
  FINFER_CHECK(c.tensor_count() > 64000);
  FINFER_CHECK(c.tensor_count() < 65000);

  auto valid = c.validate();
  if (!valid.ok()) std::cerr << valid.message << "\n";
  FINFER_CHECK(valid.ok());

  const auto& cfg = c.config();
  FINFER_CHECK_EQ(cfg.num_layers, static_cast<uint32_t>(40));
  FINFER_CHECK_EQ(cfg.hidden_size, static_cast<uint32_t>(2048));
  FINFER_CHECK_EQ(cfg.num_experts, static_cast<uint32_t>(256));
  FINFER_CHECK_EQ(cfg.num_experts_per_tok, static_cast<uint32_t>(8));
  FINFER_CHECK_EQ(cfg.split_ngram_parts, static_cast<uint32_t>(128));
  uint32_t linear = 0;
  for (const auto& t : cfg.layer_types) linear += (t == "linear_attention") ? 1u : 0u;
  FINFER_CHECK_EQ(linear, static_cast<uint32_t>(30));

  // The pinned-host PLE table is exactly 128 * 1,250,028 * 128 FP8 bytes.
  const auto plan = c.plan(2, 2);
  FINFER_CHECK(plan.ok());
  FINFER_CHECK_EQ(plan.ngram_bytes, static_cast<uint64_t>(20480458752ull));
  FINFER_CHECK(plan.expert_bytes > 32000000000ull);
  FINFER_CHECK(plan.expert_bytes < 32500000000ull);

  const double hbm_gib = static_cast<double>(plan.total_hbm_bytes_per_rank) / static_cast<double>(1ull << 30);
  const double host_gib = static_cast<double>(plan.host_ngram_bytes_per_rank) / static_cast<double>(1ull << 30);
  // vLLM reported 18.15 GiB per rank for TP2+EP2 (weights + non-torch).
  FINFER_CHECK(hbm_gib > 17.8 && hbm_gib < 18.5);
  FINFER_CHECK(host_gib > 9.5 && host_gib < 9.6);
}
