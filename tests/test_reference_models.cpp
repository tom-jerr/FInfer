#include "test_util.hpp"
#include "finfer/sim/parallel_advisor.hpp"
#include "models/qwen35_35b_a3b.hpp"
#include "models/toy_hybrid_moe.hpp"

FINFER_TEST(qwen35_35b_a3b_mxfp4_verifies_and_fits_single_rtx4090) {
  auto profile = finfer::HwProfile::load_from_json(FINFER_SOURCE_DIR "/profiles/rtx4090_sm89_analytical.json");
  FINFER_CHECK(profile.ok());

  finfer::ParallelConfig cfg1{};
  auto graph = finfer::models::build_qwen35_35b_a3b_mxfp4(cfg1);
  auto verified = finfer::GraphVerifier::verify(graph);
  FINFER_CHECK(verified.ok());

  // Realistic MXFP4 35B weight footprint: ~16..22 GiB (fits inside 24 GiB RTX 4090 VRAM).
  FINFER_CHECK(verified.value().total_weight_bytes >= 16ull * (1ull << 30));
  FINFER_CHECK(verified.value().total_weight_bytes <= 22ull * (1ull << 30));

  auto recs = finfer::ParallelAdvisor::recommend(
      [](const finfer::ParallelConfig& c) { return finfer::models::build_qwen35_35b_a3b_mxfp4(c); },
      profile.value(), {.max_world_size = 4, .max_tpot_ms = 50.0, .target_ctx = 4096});
  FINFER_CHECK(!recs.empty());
  FINFER_CHECK(recs.front().feasible);

  // Verify single-card RTX 4090 is feasible as well!
  bool single_card_feasible = false;
  for (const auto& c : recs) {
    if (c.config.world_size == 1 && c.feasible) single_card_feasible = true;
  }
  FINFER_CHECK(single_card_feasible);
}

FINFER_TEST(toy_hybrid_moe_verifies_for_ep2_and_dp2) {
  finfer::ParallelConfig cfg2{.world_size = 2, .attn_tp = 1, .attn_dp = 2, .dcp = 1, .moe_ep = 2, .moe_tp = 1};
  auto graph = finfer::models::build_toy_hybrid_moe(cfg2);
  FINFER_CHECK(finfer::GraphVerifier::verify(graph).ok());
}
