#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

#include "test_util.hpp"
#include "finfer/sim/cost_model.hpp"
#include "finfer/sim/hw_profile.hpp"
#include "models/qwen35_08b.hpp"

FINFER_TEST(rtx4060_laptop_qwen35_08b_three_level_calibration) {
  auto prof_res = finfer::HwProfile::load_from_json(
      FINFER_SOURCE_DIR "/profiles/rtx4060_laptop_sm89_calibrated.json");
  FINFER_CHECK(prof_res.ok());
  const auto& cal_prof = prof_res.value();

  // Level 1: Pure hardware theoretical ceiling (BF16 Ada half-rate 29.86 TFLOPS, 256.03 GB/s, 100% eff, 0 launch)
  finfer::HwSpec theory_spec = cal_prof.spec;
  theory_spec.compute_eff = 1.0;
  theory_spec.bw_eff = 1.0;
  theory_spec.eager_launch_us = 0.0;
  theory_spec.graph_launch_us = 0.0;
  theory_spec.graph_op_launch_us = 0.0;
  auto theory_prof = finfer::HwProfile::from_analytical_spec(theory_spec);

  // Level 2: Zero-overhead isolated op-stream ceiling (calibrated ops, 0 launch/graph tax)
  finfer::HwProfile zero_ovh_prof = cal_prof;
  zero_ovh_prof.spec.eager_launch_us = 0.0;
  zero_ovh_prof.spec.graph_launch_us = 0.0;
  zero_ovh_prof.spec.graph_op_launch_us = 0.0;

  finfer::CostModel cm_theory(theory_prof, 1.0);
  finfer::CostModel cm_zero_ovh(zero_ovh_prof, 1.0);
  finfer::CostModel cm_cal(cal_prof, 1.0);

  auto graph = finfer::models::build_qwen35_08b_bf16({});
  auto verified = finfer::GraphVerifier::verify(graph);
  FINFER_CHECK(verified.ok());
  // Exact safetensors text weight size check: 1,504.79 MB (~1435 MiB)
  FINFER_CHECK(verified.value().total_weight_bytes > 1490000000ull);
  FINFER_CHECK(verified.value().total_weight_bytes < 1520000000ull);

  const auto& dec = graph.programs.at("decode");
  const auto& pref = graph.programs.at("prefill");

  // Ground-truth RTX 4060 Laptop CUDA-Graphed E2E decode measurements (ms)
  struct DecCase { uint32_t B; uint32_t ctx; double real_ms; };
  std::vector<DecCase> dec_cases = {
      {1, 128, 7.64}, {1, 512, 7.77}, {1, 1024, 7.42}, {1, 2048, 7.81},
      {4, 512, 8.84}, {8, 512, 9.84}, {16, 512, 11.47}, {32, 512, 15.55},
  };
  std::cout << "\n--- RTX 4060 Laptop Qwen3.5-0.8B BF16 Decode (ms) ---\n";
  for (const auto& c : dec_cases) {
    finfer::ShapeCtx ctx{.tokens = c.B, .seqs = c.B, .max_ctx = c.ctx, .kv_tokens_sum = static_cast<uint64_t>(c.B) * c.ctx};
    double l1 = cm_theory.estimate_program_us(dec, ctx).total_us / 1000.0;
    double l2 = cm_zero_ovh.estimate_program_us(dec, ctx).total_us / 1000.0;
    double l3 = cm_cal.estimate_program_us(dec, ctx).total_us / 1000.0;
    double err_pct = (l3 - c.real_ms) / c.real_ms * 100.0;
    std::cout << std::fixed << std::setprecision(2)
              << "  B=" << std::setw(2) << c.B << " ctx=" << std::setw(4) << c.ctx
              << " | L1_theory=" << std::setw(5) << l1
              << " | L2_opstream=" << std::setw(5) << l2
              << " | L3_sim=" << std::setw(5) << l3
              << " | Real_Graph=" << std::setw(5) << c.real_ms
              << " | err=" << std::showpos << err_pct << "%" << std::noshowpos << "\n";
    FINFER_CHECK(l1 < l2);
    FINFER_CHECK(std::fabs(err_pct) < 6.0);
  }

  // Ground-truth RTX 4060 Laptop CUDA-Graphed E2E prefill measurements (ms)
  struct PrefCase { uint32_t L; double real_graph_ms; double real_eager_ms; };
  std::vector<PrefCase> pref_cases = {
      {64, 12.55, 23.04}, {128, 13.54, 23.13}, {256, 21.83, 26.42},
      {512, 39.66, 46.74}, {1024, 76.15, 82.72}, {2048, 155.77, 165.72},
  };
  std::cout << "\n--- RTX 4060 Laptop Qwen3.5-0.8B BF16 Prefill (ms) ---\n";
  for (const auto& c : pref_cases) {
    finfer::ShapeCtx ctx{.tokens = c.L, .seqs = 1, .max_ctx = c.L, .kv_tokens_sum = c.L};
    double l1 = cm_theory.estimate_program_us(pref, ctx).total_us / 1000.0;
    double l2 = cm_zero_ovh.estimate_program_us(pref, ctx).total_us / 1000.0;
    double l3 = cm_cal.estimate_program_us(pref, ctx).total_us / 1000.0;
    double err_pct = (l3 - c.real_graph_ms) / c.real_graph_ms * 100.0;
    std::cout << std::fixed << std::setprecision(2)
              << "  L=" << std::setw(4) << c.L
              << " | L1_theory=" << std::setw(6) << l1
              << " | L2_opstream=" << std::setw(6) << l2
              << " | L3_sim=" << std::setw(6) << l3
              << " | Real_Graph=" << std::setw(6) << c.real_graph_ms
              << " | Real_Eager=" << std::setw(6) << c.real_eager_ms
              << " | err=" << std::showpos << err_pct << "%" << std::noshowpos << "\n";
    FINFER_CHECK(l1 < l2);
    FINFER_CHECK(std::fabs(err_pct) < 15.0);
  }
}
