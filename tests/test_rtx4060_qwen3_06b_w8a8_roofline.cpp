#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <vector>

#include "test_util.hpp"
#include "finfer/models/qwen3_w8a8_cuda.hpp"
#include "finfer/sim/cost_model.hpp"
#include "finfer/sim/hw_profile.hpp"
#include "models/qwen3_06b_w8a8.hpp"

FINFER_TEST(rtx4060_qwen3_06b_w8a8_l1_l2_roofline_and_profile) {
  auto prof_res = finfer::HwProfile::load_from_json(
      FINFER_SOURCE_DIR "/profiles/rtx4060_laptop_sm89_calibrated.json");
  FINFER_CHECK(prof_res.ok());
  const auto& cal_prof = prof_res.value();

  // Level 1: Pure hardware theoretical ceiling (119.44 TOPS INT8 TC, 256.03 GB/s, 100% eff, 0 launch)
  finfer::HwSpec l1_spec = cal_prof.spec;
  l1_spec.compute_eff = 1.0;
  l1_spec.bw_eff = 1.0;
  l1_spec.eager_launch_us = 0.0;
  l1_spec.graph_launch_us = 0.0;
  l1_spec.graph_op_launch_us = 0.0;
  auto l1_prof = finfer::HwProfile::from_analytical_spec(l1_spec);

  // Level 2: Calibrated HW efficiency ceiling (94.8% TC eff, 88% BW eff, 0 launch/graph tax)
  finfer::HwSpec l2_spec = cal_prof.spec;
  l2_spec.eager_launch_us = 0.0;
  l2_spec.graph_launch_us = 0.0;
  l2_spec.graph_op_launch_us = 0.0;
  auto l2_prof = finfer::HwProfile::from_analytical_spec(l2_spec);

  // Level 3: Realistic CUDA Graph / Eager launch tax included
  auto l3_prof = finfer::HwProfile::from_analytical_spec(cal_prof.spec);

  finfer::CostModel cm_l1(l1_prof, 1.0);
  finfer::CostModel cm_l2(l2_prof, 1.0);
  finfer::CostModel cm_l3(l3_prof, 1.0);

  auto graph = finfer::models::build_qwen3_06b_w8a8({});
  auto verified = finfer::GraphVerifier::verify(graph);
  FINFER_CHECK(verified.ok());

  const auto& dec = graph.programs.at("decode");
  const auto& pref = graph.programs.at("prefill");

  std::cout << "\n=== Qwen3-0.6B W8A8+QuaRot(56 R3/R4)+KV8-Block[16,64] Roofline Bounds (RTX 4060 SM89) ===\n";
  std::cout << "Total model weight bytes (BF16 embed + INT8 197/197 linears): "
            << std::fixed << std::setprecision(2)
            << (static_cast<double>(verified.value().total_weight_bytes) / 1e6) << " MB\n";

  std::cout << "\n--- Decode L1 / L2 / L3 Bounds (ms & tok/s) ---\n";
  struct DecShape { uint32_t B; uint32_t ctx; };
  std::vector<DecShape> dshapes = {{1, 512}, {1, 2048}, {8, 512}, {16, 512}, {32, 512}, {32, 2048}};
  for (const auto& s : dshapes) {
    finfer::ShapeCtx ctx{.tokens = s.B, .seqs = s.B, .max_ctx = s.ctx, .kv_tokens_sum = static_cast<uint64_t>(s.B) * s.ctx};
    double l1 = cm_l1.estimate_program_us(dec, ctx).total_us / 1000.0;
    double l2 = cm_l2.estimate_program_us(dec, ctx).total_us / 1000.0;
    double l3 = cm_l3.estimate_program_us(dec, ctx).total_us / 1000.0;
    std::cout << "  B=" << std::setw(2) << s.B << " ctx=" << std::setw(4) << s.ctx
              << " | L1=" << std::setw(5) << l1 << "ms (" << std::setw(6) << (s.B * 1000.0 / l1) << " tok/s)"
              << " | L2=" << std::setw(5) << l2 << "ms (" << std::setw(6) << (s.B * 1000.0 / l2) << " tok/s)"
              << " | L3=" << std::setw(5) << l3 << "ms (" << std::setw(6) << (s.B * 1000.0 / l3) << " tok/s)\n";
    FINFER_CHECK(l1 < l2 && l2 < l3);
  }

  std::cout << "\n--- Prefill L1 / L2 / L3 Bounds (ms & tok/s) ---\n";
  struct PrefShape { uint32_t L; uint32_t kv_total; };
  std::vector<PrefShape> pshapes = {{512, 512}, {512, 2560}, {512, 3584}, {2048, 2048}, {4096, 4096}};
  for (const auto& s : pshapes) {
    finfer::ShapeCtx ctx{.tokens = s.L, .seqs = 1, .max_ctx = s.kv_total, .kv_tokens_sum = s.kv_total};
    double l1 = cm_l1.estimate_program_us(pref, ctx).total_us / 1000.0;
    double l2 = cm_l2.estimate_program_us(pref, ctx).total_us / 1000.0;
    double l3 = cm_l3.estimate_program_us(pref, ctx).total_us / 1000.0;
    std::cout << "  L=" << std::setw(4) << s.L << " kv=" << std::setw(4) << s.kv_total
              << " | L1=" << std::setw(6) << l1 << "ms (" << std::setw(8) << (s.L * 1000.0 / l1) << " tok/s)"
              << " | L2=" << std::setw(6) << l2 << "ms (" << std::setw(8) << (s.L * 1000.0 / l2) << " tok/s)"
              << " | L3=" << std::setw(6) << l3 << "ms (" << std::setw(8) << (s.L * 1000.0 / l3) << " tok/s)\n";
    FINFER_CHECK(l1 < l2 && l2 < l3);
  }

  // Live GPU per-op attribution if checkpoint exists
  const std::string ckpt = "/home/lzy/QuanTools/runs/qwen3_06b/final_w8a8_gptq_math_quarot_kv8/output";
  if (std::filesystem::exists(ckpt + "/config.json")) {
    finfer::cuda::PagedKvConfig pcfg{.num_kv_pages = 128, .num_gdn_ckpts = 0, .max_chunk = 512};
    auto eng_res = finfer::cuda::Qwen3W8A8CudaEngine::load(ckpt, 0, /*max_seqs=*/32, /*max_ctx=*/4096, pcfg, true);
    FINFER_CHECK(eng_res.ok());
    auto& eng = *eng_res.value();

    auto print_bd = [](const char* title, const finfer::cuda::OpBreakdown& bd) {
      std::vector<std::pair<std::string, double>> sorted(bd.op_us.begin(), bd.op_us.end());
      std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
      std::cout << "\n--- Live GPU Profile: " << title << " (total=" << (bd.total_us / 1000.0) << " ms) ---\n";
      for (const auto& [n, u] : sorted) {
        std::cout << "  " << std::left << std::setw(22) << n << std::right
                  << std::setw(8) << (u / 1000.0) << " ms (" << std::setw(5) << (u / bd.total_us * 100.0) << "%)\n";
      }
    };
    print_bd("Prefill L=512 start=0 (ctx=512)", eng.profile_prefill_ops(512, 0));
    print_bd("Prefill L=512 start=2048 (ctx=2560)", eng.profile_prefill_ops(512, 2048));
    print_bd("Decode B=1 ctx=512", eng.profile_decode_ops(1, 512));
    print_bd("Decode B=32 ctx=512", eng.profile_decode_ops(32, 512));
  }
}
