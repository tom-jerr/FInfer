#include <memory>

#include "test_util.hpp"
#include "finfer/sim/cost_model.hpp"
#include "finfer/sim/parallel_advisor.hpp"

FINFER_TEST(cost_model_interpolates_calibrated_table_and_falls_back_to_roofline) {
  // Pinning Review Focus #5: calibrated log-linear interpolation + smooth Roofline fallback
  auto prof = finfer::HwProfile::parse_json_str(R"({
    "name": "test-gpu",
    "vram_gb": 24,
    "peak_bf16_tflops": 100,
    "hbm_bw_gbps": 1000,
    "compute_eff": 1.0,
    "bw_eff": 1.0,
    "eager_launch_us": 5.0,
    "calibrated_tables": {
      "gemm:bf16": [{"x": 1, "us": 10.0}, {"x": 16, "us": 40.0}]
    }
  })");
  FINFER_CHECK(prof.ok());
  finfer::CostModel cm(prof.value(), /*moe_gamma=*/1.0);

  finfer::OpNode gemm;
  gemm.name = "proj";
  gemm.kind = finfer::OpKind::Gemm;
  gemm.cost.compute_dtype = finfer::DType::BF16;
  gemm.cost.flops_per_token = 1e9;
  gemm.cost.weight_bytes = 10000000;  // 10 MB -> 10 us at 1000 GB/s

  // M=4 is geometric midpoint of [1, 16] -> sqrt(10 * 40) = 20.0 us
  auto interp = cm.estimate_op_us(gemm, {.tokens = 4, .seqs = 4}, /*graph_mode=*/true);
  FINFER_CHECK(interp.used_calibration);
  FINFER_CHECK_NEAR(interp.total_us, 20.0, 1e-6);

  // M=128 is outside calibrated range [1, 16] -> falls back to analytical Roofline!
  auto roof = cm.estimate_op_us(gemm, {.tokens = 128, .seqs = 128}, /*graph_mode=*/false);
  FINFER_CHECK(!roof.used_calibration);
  // compute = 128e9 / (100 * 1e6) = 1280 us; mem = 10e6 / (1000 * 1e3) = 10 us; + 5 us launch = 1285 us
  FINFER_CHECK_NEAR(roof.total_us, 1285.0, 1e-6);
}

FINFER_TEST(parallel_advisor_prunes_oom_and_ranks_feasible_strategies) {
  // Pinning Review Focus #5: 20 GiB MoE model on 8 GiB cards -> world_size=1,2 pruned OOM; 4,8 feasible
  finfer::HwSpec small_8gb;
  small_8gb.name = "8gb-card";
  small_8gb.vram_bytes = 8ull * (1ull << 30);
  small_8gb.comm_reserve_bytes = 1ull * (1ull << 30);
  auto prof = finfer::HwProfile::from_analytical_spec(small_8gb);

  finfer::ModelGraphBuilder b("moe_20gb", {});
  b.add_state(finfer::StateDesc::paged("kv", 2048, 16));
  // 20 GiB routed experts in U8 elements
  auto w = b.add_buffer("experts", finfer::DType::U8, finfer::BufferKind::Weight,
                        20ull * (1ull << 30), finfer::WeightRole::RoutedExpert);
  auto x = b.add_buffer("x", finfer::DType::BF16, finfer::BufferKind::Input, 4096);
  b.add_program("decode", true, 64, 64);
  finfer::OpNode op;
  op.name = "moe_gemm";
  op.kind = finfer::OpKind::GroupedGemm;
  op.reads = {{x, finfer::DType::BF16}, {w, finfer::DType::U8}};
  op.cost.weight_bytes = 20ull * (1ull << 30);
  op.cost.flops_per_token = 6e9;
  op.cost.is_moe_routed = true;
  op.variants = {{finfer::WhenPredicate{}, std::make_shared<finfer::StubKernelImpl>("moe")}};
  b.add_op("decode", std::move(op));

  auto recs = finfer::ParallelAdvisor::recommend(b.build(), prof,
                                                 {.max_world_size = 8, .max_tpot_ms = 50.0, .target_ctx = 1024});
  FINFER_CHECK(!recs.empty());
  FINFER_CHECK(recs.front().feasible);
  FINFER_CHECK(recs.front().config.world_size >= 4u);
  for (const auto& c : recs) {
    if (c.config.world_size <= 2u) FINFER_CHECK(!c.feasible);
  }
}
