#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

#include "test_util.hpp"
#include "finfer/sim/cost_model.hpp"
#include "finfer/sim/hw_profile.hpp"
#include "finfer/sim/parallel_advisor.hpp"
#include "models/qwen4_35b_a3b_fp8.hpp"

using finfer::ParallelConfig;
using finfer::ParallelCandidate;
using finfer::ShapeCtx;
using finfer::models::Qwen4SimOptions;
using finfer::models::build_qwen4_35b_a3b_fp8;

namespace {

constexpr uint64_t kNgramTableBytes = 128ull * 1250028ull * 128ull;

ParallelConfig tp2_ep2() {
  return ParallelConfig{/*world_size=*/2, /*attn_tp=*/2, /*attn_dp=*/1, /*dcp=*/1,
                        /*moe_ep=*/2, /*moe_tp=*/1, /*pp=*/1, finfer::OverlapMode::None};
}

ShapeCtx decode_ctx(uint32_t batch, uint32_t ctx) {
  return ShapeCtx{.tokens = batch,
                  .seqs = batch,
                  .max_ctx = ctx,
                  .kv_tokens_sum = static_cast<uint64_t>(batch) * ctx};
}

}  // namespace

FINFER_TEST(rtx4090_qwen4_35b_tp2_ep2_matches_vllm_decode) {
  auto prof_res = finfer::HwProfile::load_from_json(
      FINFER_SOURCE_DIR "/profiles/rtx4090_2x_sm89_qwen4_vllm.json");
  FINFER_CHECK(prof_res.ok());
  const auto& prof = prof_res.value();
  finfer::CostModel cm(prof);

  auto graph = build_qwen4_35b_a3b_fp8(tp2_ep2());
  auto verified = finfer::GraphVerifier::verify(graph);
  FINFER_CHECK(verified.ok());
  const auto& dec = graph.programs.at("decode");
  const auto& pref = graph.programs.at("prefill");

  // Ground-truth vLLM 0.1.dev26393 (TP=2 + EP=2, full features, breakable CUDA graph) on 2x RTX 4090.
  // Pure steady-state decode step (prompt=64, 128 generated tokens, median ITL).
  struct DecCase { uint32_t B; double real_ms; };
  const std::vector<DecCase> dec_cases = {{1, 6.78}, {2, 8.23}, {4, 9.21}, {8, 11.24}};
  std::cout << "\n--- 2x RTX 4090 Qwen4-35B-A3B-FP8 decode step (ms) ---\n";
  for (const auto& c : dec_cases) {
    const auto ctx = decode_ctx(c.B, 64);
    const auto est = cm.estimate_program_us(dec, ctx);
    const double sim_ms = est.total_us / 1000.0;
    const double err_pct = (sim_ms - c.real_ms) / c.real_ms * 100.0;
    std::cout << std::fixed << std::setprecision(2) << "  B=" << std::setw(2) << c.B
              << " | L2_op=" << std::setw(5) << (est.l2_us / 1000.0)
              << " | sim=" << std::setw(5) << sim_ms << " | vLLM=" << std::setw(5) << c.real_ms
              << " | err=" << std::showpos << err_pct << "%" << std::noshowpos << "\n";
    FINFER_CHECK(est.l2_us < est.total_us);
    FINFER_CHECK(std::fabs(err_pct) < 8.0);
  }

  // vLLM prefill TTFT at 2048 tokens is dominated by eager TP all-reduces (no CUDA-graph capture
  // across collectives) and Qwen4 prefill kernels. Keep a loose gate; the decode calibration above
  // is the regression-sensitive one.
  const auto pref_est = cm.estimate_program_us(
      pref, ShapeCtx{.tokens = 2048, .seqs = 1, .max_ctx = 2048, .kv_tokens_sum = 2048});
  const double pref_ms = pref_est.total_us / 1000.0;
  const double pref_err_pct = (pref_ms - 142.54) / 142.54 * 100.0;
  std::cout << "  prefill L=2048 | sim=" << std::setprecision(1) << pref_ms
            << " ms | vLLM TTFT=142.5 ms | err=" << std::showpos << pref_err_pct << "%"
            << std::noshowpos << "\n";
  FINFER_CHECK(std::fabs(pref_err_pct) < 35.0);
}

FINFER_TEST(rtx4090_qwen4_35b_ngram_host_prefetch_is_hidden) {
  const auto prof = finfer::HwProfile::load_from_json(
      FINFER_SOURCE_DIR "/profiles/rtx4090_2x_sm89_qwen4_vllm.json");
  FINFER_CHECK(prof.ok());
  finfer::CostModel cm(prof.value());

  const auto graph = build_qwen4_35b_a3b_fp8(tp2_ep2());
  FINFER_CHECK_EQ(graph.host_resident_bytes, kNgramTableBytes);
  const auto& dec = graph.programs.at("decode");
  const auto est = cm.estimate_program_us(dec, decode_ctx(8, 64));

  // 16 n-gram heads * 128 B = 2 KiB/token, TP-sharded across 2 ranks -> 1 KiB/token/rank.
  // 8 tokens = 8 KiB host read, ~19 us latency-bound, overlapped under layer compute.
  double io_us = 0.0;
  for (const auto& op : dec.ops) {
    if (op.cost.host_bytes_per_token == 0) continue;
    io_us += cm.estimate_op_us(op, decode_ctx(8, 64), dec.graph_enabled).io_us;
  }
  FINFER_CHECK(io_us > 10.0);
  FINFER_CHECK(est.overlapped_us > 0.8 * io_us);

  // Placing the 19.07 GiB table on HBM is not viable: per-rank HBM weights already use ~17.6 GiB.
  Qwen4SimOptions device_opts;
  device_opts.ngram_host_offload = false;
  const auto device_graph = build_qwen4_35b_a3b_fp8(tp2_ep2(), device_opts);
  FINFER_CHECK_EQ(device_graph.host_resident_bytes, 0ull);
  auto device_verified = finfer::GraphVerifier::verify(device_graph);
  FINFER_CHECK(device_verified.ok());
  auto host_verified = finfer::GraphVerifier::verify(graph);
  FINFER_CHECK(host_verified.ok());
  FINFER_CHECK(device_verified.value().total_weight_bytes >
               host_verified.value().total_weight_bytes + 9ull * (1ull << 30));
}

FINFER_TEST(rtx4090_qwen4_35b_plan_picks_tp2_with_host_ngram) {
  const auto prof = finfer::HwProfile::load_from_json(
      FINFER_SOURCE_DIR "/profiles/rtx4090_2x_sm89_qwen4_vllm.json");
  FINFER_CHECK(prof.ok());
  auto recs = finfer::ParallelAdvisor::recommend(
      [](const ParallelConfig& cfg) { return build_qwen4_35b_a3b_fp8(cfg); }, prof.value(),
      {.max_world_size = 2, .max_tpot_ms = 50.0, .target_ctx = 4096});
  bool found_2card = false;
  for (const auto& c : recs) {
    if (c.config.world_size == 1) FINFER_CHECK(!c.feasible);
    if (c.config == tp2_ep2()) {
      found_2card = c.feasible;
      FINFER_CHECK(c.host_bytes_per_rank > 9ull * (1ull << 30));
      FINFER_CHECK(c.host_bytes_per_rank < 10ull * (1ull << 30));
    }
  }
  FINFER_CHECK(found_2card);
}
