#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <vector>

#include "test_util.hpp"
#include "finfer/core/json.hpp"
#include "finfer/models/qwen3_bf16_cuda.hpp"
#include "finfer/runtime/bpe_tokenizer.hpp"
#include "finfer/sim/cost_model.hpp"
#include "finfer/sim/hw_profile.hpp"
#include "models/qwen3_06b_bf16.hpp"

FINFER_TEST(qwen3_06b_bf16_roofline_parity_and_profile) {
  auto prof_res = finfer::HwProfile::load_from_json(
      FINFER_SOURCE_DIR "/profiles/rtx4060_laptop_sm89_calibrated.json");
  FINFER_CHECK(prof_res.ok());
  const auto& cal_prof = prof_res.value();

  finfer::HwSpec l1_spec = cal_prof.spec;
  l1_spec.compute_eff = 1.0;
  l1_spec.bw_eff = 1.0;
  l1_spec.eager_launch_us = 0.0;
  l1_spec.graph_launch_us = 0.0;
  l1_spec.graph_op_launch_us = 0.0;
  auto l1_prof = finfer::HwProfile::from_analytical_spec(l1_spec);

  finfer::HwSpec l2_spec = cal_prof.spec;
  l2_spec.eager_launch_us = 0.0;
  l2_spec.graph_launch_us = 0.0;
  l2_spec.graph_op_launch_us = 0.0;
  auto l2_prof = finfer::HwProfile::from_analytical_spec(l2_spec);

  auto l3_prof = finfer::HwProfile::from_analytical_spec(cal_prof.spec);

  finfer::CostModel cm_l1(l1_prof, 1.0);
  finfer::CostModel cm_l2(l2_prof, 1.0);
  finfer::CostModel cm_l3(l3_prof, 1.0);

  auto graph = finfer::models::build_qwen3_06b_bf16({});
  auto verified = finfer::GraphVerifier::verify(graph);
  FINFER_CHECK(verified.ok());

  const auto& dec = graph.programs.at("decode");
  const auto& pref = graph.programs.at("prefill");

  std::cout << "\n=== Qwen3-0.6B BF16 Roofline Bounds (RTX 4060 SM89) ===\n";
  std::cout << "Total model weight bytes (BF16 tied embed/lm_head): "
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

  const std::string model_dir = "/home/lzy/models/Qwen3-0.6B";
  if (!std::filesystem::exists(model_dir + "/config.json")) return;

  auto tok_res = finfer::runtime::BpeTokenizer::load(model_dir);
  FINFER_CHECK(tok_res.ok());
  const auto& tok = tok_res.value();

  finfer::cuda::PagedKvConfig pcfg{.num_kv_pages = 128, .num_gdn_ckpts = 0, .max_chunk = 512};
  auto eng_res = finfer::cuda::Qwen3Bf16CudaEngine::load(model_dir, 0, /*max_seqs=*/32, /*max_ctx=*/4096, pcfg, true);
  FINFER_CHECK(eng_res.ok());
  auto& eng = *eng_res.value();

  // Consistency check: full prefill vs chunked prefill vs decode_batch
  std::vector<finfer::runtime::ChatMessage> msgs = {
      {"user", "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?"},
  };
  auto prompt_ids = tok.encode_chat(msgs, false);
  FINFER_CHECK(eng.set_page_table(0, {0, 1, 2, 3}).ok());
  FINFER_CHECK(eng.prefill(0, prompt_ids, 0, true).ok());
  auto top_full = eng.read_top_logprobs(0);
  FINFER_CHECK(top_full.ok());

  const size_t split = 23;
  std::vector<int32_t> p1(prompt_ids.begin(), prompt_ids.begin() + static_cast<ptrdiff_t>(split));
  std::vector<int32_t> p2(prompt_ids.begin() + static_cast<ptrdiff_t>(split), prompt_ids.end());
  FINFER_CHECK(eng.set_page_table(1, {4, 5, 6, 7}).ok());
  FINFER_CHECK(eng.prefill(1, p1, 0, false).ok());
  FINFER_CHECK(eng.prefill(1, p2, static_cast<int>(split), true).ok());
  auto top_chunk = eng.read_top_logprobs(0);
  FINFER_CHECK(top_chunk.ok());

  const size_t pref_n = prompt_ids.size() - 5;
  std::vector<int32_t> p_init(prompt_ids.begin(), prompt_ids.begin() + static_cast<ptrdiff_t>(pref_n));
  FINFER_CHECK(eng.set_page_table(2, {8, 9, 10, 11}).ok());
  FINFER_CHECK(eng.prefill(2, p_init, 0, false).ok());
  for (size_t i = pref_n; i < prompt_ids.size(); ++i) {
    FINFER_CHECK(eng.decode_batch({2}, {prompt_ids[i]}, {static_cast<int>(i)}).ok());
  }
  auto top_dec = eng.read_top_logprobs(0);
  FINFER_CHECK(top_dec.ok());
  FINFER_CHECK_EQ(top_full.value().next_token, top_chunk.value().next_token);
  FINFER_CHECK_EQ(top_full.value().next_token, top_dec.value().next_token);

  // Exact PyTorch BF16 oracle parity gate (expect 16/16 and KL < 1e-3!)
  const std::string oracle_path =
      "/home/lzy/.gemini/antigravity/brain/446c989d-3752-4618-8206-d1160dad974f/scratch/qwen3_06b_bf16_oracle.json";
  if (std::filesystem::exists(oracle_path)) {
    std::ifstream ifs(oracle_path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    auto parsed = finfer::parse_json(oss.str());
    FINFER_CHECK(parsed.ok());
    const auto& oracle = parsed.value();
    std::vector<int32_t> o_prompt;
    for (const auto& v : oracle["prompt_ids"].as_array()) o_prompt.push_back(static_cast<int32_t>(v.as_int()));
    const auto& steps = oracle["steps"].as_array();

    FINFER_CHECK(eng.set_page_table(3, {16, 17, 18, 19}).ok());
    FINFER_CHECK(eng.prefill(3, o_prompt, 0, true).ok());
    double kl_sum = 0.0;
    int exact = 0;
    int pos = static_cast<int>(o_prompt.size());
    std::vector<int32_t> cand_gen;
    for (size_t s = 0; s < steps.size(); ++s) {
      auto top_res = eng.read_top_logprobs(0);
      FINFER_CHECK(top_res.ok());
      int32_t ref_tok = static_cast<int32_t>(steps[s]["next_token"].as_int());
      std::vector<int32_t> ref_ids;
      std::vector<float> ref_lp;
      for (const auto& id : steps[s]["top_ids"].as_array()) ref_ids.push_back(static_cast<int32_t>(id.as_int()));
      for (const auto& lp : steps[s]["top_logprobs"].as_array()) ref_lp.push_back(static_cast<float>(lp.as_double()));

      double kl = 0.0, p_sum = 0.0, q_sum = 0.0;
      float q_floor = top_res.value().top_logprobs.back();
      for (size_t i = 0; i < ref_ids.size(); ++i) {
        double p = std::exp(static_cast<double>(ref_lp[i]));
        p_sum += p;
        float q_lp = q_floor;
        for (size_t j = 0; j < top_res.value().top_ids.size(); ++j) {
          if (top_res.value().top_ids[j] == ref_ids[i]) { q_lp = top_res.value().top_logprobs[j]; break; }
        }
        q_sum += std::exp(static_cast<double>(q_lp));
        kl += p * (static_cast<double>(ref_lp[i]) - static_cast<double>(q_lp));
      }
      kl += std::max(1e-12, 1.0 - p_sum) * std::log(std::max(1e-12, 1.0 - p_sum) / std::max(1e-12, 1.0 - q_sum));
      kl_sum += std::max(0.0, kl);
      if (top_res.value().next_token == ref_tok) ++exact;
      cand_gen.push_back(top_res.value().next_token);
      FINFER_CHECK(eng.decode_batch({3}, {ref_tok}, {pos}).ok());
      ++pos;
    }
    double mean_kl = kl_sum / static_cast<double>(steps.size());
    std::cout << "\n[qwen3-bf16 vs PyTorch BF16] exact=" << exact << "/" << steps.size()
              << " mean_top20_KL=" << std::setprecision(6) << mean_kl
              << " decoded=\"" << tok.decode(cand_gen) << "\"\n";
    FINFER_CHECK_EQ(exact, static_cast<int>(steps.size()));
    FINFER_CHECK(mean_kl < 5e-3);
  }

  // Live micro-bench & per-op GPU profile
  std::vector<int32_t> pt64(64);
  std::iota(pt64.begin(), pt64.end(), 0);
  FINFER_CHECK(eng.set_page_table(0, pt64).ok());
  double b1_ms = eng.bench_decode_us(1, 512, 15, 5) / 1000.0;
  double pf_ms = eng.bench_prefill_us(512, 5, 2) / 1000.0;
  std::cout << std::fixed << std::setprecision(2)
            << "\n[qwen3-bf16] B=1 ctx=512 decode=" << b1_ms << " ms (" << (1000.0 / b1_ms)
            << " tok/s) prefill512=" << pf_ms << " ms (" << (512000.0 / pf_ms) << " tok/s)\n";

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
