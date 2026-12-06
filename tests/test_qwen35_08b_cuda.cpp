#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

#include "test_util.hpp"
#include "finfer/core/json.hpp"
#include "finfer/models/qwen35_08b_cuda.hpp"

namespace {

double compute_top20_kl(const std::vector<int32_t>& ref_ids, const std::vector<float>& ref_lp,
                        const std::vector<int32_t>& cand_ids, const std::vector<float>& cand_lp) {
  double kl = 0.0;
  double p_top_sum = 0.0, q_top_sum = 0.0;
  float cand_floor = cand_lp.back();
  for (size_t i = 0; i < ref_ids.size(); ++i) {
    double p = std::exp(static_cast<double>(ref_lp[i]));
    p_top_sum += p;
    float q_lp = cand_floor;
    for (size_t j = 0; j < cand_ids.size(); ++j) {
      if (cand_ids[j] == ref_ids[i]) {
        q_lp = cand_lp[j];
        break;
      }
    }
    q_top_sum += std::exp(static_cast<double>(q_lp));
    kl += p * (static_cast<double>(ref_lp[i]) - static_cast<double>(q_lp));
  }
  double p_rem = std::max(1e-12, 1.0 - p_top_sum);
  double q_rem = std::max(1e-12, 1.0 - q_top_sum);
  kl += p_rem * std::log(p_rem / q_rem);
  return std::max(0.0, kl);
}

}  // namespace

FINFER_TEST(qwen35_08b_cuda_matches_pytorch_oracle_baseline_and_optimized) {
  std::ifstream ifs(FINFER_SOURCE_DIR "/tests/fixtures/qwen35_08b_pytorch_oracle.json");
  FINFER_CHECK(static_cast<bool>(ifs));
  std::ostringstream oss;
  oss << ifs.rdbuf();
  auto parsed = finfer::parse_json(oss.str());
  FINFER_CHECK(parsed.ok());
  const auto& oracle = parsed.value();

  std::vector<int32_t> prompt_ids;
  for (const auto& v : oracle["prompt_ids"].as_array()) prompt_ids.push_back(static_cast<int32_t>(v.as_int()));
  const auto& steps = oracle["steps"].as_array();

  auto eng_res = finfer::cuda::Qwen35CudaEngine::load(
      "/home/lzy/models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors",
      0, /*max_seqs=*/8, /*max_ctx=*/1024, finfer::cuda::Qwen35KernelConfig::baseline());
  FINFER_CHECK(eng_res.ok());
  auto& eng = *eng_res.value();

  auto verify_cfg = [&](const char* label, finfer::cuda::Qwen35KernelConfig cfg) {
    eng.set_kernel_config(cfg);
    FINFER_CHECK(eng.reset_slot(0).ok());
    FINFER_CHECK(eng.prefill(0, prompt_ids, 0, true).ok());

    double kl_sum = 0.0;
    int exact_matches = 0;
    int pos = static_cast<int>(prompt_ids.size());
    for (size_t s = 0; s < steps.size(); ++s) {
      auto top_res = eng.read_top_logprobs(0);
      FINFER_CHECK(top_res.ok());
      int32_t ref_tok = static_cast<int32_t>(steps[s]["next_token"].as_int());
      std::vector<int32_t> ref_ids;
      std::vector<float> ref_lp;
      for (const auto& id : steps[s]["top_ids"].as_array()) ref_ids.push_back(static_cast<int32_t>(id.as_int()));
      for (const auto& lp : steps[s]["top_logprobs"].as_array()) ref_lp.push_back(static_cast<float>(lp.as_double()));
      double kl = compute_top20_kl(ref_ids, ref_lp, top_res.value().top_ids, top_res.value().top_logprobs);
      kl_sum += kl;
      if (top_res.value().next_token == ref_tok) ++exact_matches;
      // Teacher-force next token through CUDA-graphed decode_batch!
      FINFER_CHECK(eng.decode_batch({0}, {ref_tok}, {pos}).ok());
      ++pos;
    }
    double mean_kl = kl_sum / static_cast<double>(steps.size());
    double b1_ms = eng.bench_decode_us(1, 512, 15, 5) / 1000.0;
    std::cout << "[" << label << "] exact=" << exact_matches << "/" << steps.size()
              << " mean_KL=" << mean_kl << " B1_ctx512=" << b1_ms << " ms (" << (1000.0 / b1_ms)
              << " tok/s)\n";
    FINFER_CHECK_EQ(exact_matches, static_cast<int>(steps.size()));
    FINFER_CHECK(mean_kl < 5e-3);
    return b1_ms;
  };

  double base_ms = verify_cfg("baseline", finfer::cuda::Qwen35KernelConfig::baseline());
  double opt_ms = verify_cfg("optimized", finfer::cuda::Qwen35KernelConfig::optimized());
  std::cout << "Speedup baseline -> optimized: " << base_ms << " -> " << opt_ms << " ms ("
            << ((base_ms - opt_ms) / base_ms * 100.0) << "% faster)\n";
  FINFER_CHECK(opt_ms < base_ms);
}
