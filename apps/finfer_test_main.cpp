#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "finfer/core/json.hpp"
#include "finfer/models/qwen35_08b_cuda.hpp"

namespace {

finfer::cuda::Qwen35KernelConfig parse_cfg(const std::string& name) {
  auto c = finfer::cuda::Qwen35KernelConfig::baseline();
  if (name == "baseline") return c;
  if (name == "fused_norm") { c.fuse_residual_rmsnorm = true; return c; }
  if (name == "gdn_smem" || name == "gdn_opt") { c.gdn_smem_splitv = true; return c; }
  if (name == "attn_splitkv") { c.attn_split_kv = true; return c; }
  if (name == "argmax_fast") { c.argmax_fast = true; return c; }
  if (name == "lm_head_b1" || name == "lm_head_vec") { c.lm_head_vec_gemv = true; return c; }
  if (name == "round2") return finfer::cuda::Qwen35KernelConfig::round2();
  if (name == "r2_chunk") { auto r = finfer::cuda::Qwen35KernelConfig::round2(); r.gdn_chunk_wy = true; return r; }
  if (name == "r3_gemv1_lt") { auto r = finfer::cuda::Qwen35KernelConfig::optimized(); r.small_batch_gemv_max_b = 1; return r; }
  if (name == "optimized" || name == "all") return finfer::cuda::Qwen35KernelConfig::optimized();
  return c;
}

double top20_kl(const std::vector<int32_t>& r_ids, const std::vector<float>& r_lp,
                const std::vector<int32_t>& c_ids, const std::vector<float>& c_lp) {
  double kl = 0.0, p_sum = 0.0, q_sum = 0.0;
  float q_floor = c_lp.empty() ? -20.0f : c_lp.back();
  for (size_t i = 0; i < r_ids.size(); ++i) {
    double p = std::exp(static_cast<double>(r_lp[i]));
    p_sum += p;
    float q_lp = q_floor;
    for (size_t j = 0; j < c_ids.size(); ++j) {
      if (c_ids[j] == r_ids[i]) { q_lp = c_lp[j]; break; }
    }
    q_sum += std::exp(static_cast<double>(q_lp));
    kl += p * (static_cast<double>(r_lp[i]) - static_cast<double>(q_lp));
  }
  double p_rem = std::max(1e-12, 1.0 - p_sum);
  double q_rem = std::max(1e-12, 1.0 - q_sum);
  kl += p_rem * std::log(p_rem / q_rem);
  return std::max(0.0, kl);
}

// Curated multi-prompt evaluation set (short + long L=96 crossing chunk boundary) for e2e-logits verification.
std::vector<std::vector<int32_t>> default_prompts() {
  std::vector<int32_t> long_prompt;
  const std::vector<int32_t> seg = {760, 6511, 314, 9338, 369, 11751, 13, 198};
  for (int i = 0; i < 12; ++i) long_prompt.insert(long_prompt.end(), seg.begin(), seg.end());  // 96 tokens
  return {
      {760, 6511, 314, 9338, 369},                                       // "The capital of France is"
      {1986, 374, 264, 1273, 315, 4522, 10845, 304, 279, 1879, 13},      // technical sentence
      {40, 1079, 264, 15235, 17847, 13, 358, 646, 1492, 498, 448, 220},  // assistant prompt
      {755, 760, 220, 17, 15, 17, 21, 3272, 11, 279, 1429, 315, 15235},  // numeric + prose
      long_prompt,                                                       // 96 tokens -> exercises chunked WY GDN (64+32)
  };
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage:\n"
              << "  finfer-test record --weights <st> --out <base.json> [--config baseline] [--steps 16]\n"
              << "  finfer-test test   --weights <st> --reference <base.json> --config <cand> [--kl <nats>]\n";
    return 2;
  }
  std::string cmd = argv[1];
  std::string weights = "/home/lzy/models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors";
  std::string out_path, ref_path;
  std::string config_name = "baseline";
  int steps = 16;
  int gpu = 0;
  double kl_override = -1.0;

  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--weights" && i + 1 < argc) weights = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    else if (a == "--reference" && i + 1 < argc) ref_path = argv[++i];
    else if (a == "--config" && i + 1 < argc) config_name = argv[++i];
    else if (a == "--steps" && i + 1 < argc) steps = std::stoi(argv[++i]);
    else if (a == "--gpu" && i + 1 < argc) gpu = std::stoi(argv[++i]);
    else if (a == "--kl" && i + 1 < argc) kl_override = std::stod(argv[++i]);
  }

  auto eng_res = finfer::cuda::Qwen35CudaEngine::load(weights, gpu, /*max_seqs=*/8, /*max_ctx=*/1024,
                                                      parse_cfg(config_name));
  if (!eng_res.ok()) {
    std::cerr << "Load failed: " << eng_res.status().message << "\n";
    return 2;
  }
  auto& eng = *eng_res.value();

  if (cmd == "record") {
    auto prompts = default_prompts();
    finfer::JsonValue::Array rows;
    std::vector<std::vector<int32_t>> gen_outputs(prompts.size());
    std::vector<std::vector<finfer::cuda::TopLogprobs>> rec_tops(prompts.size());

    // 1. Greedy generate at B=1 and record top-20 logprobs
    for (size_t r = 0; r < prompts.size(); ++r) {
      eng.reset_slot(0);
      eng.prefill(0, prompts[r], 0, true);
      int pos = static_cast<int>(prompts[r].size());
      for (int s = 0; s < steps; ++s) {
        auto top = eng.read_top_logprobs(0).value();
        rec_tops[r].push_back(top);
        gen_outputs[r].push_back(top.next_token);
        if (s + 1 < steps) {
          eng.decode_batch({0}, {top.next_token}, {pos++});
        }
      }
    }

    // 2. Replay baseline against its OWN tokens in a different batch size (B=2) to measure cross-batch noise floor!
    std::vector<double> row_noise_means;
    for (size_t r = 0; r < prompts.size(); r += 2) {
      size_t r2 = std::min(r + 1, prompts.size() - 1);
      eng.reset_slot(0);
      eng.reset_slot(1);
      eng.prefill(0, prompts[r], 0, true);
      auto p0 = eng.read_top_logprobs(0).value();
      eng.prefill(1, prompts[r2], 0, true);
      auto p1 = eng.read_top_logprobs(0).value();

      double k0 = top20_kl(rec_tops[r][0].top_ids, rec_tops[r][0].top_logprobs, p0.top_ids, p0.top_logprobs);
      double k1 = top20_kl(rec_tops[r2][0].top_ids, rec_tops[r2][0].top_logprobs, p1.top_ids, p1.top_logprobs);
      int pos0 = static_cast<int>(prompts[r].size());
      int pos1 = static_cast<int>(prompts[r2].size());
      for (int s = 1; s < steps; ++s) {
        eng.decode_batch({0, 1}, {gen_outputs[r][s - 1], gen_outputs[r2][s - 1]}, {pos0++, pos1++});
        auto t0 = eng.read_top_logprobs(0).value();
        auto t1 = eng.read_top_logprobs(1).value();
        k0 += top20_kl(rec_tops[r][s].top_ids, rec_tops[r][s].top_logprobs, t0.top_ids, t0.top_logprobs);
        k1 += top20_kl(rec_tops[r2][s].top_ids, rec_tops[r2][s].top_logprobs, t1.top_ids, t1.top_logprobs);
      }
      row_noise_means.push_back(k0 / steps);
      if (r2 != r) row_noise_means.push_back(k1 / steps);
    }

    double noise_mean = 0.0;
    for (double x : row_noise_means) noise_mean += x;
    noise_mean /= static_cast<double>(row_noise_means.size());
    double var = 0.0;
    for (double x : row_noise_means) var += (x - noise_mean) * (x - noise_mean);
    double noise_se = (row_noise_means.size() > 1)
                          ? std::sqrt(var / (row_noise_means.size() * (row_noise_means.size() - 1)))
                          : 0.0;

    for (size_t r = 0; r < prompts.size(); ++r) {
      finfer::JsonValue::Object ro;
      finfer::JsonValue::Array pa, oa, sa;
      for (int32_t x : prompts[r]) pa.emplace_back(static_cast<int64_t>(x));
      for (int32_t x : gen_outputs[r]) oa.emplace_back(static_cast<int64_t>(x));
      for (int s = 0; s < steps; ++s) {
        finfer::JsonValue::Object so;
        finfer::JsonValue::Array ia, lpa;
        for (int32_t id : rec_tops[r][s].top_ids) ia.emplace_back(static_cast<int64_t>(id));
        for (float lp : rec_tops[r][s].top_logprobs) lpa.emplace_back(static_cast<double>(lp));
        so["next_token"] = static_cast<int64_t>(rec_tops[r][s].next_token);
        so["top_ids"] = std::move(ia);
        so["top_logprobs"] = std::move(lpa);
        sa.emplace_back(std::move(so));
      }
      ro["prompt"] = std::move(pa);
      ro["output"] = std::move(oa);
      ro["steps"] = std::move(sa);
      rows.emplace_back(std::move(ro));
    }

    finfer::JsonValue::Object root;
    root["producer"] = config_name;
    root["noise_mean_kl"] = noise_mean;
    root["noise_se"] = noise_se;
    root["rows"] = std::move(rows);
    std::ofstream ofs(out_path);
    ofs << finfer::dump_json(finfer::JsonValue(std::move(root)), 2) << "\n";
    std::cout << std::scientific << std::setprecision(2)
              << "recorded  " << prompts.size() << " rows x " << steps << " steps · noise=" << noise_mean
              << " ± " << noise_se << " -> " << out_path << "\n";
    return 0;
  }

  if (cmd == "test") {
    std::ifstream ifs(ref_path);
    if (!ifs) {
      std::cerr << "Failed to open reference: " << ref_path << "\n";
      return 2;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    auto parsed = finfer::parse_json(oss.str());
    if (!parsed.ok()) return 2;
    const auto& ref = parsed.value();
    const double noise_mean = ref["noise_mean_kl"].as_double();
    const double noise_se = ref["noise_se"].as_double();
    const auto& rows = ref["rows"].as_array();

    std::vector<double> all_kls, row_means;
    int total_flips = 0;
    double max_regret = 0.0;

    for (const auto& ro : rows) {
      std::vector<int32_t> prompt, output;
      for (const auto& x : ro["prompt"].as_array()) prompt.push_back(static_cast<int32_t>(x.as_int()));
      for (const auto& x : ro["output"].as_array()) output.push_back(static_cast<int32_t>(x.as_int()));
      const auto& ref_steps = ro["steps"].as_array();

      eng.reset_slot(0);
      eng.prefill(0, prompt, 0, true);
      int pos = static_cast<int>(prompt.size());
      double rsum = 0.0;
      for (size_t s = 0; s < ref_steps.size(); ++s) {
        auto top = eng.read_top_logprobs(0).value();
        std::vector<int32_t> r_ids;
        std::vector<float> r_lp;
        for (const auto& id : ref_steps[s]["top_ids"].as_array()) r_ids.push_back(static_cast<int32_t>(id.as_int()));
        for (const auto& lp : ref_steps[s]["top_logprobs"].as_array()) r_lp.push_back(static_cast<float>(lp.as_double()));
        double kl = top20_kl(r_ids, r_lp, top.top_ids, top.top_logprobs);
        all_kls.push_back(kl);
        rsum += kl;
        int32_t ref_tok = static_cast<int32_t>(ref_steps[s]["next_token"].as_int());
        if (top.next_token != ref_tok) {
          ++total_flips;
          float ref_lp_of_cand = r_lp.back();
          for (size_t j = 0; j < r_ids.size(); ++j) {
            if (r_ids[j] == top.next_token) { ref_lp_of_cand = r_lp[j]; break; }
          }
          double regret = std::max(0.0, static_cast<double>(r_lp[0] - ref_lp_of_cand));
          if (regret > max_regret) max_regret = regret;
        }
        if (s + 1 < ref_steps.size()) {
          eng.decode_batch({0}, {output[s]}, {pos++});
        }
      }
      row_means.push_back(rsum / static_cast<double>(ref_steps.size()));
    }

    double mean_kl = 0.0;
    for (double x : all_kls) mean_kl += x;
    mean_kl /= std::max<size_t>(1, all_kls.size());
    std::sort(all_kls.begin(), all_kls.end());
    double med_kl = all_kls[all_kls.size() / 2];
    double p99_kl = all_kls[static_cast<size_t>(all_kls.size() * 0.99)];

    double var = 0.0;
    for (double x : row_means) var += (x - mean_kl) * (x - mean_kl);
    double cand_se = (row_means.size() > 1)
                         ? std::sqrt(var / (row_means.size() * (row_means.size() - 1)))
                         : 0.0;
    // Bar: baseline cross-batch noise + 3*SE (with minimum bf16 rounding floor 1e-3 when noise==0)
    double bar = (kl_override > 0.0) ? kl_override : std::max(1e-3, noise_mean + 3.0 * std::max(noise_se, cand_se));
    bool pass = (mean_kl <= bar) && (max_regret < 0.5);

    std::cout << std::scientific << std::setprecision(2)
              << "kl        mean " << mean_kl << " · median " << med_kl << " · p99 " << p99_kl << "\n"
              << "flips     " << total_flips << "/" << all_kls.size() << " · max_regret " << std::fixed
              << std::setprecision(3) << max_regret << " nats\n"
              << (pass ? "PASS      " : "FAIL      ") << std::scientific << std::setprecision(2)
              << "mean KL " << mean_kl << (pass ? " <= " : " > ") << "bar " << bar
              << " (noise " << noise_mean << " + 3*SE) over " << all_kls.size() << " scored positions\n";
    return pass ? 0 : 1;
  }

  return 2;
}
