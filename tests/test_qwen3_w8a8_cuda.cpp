#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

#include "test_util.hpp"
#include "finfer/core/json.hpp"
#include "finfer/models/qwen3_w8a8_cuda.hpp"
#include "finfer/runtime/bpe_tokenizer.hpp"

FINFER_TEST(qwen3_w8a8_cuda_load_and_prefill_decode_consistency) {
  const std::string model_dir = "/home/lzy/QuanTools/runs/qwen3_06b/final_w8a8_quarot_kv8_block/output";
  if (!std::filesystem::exists(model_dir + "/config.json")) {
    std::cout << "[skip] QuanTools checkpoint not found at " << model_dir << "\n";
    return;
  }

  auto tok_res = finfer::runtime::BpeTokenizer::load(model_dir);
  FINFER_CHECK(tok_res.ok());
  const auto& tok = tok_res.value();
  FINFER_CHECK_EQ(tok.eos_id(), 151643);
  FINFER_CHECK_EQ(tok.im_end_id(), 151645);
  FINFER_CHECK(tok.is_stop_token(151643));
  FINFER_CHECK(tok.is_stop_token(151645));

  finfer::cuda::PagedKvConfig pcfg{.num_kv_pages = 64, .num_gdn_ckpts = 0, .max_chunk = 512};
  auto eng_res = finfer::cuda::Qwen3W8A8CudaEngine::load(model_dir, 0, /*max_seqs=*/4, /*max_ctx=*/1024, pcfg, true);
  if (!eng_res.ok()) {
    std::cerr << "load failed: " << eng_res.status().message << "\n";
  }
  FINFER_CHECK(eng_res.ok());
  auto& eng = *eng_res.value();
  FINFER_CHECK_EQ(eng.num_r3_layers(), 28);
  FINFER_CHECK_EQ(eng.num_r4_layers(), 28);

  // Prompt spanning > 2 KV time blocks (>32 tokens) so 2D per-block [16, 64] rescaling is exercised.
  std::vector<finfer::runtime::ChatMessage> msgs = {
      {"user", "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?"},
  };
  auto prompt_ids = tok.encode_chat(msgs, /*enable_thinking=*/false);
  FINFER_CHECK(prompt_ids.size() > 40);

  // Path A: single-shot full prefill on slot 0
  FINFER_CHECK(eng.set_page_table(0, {0, 1, 2, 3}).ok());
  FINFER_CHECK(eng.prefill(0, prompt_ids, 0, true).ok());
  auto top_full = eng.read_top_logprobs(0);
  FINFER_CHECK(top_full.ok());

  // Path B: chunked prefill (split across non-16-aligned boundary: 23 tokens + rest) on slot 1
  const size_t split = 23;
  std::vector<int32_t> p1(prompt_ids.begin(), prompt_ids.begin() + static_cast<ptrdiff_t>(split));
  std::vector<int32_t> p2(prompt_ids.begin() + static_cast<ptrdiff_t>(split), prompt_ids.end());
  FINFER_CHECK(eng.set_page_table(1, {4, 5, 6, 7}).ok());
  FINFER_CHECK(eng.prefill(1, p1, 0, false).ok());
  FINFER_CHECK(eng.prefill(1, p2, static_cast<int>(split), true).ok());
  auto top_chunk = eng.read_top_logprobs(0);
  FINFER_CHECK(top_chunk.ok());

  // Path C: prefill all but last 5 tokens, then step token-by-token through CUDA-graphed decode_batch on slot 2
  const size_t pref_n = prompt_ids.size() - 5;
  std::vector<int32_t> p_init(prompt_ids.begin(), prompt_ids.begin() + static_cast<ptrdiff_t>(pref_n));
  FINFER_CHECK(eng.set_page_table(2, {8, 9, 10, 11}).ok());
  FINFER_CHECK(eng.prefill(2, p_init, 0, false).ok());
  for (size_t i = pref_n; i < prompt_ids.size(); ++i) {
    FINFER_CHECK(eng.decode_batch({2}, {prompt_ids[i]}, {static_cast<int>(i)}).ok());
  }
  auto top_dec = eng.read_top_logprobs(0);
  FINFER_CHECK(top_dec.ok());

  std::cout << "[qwen3-w8a8] prompt_len=" << prompt_ids.size()
            << " full_tok=" << top_full.value().next_token
            << " chunk_tok=" << top_chunk.value().next_token
            << " dec_tok=" << top_dec.value().next_token << "\n";
  FINFER_CHECK_EQ(top_full.value().next_token, top_chunk.value().next_token);
  FINFER_CHECK_EQ(top_full.value().next_token, top_dec.value().next_token);

  // Verify batched decode (B=2) matches single decode
  FINFER_CHECK(eng.decode_batch({0, 1}, {top_full.value().next_token, top_chunk.value().next_token},
                                {static_cast<int>(prompt_ids.size()), static_cast<int>(prompt_ids.size())})
                   .ok());
  auto ids_b2 = eng.read_argmax_batch(2);
  FINFER_CHECK(ids_b2.ok());
  FINFER_CHECK_EQ(ids_b2.value()[0], ids_b2.value()[1]);

  // Quick micro-bench & op profile
  FINFER_CHECK(eng.set_page_table(0, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}).ok());
  double b1_ms = eng.bench_decode_us(1, 512, 15, 5) / 1000.0;
  double pf_ms = eng.bench_prefill_us(512, 5, 2) / 1000.0;
  std::cout << "[qwen3-w8a8] B=1 ctx=512 decode=" << b1_ms << " ms (" << (1000.0 / b1_ms)
            << " tok/s) prefill512=" << pf_ms << " ms (" << (512000.0 / pf_ms) << " tok/s)\n";
  auto bd = eng.profile_decode_ops(1, 512);
  std::vector<std::pair<std::string, double>> sorted(bd.op_us.begin(), bd.op_us.end());
  std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
  double tot_us = 0.0;
  for (const auto& [n, u] : sorted) tot_us += u;
  std::cout << "[qwen3-w8a8] profile_decode_ops(B=1, ctx=512) total=" << (tot_us / 1000.0) << " ms:\n";
  for (const auto& [n, u] : sorted) {
    std::cout << "  " << n << ": " << u << " us (" << (tot_us > 0 ? u / tot_us * 100.0 : 0.0) << "%)\n";
  }
  FINFER_CHECK(b1_ms > 0.0 && b1_ms < 20.0);

  // Check against PyTorch BF16 oracle if present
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
    std::cout << "[qwen3-w8a8 vs PyTorch BF16] exact=" << exact << "/" << steps.size()
              << " mean_top20_KL=" << mean_kl << " decoded=\"" << tok.decode(cand_gen) << "\"\n";
    FINFER_CHECK(mean_kl < 0.05);
    FINFER_CHECK(exact >= 12);
  }
}
