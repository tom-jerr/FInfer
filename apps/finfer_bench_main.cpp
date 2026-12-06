#include <algorithm>
#include <cmath>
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
  if (name == "r2_lt") { auto r = finfer::cuda::Qwen35KernelConfig::round2(); r.use_cublas_lt = true; return r; }
  if (name == "r2_qkv") { auto r = finfer::cuda::Qwen35KernelConfig::round2(); r.fuse_qkv_proj = true; return r; }
  if (name == "r2_gemv1") { auto r = finfer::cuda::Qwen35KernelConfig::round2(); r.fuse_qkv_proj = true; r.small_batch_gemv_max_b = 1; return r; }
  if (name == "r2_gemv4") { auto r = finfer::cuda::Qwen35KernelConfig::round2(); r.fuse_qkv_proj = true; r.small_batch_gemv_max_b = 4; return r; }
  if (name == "r2_chunk") { auto r = finfer::cuda::Qwen35KernelConfig::round2(); r.gdn_chunk_wy = true; return r; }
  if (name == "r3_gemv1_lt") {
    auto r = finfer::cuda::Qwen35KernelConfig::optimized();
    r.small_batch_gemv_max_b = 1;
    return r;
  }
  if (name == "r3_lt_only") {
    auto r = finfer::cuda::Qwen35KernelConfig::optimized();
    r.small_batch_gemv_max_b = 0;
    return r;
  }
  if (name == "r4_gemv4") { auto r = finfer::cuda::Qwen35KernelConfig::optimized(); r.small_batch_gemv_max_b = 4; r.use_cublas_lt = false; return r; }
  if (name == "r4_gemv8") { auto r = finfer::cuda::Qwen35KernelConfig::optimized(); r.small_batch_gemv_max_b = 8; r.use_cublas_lt = false; return r; }
  if (name == "r4_gemv4_lt") { auto r = finfer::cuda::Qwen35KernelConfig::optimized(); r.small_batch_gemv_max_b = 4; r.use_cublas_lt = true; return r; }
  if (name == "optimized" || name == "all") return finfer::cuda::Qwen35KernelConfig::optimized();
  if (name == "eager") { c.use_cuda_graph = false; return c; }
  return c;
}

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(item);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string weights = "/home/lzy/models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors";
  std::string config_name = "baseline";
  std::string candidates_csv;
  bool profile_ops = false;
  bool json_out = false;
  int gpu = 0;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--weights" && i + 1 < argc) weights = argv[++i];
    else if (a == "--config" && i + 1 < argc) config_name = argv[++i];
    else if (a == "--candidates" && i + 1 < argc) candidates_csv = argv[++i];
    else if (a == "--profile-ops") profile_ops = true;
    else if (a == "--json") json_out = true;
    else if (a == "--gpu" && i + 1 < argc) gpu = std::stoi(argv[++i]);
  }

  auto eng_res = finfer::cuda::Qwen35CudaEngine::load(weights, gpu, /*max_seqs=*/32, /*max_ctx=*/2048,
                                                      parse_cfg(config_name));
  if (!eng_res.ok()) {
    std::cerr << "Load failed: " << eng_res.status().message << "\n";
    return 1;
  }
  auto& eng = *eng_res.value();

  // Weighted shape sweep matching real agent traffic (decode B=1,4,8,16 + prefill L=128,512)
  struct Scenario { std::string id; bool is_prefill; int B; int ctx_or_L; double weight; };
  std::vector<Scenario> sweep = {
      {"decode-B1-ctx512", false, 1, 512, 400.0},
      {"decode-B4-ctx512", false, 4, 512, 200.0},
      {"decode-B8-ctx512", false, 8, 512, 100.0},
      {"decode-B16-ctx512", false, 16, 512, 50.0},
      {"prefill-L128", true, 1, 128, 30.0},
      {"prefill-L512", true, 1, 512, 15.0},
  };

  auto run_sweep = [&](const std::string& /*label*/, finfer::cuda::Qwen35KernelConfig cfg) {
    eng.set_kernel_config(cfg);
    double weighted_s = 0.0;
    std::vector<std::pair<std::string, double>> ms_list;
    for (const auto& sc : sweep) {
      double us = sc.is_prefill ? eng.bench_prefill_us(sc.ctx_or_L, 8, 3)
                                : eng.bench_decode_us(sc.B, sc.ctx_or_L, 15, 4);
      ms_list.emplace_back(sc.id, us / 1000.0);
      weighted_s += (us * 1e-6) * sc.weight;
    }
    return std::make_pair(weighted_s, ms_list);
  };

  if (!candidates_csv.empty()) {
    auto cands = split_csv(candidates_csv);
    auto [base_s, base_ms] = run_sweep("baseline", parse_cfg("baseline"));
    std::cout << std::fixed << std::setprecision(3)
              << "baseline  " << base_s << " GPU·s";
    for (const auto& [id, ms] : base_ms) std::cout << " · " << id << "=" << ms << "ms";
    std::cout << "\n";

    std::string best_name = "baseline";
    double best_s = base_s;
    for (const auto& cn : cands) {
      if (cn == "baseline") continue;
      auto [cs, cms] = run_sweep(cn, parse_cfg(cn));
      double delta_pct = (cs - base_s) / base_s * 100.0;
      // Shape guard: no admitted shape may regress > 2.0%
      bool guard_pass = true;
      double worst_reg = 0.0;
      for (size_t i = 0; i < cms.size(); ++i) {
        double reg = (cms[i].second - base_ms[i].second) / base_ms[i].second * 100.0;
        if (reg > worst_reg) worst_reg = reg;
        if (reg > 2.0) guard_pass = false;
      }
      std::cout << "candidate " << std::left << std::setw(12) << cn << std::right
                << cs << " GPU·s (" << std::showpos << std::setprecision(2) << delta_pct << "%"
                << std::noshowpos << ") · guard=" << (guard_pass ? "PASS" : "FAIL")
                << " (max_reg=" << std::showpos << worst_reg << "%" << std::noshowpos << ")";
      std::cout << std::setprecision(3);
      for (const auto& [id, ms] : cms) std::cout << " · " << id << "=" << ms << "ms";
      std::cout << "\n";
      if (guard_pass && cs < best_s) {
        best_s = cs;
        best_name = cn;
      }
    }
    std::cout << "pick      " << best_name << " · " << std::setprecision(3) << base_s << " -> " << best_s
              << " GPU·s (" << std::showpos << std::setprecision(2) << ((best_s - base_s) / base_s * 100.0)
              << "%" << std::noshowpos << ")\n";
    return 0;
  }

  auto [ws, ms_list] = run_sweep(config_name, parse_cfg(config_name));
  if (json_out) {
    finfer::JsonValue::Object root;
    root["config"] = config_name;
    root["weighted_gpu_s"] = ws;
    finfer::JsonValue::Object sc_obj;
    for (const auto& [id, ms] : ms_list) sc_obj[id] = ms;
    root["scenarios_ms"] = std::move(sc_obj);
    std::cout << finfer::dump_json(finfer::JsonValue(std::move(root)), 2) << "\n";
  } else {
    std::cout << std::fixed << std::setprecision(3)
              << "config    " << config_name << "\n"
              << "cost      " << ws << " GPU·s\n";
    for (const auto& [id, ms] : ms_list) {
      std::cout << "scenario  " << std::left << std::setw(20) << id << std::right << ms << " ms\n";
    }
  }

  if (profile_ops) {
    auto print_bd = [](const char* title, const finfer::cuda::OpBreakdown& bd) {
      std::vector<std::pair<std::string, double>> sorted(bd.op_us.begin(), bd.op_us.end());
      std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
      std::cout << title << " (total=" << std::setprecision(2) << (bd.total_us / 1000.0) << " ms):\n";
      for (const auto& [k, v] : sorted) {
        std::cout << "  " << std::left << std::setw(22) << k << std::right << std::setw(8) << v
                  << " us (" << std::setw(5) << (v / bd.total_us * 100.0) << "%)\n";
      }
    };
    print_bd("mix decode B=1 ctx=512", eng.profile_decode_ops(1, 512));
    print_bd("mix decode B=4 ctx=512", eng.profile_decode_ops(4, 512));
    print_bd("mix prefill L=512", eng.profile_prefill_ops(512));
  }
  return 0;
}
