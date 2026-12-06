#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "finfer/core/json.hpp"
#include "finfer/core/scheduler.hpp"
#include "finfer/sim/parallel_advisor.hpp"
#include "finfer/sim/trace_driver.hpp"
#include "models/qwen35_08b.hpp"
#include "models/qwen35_35b_a3b.hpp"
#include "models/toy_hybrid_moe.hpp"

namespace {

void print_usage() {
  std::cerr
      << "Usage:\n"
      << "  finfer-sim --model <qwen35-35b-a3b|qwen35-0.8b|toy-hybrid-moe> [--profile <hw_profile.json>]\n"
      << "             --plan [--max-cards 4] [--max-tpot-ms 50] [--target-ctx 4096] [--json]\n"
      << "  finfer-sim --model <qwen35-35b-a3b|qwen35-0.8b|toy-hybrid-moe> [--profile <hw_profile.json>]\n"
      << "             --trace <trace.jsonl> [--cards 1] [--attn-tp 1] [--attn-dp 1] [--moe-ep 1]\n"
      << "             [--chunk 2048] [--max-seqs 64] [--num-layers N] [--out-workload <toml>] [--json]\n";
}

finfer::ModelGraphFactory make_factory(const std::string& model, std::optional<uint32_t> num_layers) {
  if (model == "qwen35-35b-a3b") {
    return [num_layers](const finfer::ParallelConfig& cfg) {
      return finfer::models::build_qwen35_35b_a3b_mxfp4(cfg, num_layers);
    };
  }
  if (model == "qwen35-0.8b") {
    return [num_layers](const finfer::ParallelConfig& cfg) {
      return finfer::models::build_qwen35_08b_bf16(cfg, num_layers);
    };
  }
  if (model == "toy-hybrid-moe") {
    return [](const finfer::ParallelConfig& cfg) { return finfer::models::build_toy_hybrid_moe(cfg); };
  }
  return nullptr;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model = "qwen35-35b-a3b";
  std::string profile_path;
  std::string trace_path;
  std::string out_workload;
  bool plan_mode = false;
  bool json_out = false;
  uint32_t max_cards = 4;
  uint32_t cards = 1;
  uint32_t attn_tp = 1;
  uint32_t attn_dp = 1;
  uint32_t moe_ep = 1;
  uint32_t chunk = 2048;
  uint32_t max_seqs = 64;
  uint32_t target_ctx = 4096;
  double max_tpot_ms = 50.0;
  std::optional<uint32_t> num_layers;

  auto next_arg = [&](int& i) -> std::string {
    if (i + 1 >= argc) {
      print_usage();
      std::exit(2);
    }
    return argv[++i];
  };

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model") model = next_arg(i);
    else if (a == "--profile") profile_path = next_arg(i);
    else if (a == "--plan") plan_mode = true;
    else if (a == "--trace") trace_path = next_arg(i);
    else if (a == "--out-workload") out_workload = next_arg(i);
    else if (a == "--json") json_out = true;
    else if (a == "--max-cards") max_cards = static_cast<uint32_t>(std::stoul(next_arg(i)));
    else if (a == "--cards") cards = static_cast<uint32_t>(std::stoul(next_arg(i)));
    else if (a == "--attn-tp") attn_tp = static_cast<uint32_t>(std::stoul(next_arg(i)));
    else if (a == "--attn-dp") attn_dp = static_cast<uint32_t>(std::stoul(next_arg(i)));
    else if (a == "--moe-ep") moe_ep = static_cast<uint32_t>(std::stoul(next_arg(i)));
    else if (a == "--chunk") chunk = static_cast<uint32_t>(std::stoul(next_arg(i)));
    else if (a == "--max-seqs") max_seqs = static_cast<uint32_t>(std::stoul(next_arg(i)));
    else if (a == "--target-ctx") target_ctx = static_cast<uint32_t>(std::stoul(next_arg(i)));
    else if (a == "--max-tpot-ms") max_tpot_ms = std::stod(next_arg(i));
    else if (a == "--num-layers") num_layers = static_cast<uint32_t>(std::stoul(next_arg(i)));
    else {
      std::cerr << "Unknown argument: " << a << "\n";
      print_usage();
      return 2;
    }
  }

  auto factory = make_factory(model, num_layers);
  if (!factory) {
    std::cerr << "Unknown model: " << model << "\n";
    return 2;
  }
  if (!plan_mode && trace_path.empty()) {
    print_usage();
    return 2;
  }

  finfer::HwProfile profile = finfer::HwProfile::from_analytical_spec({});
  if (!profile_path.empty()) {
    auto loaded = finfer::HwProfile::load_from_json(profile_path);
    if (!loaded.ok()) {
      std::cerr << "Failed to load profile: " << loaded.status().message << "\n";
      return 1;
    }
    profile = std::move(loaded.value());
  }

  if (plan_mode) {
    auto recs = finfer::ParallelAdvisor::recommend(
        factory, profile, {.max_world_size = max_cards, .max_tpot_ms = max_tpot_ms, .target_ctx = target_ctx});
    if (json_out) {
      finfer::JsonValue::Array arr;
      for (const auto& c : recs) {
        finfer::JsonValue::Object o;
        o["world_size"] = static_cast<uint64_t>(c.config.world_size);
        o["attn_tp"] = static_cast<uint64_t>(c.config.attn_tp);
        o["attn_dp"] = static_cast<uint64_t>(c.config.attn_dp);
        o["moe_ep"] = static_cast<uint64_t>(c.config.moe_ep);
        o["moe_tp"] = static_cast<uint64_t>(c.config.moe_tp);
        o["feasible"] = c.feasible;
        o["weight_gib_per_rank"] = static_cast<double>(c.weight_bytes_per_rank) / static_cast<double>(1ull << 30);
        o["free_kv_gib_per_rank"] = static_cast<double>(c.free_kv_bytes_per_rank) / static_cast<double>(1ull << 30);
        o["decode_step_ms_b1"] = c.decode_step_ms_b1;
        o["max_slo_output_tok_s"] = c.max_slo_output_tok_s;
        o["max_slo_batch_per_dp"] = static_cast<uint64_t>(c.max_slo_batch_per_dp);
        if (!c.reject_reason.empty()) o["reject_reason"] = c.reject_reason;
        arr.emplace_back(std::move(o));
      }
      finfer::JsonValue::Object root;
      root["model"] = model;
      root["hardware"] = profile.spec.name;
      root["recommendations"] = std::move(arr);
      std::cout << finfer::dump_json(finfer::JsonValue(std::move(root)), 2) << "\n";
    } else {
      std::cout << "Model: " << model << " | HW: " << profile.spec.name << "\n";
      std::cout << std::left << std::setw(4) << "W" << std::setw(12) << "ATTN(TP/DP)"
                << std::setw(12) << "MOE(EP/TP)" << std::setw(10) << "W_GiB" << std::setw(10) << "KV_GiB"
                << std::setw(11) << "B1_ms" << std::setw(14) << "SLO_tok/s" << "STATUS\n";
      for (const auto& c : recs) {
        std::cout << std::left << std::setw(4) << c.config.world_size
                  << std::setw(12) << (std::to_string(c.config.attn_tp) + "/" + std::to_string(c.config.attn_dp))
                  << std::setw(12) << (std::to_string(c.config.moe_ep) + "/" + std::to_string(c.config.moe_tp))
                  << std::fixed << std::setprecision(2)
                  << std::setw(10) << (static_cast<double>(c.weight_bytes_per_rank) / static_cast<double>(1ull << 30))
                  << std::setw(10) << (static_cast<double>(c.free_kv_bytes_per_rank) / static_cast<double>(1ull << 30))
                  << std::setw(11) << c.decode_step_ms_b1
                  << std::setw(14) << c.max_slo_output_tok_s
                  << (c.feasible ? "OK" : c.reject_reason) << "\n";
      }
    }
    return 0;
  }

  // Trace simulation mode: runs the exact same LockstepScheduler + RadixPrefixCache + FixedArenaStatePool.
  if (attn_tp * attn_dp != cards) attn_dp = cards / std::max<uint32_t>(1, attn_tp);
  uint32_t moe_tp = std::max<uint32_t>(1, cards / std::max<uint32_t>(1, moe_ep));
  finfer::ParallelConfig topo{cards, attn_tp, attn_dp, 1u, moe_ep, moe_tp};
  if (auto s = finfer::SingleNodeTopology(topo).validate(); !s.ok()) {
    std::cerr << "Invalid topology: " << s.message << "\n";
    return 2;
  }

  auto graph = factory(topo);
  auto verified = finfer::GraphVerifier::verify(graph);
  if (!verified.ok()) {
    std::cerr << "Graph verification failed: " << verified.status().message << "\n";
    return 1;
  }
  const auto& vp = verified.value();

  uint64_t fixed_hbm = vp.total_weight_bytes + vp.peak_workspace_bytes + profile.spec.comm_reserve_bytes;
  if (fixed_hbm >= profile.spec.vram_bytes) {
    std::cerr << "OOM on target hardware (" << fixed_hbm << " >= " << profile.spec.vram_bytes << ")\n";
    return 1;
  }
  uint64_t free_hbm = profile.spec.vram_bytes - fixed_hbm;

  uint32_t page_tokens = 16;
  uint64_t bytes_per_tok = 0;
  uint64_t bytes_per_seq = 0;
  bool has_slots = false;
  for (const auto& st : graph.states) {
    if (st.kind == finfer::StateKind::Paged) {
      page_tokens = st.page_tokens;
      bytes_per_tok += st.bytes_per_unit;
    } else {
      has_slots = true;
      bytes_per_seq += st.bytes_per_unit;
    }
  }
  uint64_t bytes_per_page = std::max<uint64_t>(1, bytes_per_tok * page_tokens);
  uint32_t slots = has_slots ? std::max<uint32_t>(max_seqs + 4, 8u) : 0u;
  uint64_t slot_budget = has_slots ? std::min<uint64_t>(free_hbm / 2, static_cast<uint64_t>(slots) * bytes_per_seq) : 0;
  if (has_slots && bytes_per_seq > 0) slots = std::max<uint32_t>(2, static_cast<uint32_t>(slot_budget / bytes_per_seq));
  uint32_t pages = std::max<uint32_t>(64, static_cast<uint32_t>((free_hbm - slot_budget) / bytes_per_page));

  std::vector<std::unique_ptr<finfer::IStatePool>> pools;
  std::vector<std::unique_ptr<finfer::IPrefixCache>> caches;
  for (uint32_t r = 0; r < topo.world_size; ++r) {
    pools.push_back(std::make_unique<finfer::FixedArenaStatePool>(
        finfer::PoolBudget{pages, slots, page_tokens, bytes_per_page, bytes_per_seq, has_slots}));
  }
  for (uint32_t g = 0; g < topo.attn_dp; ++g) {
    caches.push_back(std::make_unique<finfer::RadixPrefixCache>(page_tokens));
  }

  finfer::SchedulerPolicy pol;
  pol.max_seqs_per_dp_rank = max_seqs;
  pol.prefill_chunk_tokens = chunk;
  pol.has_recurrent_state = has_slots;
  pol.page_tokens = page_tokens;

  finfer::LockstepScheduler scheduler(topo, pol, std::move(pools), std::move(caches));
  finfer::SimBackend backend(vp, finfer::CostModel(profile));

  auto trace = finfer::TraceDriver::load_jsonl(trace_path);
  if (!trace.ok()) {
    std::cerr << "Failed to load trace: " << trace.status().message << "\n";
    return 1;
  }

  auto rep_res = finfer::TraceDriver::run(scheduler, backend, std::move(trace.value()));
  if (!rep_res.ok()) {
    std::cerr << "Simulation failed: " << rep_res.status().message << "\n";
    return 1;
  }
  const auto& rep = rep_res.value();

  if (!out_workload.empty()) {
    std::ofstream ofs(out_workload);
    if (!ofs) {
      std::cerr << "Failed to write workload file: " << out_workload << "\n";
      return 1;
    }
    ofs << finfer::export_workload_toml(rep.workload_buckets);
  }

  if (json_out) {
    finfer::JsonValue::Object o;
    o["model"] = model;
    o["hardware"] = profile.spec.name;
    o["completed_requests"] = rep.completed_requests;
    o["rejected_requests"] = rep.rejected_requests;
    o["total_steps"] = rep.total_steps;
    o["total_output_tokens"] = rep.total_output_tokens;
    o["evictions"] = rep.evictions;
    o["total_wall_ms"] = rep.total_wall_ms;
    o["output_tok_per_s"] = rep.output_tok_per_s;
    o["prefix_hit_rate"] = rep.prefix_hit_rate;
    o["ttft_p50_ms"] = rep.ttft_p50_ms;
    o["ttft_p90_ms"] = rep.ttft_p90_ms;
    o["ttft_p99_ms"] = rep.ttft_p99_ms;
    o["tpot_p50_ms"] = rep.tpot_p50_ms;
    o["tpot_p90_ms"] = rep.tpot_p90_ms;
    o["tpot_p99_ms"] = rep.tpot_p99_ms;
    finfer::JsonValue::Object ops;
    for (const auto& [k, v] : rep.op_gpu_seconds) ops[k] = v;
    o["op_gpu_seconds"] = std::move(ops);
    std::cout << finfer::dump_json(finfer::JsonValue(std::move(o)), 2) << "\n";
  } else {
    std::cout << std::fixed << std::setprecision(2)
              << "Model: " << model << " | HW: " << profile.spec.name << "\n"
              << "Completed: " << rep.completed_requests << " (rejected: " << rep.rejected_requests
              << ") | Steps: " << rep.total_steps << " | Wall: " << rep.total_wall_ms << " ms\n"
              << "Output: " << rep.output_tok_per_s << " tok/s | Prefix hit: " << (rep.prefix_hit_rate * 100.0) << "%\n"
              << "TTFT p50/p90/p99 (ms): " << rep.ttft_p50_ms << " / " << rep.ttft_p90_ms << " / " << rep.ttft_p99_ms << "\n"
              << "TPOT p50/p90/p99 (ms): " << rep.tpot_p50_ms << " / " << rep.tpot_p90_ms << " / " << rep.tpot_p99_ms << "\n";
  }
  return 0;
}
