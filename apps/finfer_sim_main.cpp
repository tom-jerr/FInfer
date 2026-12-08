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
#include "models/qwen4_35b_a3b_fp8.hpp"
#include "models/toy_hybrid_moe.hpp"

namespace {

void print_usage() {
  std::cerr
      << "Usage:\n"
      << "  finfer-sim --model <qwen4-35b-a3b-fp8|qwen35-35b-a3b|qwen35-0.8b|toy-hybrid-moe> [--profile <hw_profile.json>]\n"
      << "             --plan [--max-cards 4] [--max-tpot-ms 50] [--target-ctx 4096] [--fp8-kv] [--overlap none|se|dbo] [--json]\n"
      << "  finfer-sim --model <...> [--profile <hw_profile.json>] --estimate <decode|prefill>\n"
      << "             [--cards 2] [--attn-tp 1] [--moe-ep 1] [--pp 1] [--batch 1] [--ctx 4096] [--tokens 2048] [--seqs 1]\n"
      << "             [--overlap none|se|dbo] [--fp8-kv] [--ngram-device] [--json]\n"
      << "  finfer-sim --model <qwen4-35b-a3b-fp8|qwen35-35b-a3b|qwen35-0.8b|toy-hybrid-moe> [--profile <hw_profile.json>]\n"
      << "             --trace <trace.jsonl> [--cards 1] [--attn-tp 1] [--attn-dp 1] [--moe-ep 1] [--pp 1]\n"
      << "             [--overlap none|se|dbo] [--fp8-kv] [--ngram-device] [--chunk 2048] [--max-seqs 64] [--num-layers N] [--out-workload <toml>] [--json]\n";
}

finfer::ModelGraphFactory make_factory(const std::string& model, std::optional<uint32_t> num_layers,
                                       bool fp8_kv, finfer::OverlapMode ov, bool ngram_host = true) {
  if (model == "qwen4-35b-a3b-fp8") {
    return [num_layers, fp8_kv, ov, ngram_host](const finfer::ParallelConfig& cfg) {
      finfer::ParallelConfig c = cfg;
      if (ov != finfer::OverlapMode::None) c.overlap = ov;
      finfer::models::Qwen4SimOptions opts;
      opts.num_layers = num_layers;
      opts.fp8_kv_cache = fp8_kv;
      opts.ngram_host_offload = ngram_host;
      return finfer::models::build_qwen4_35b_a3b_fp8(c, opts);
    };
  }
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

int run_estimate(const std::string& model, const finfer::ModelGraph& graph,
                 const finfer::HwProfile& profile, const std::string& mode, uint32_t tokens,
                 uint32_t seqs, uint32_t kv_tokens, bool json_out) {
  const std::string prog_id = (mode == "prefill") ? "prefill" : "decode";
  auto it = graph.programs.find(prog_id);
  if (it == graph.programs.end()) {
    std::cerr << "Model has no program: " << prog_id << "\n";
    return 1;
  }
  const auto& prog = it->second;
  const finfer::ShapeCtx ctx{.tokens = std::max<uint32_t>(1, tokens),
                             .seqs = std::max<uint32_t>(1, seqs),
                             .max_ctx = std::max<uint32_t>(1, kv_tokens / std::max<uint32_t>(1, seqs)),
                             .kv_tokens_sum = std::max<uint32_t>(1, kv_tokens)};
  const finfer::CostModel cm(profile);
  const auto step = cm.estimate_program_us(prog, ctx);

  double serial_us = prog.graph_enabled ? profile.spec.graph_launch_us : 0.0;
  double l1_compute_us = 0.0, l1_mem_us = 0.0, l2_us = 0.0;
  std::vector<finfer::OpTimeEstimate> ests;
  ests.reserve(prog.ops.size());
  for (const auto& op : prog.ops) {
    auto est = cm.estimate_op_us(op, ctx, prog.graph_enabled);
    serial_us += est.total_us;
    l1_compute_us += est.l1_compute_us;
    l1_mem_us += est.l1_mem_us;
    l2_us += std::max(est.compute_us, est.mem_us);
    ests.push_back(est);
  }
  const double l1_us = std::max(l1_compute_us, l1_mem_us);
  const double pp = static_cast<double>(std::max<uint32_t>(1, graph.topology.pp));
  const double per_request_us = step.total_us * pp;
  const double out_tokens = static_cast<double>(tokens) *
                            static_cast<double>(std::max<uint32_t>(1, graph.topology.attn_dp));
  const double tok_per_s = out_tokens / (per_request_us * 1e-6);
  const double pipelined_tok_per_s = out_tokens / (step.total_us * 1e-6);

  if (json_out) {
    finfer::JsonValue::Object root;
    root["model"] = model;
    root["hardware"] = profile.spec.name;
    root["program"] = prog_id;
    root["tokens"] = static_cast<uint64_t>(tokens);
    root["seqs"] = static_cast<uint64_t>(seqs);
    root["kv_tokens_sum"] = static_cast<uint64_t>(kv_tokens);
    root["l1_compute_us"] = l1_compute_us;
    root["l1_mem_us"] = l1_mem_us;
    root["l1_us"] = l1_us;
    root["l2_us"] = l2_us;
    root["serial_us"] = serial_us;
    root["overlap_us"] = step.overlapped_us;
    root["total_us"] = step.total_us;
    root["per_request_us"] = per_request_us;
    root["tok_per_s"] = tok_per_s;
    root["pipelined_tok_per_s"] = pipelined_tok_per_s;
    root["host_resident_bytes"] = graph.host_resident_bytes;
    root["host_bytes_per_rank"] =
        graph.host_resident_bytes / static_cast<uint64_t>(std::max<uint32_t>(1, graph.topology.attn_tp));
    finfer::JsonValue::Object ops;
    for (size_t i = 0; i < prog.ops.size(); ++i) {
      finfer::JsonValue::Object o;
      const auto& e = ests[i];
      o["repeat"] = static_cast<uint64_t>(prog.ops[i].cost.repeat);
      o["compute_us"] = e.compute_us;
      o["mem_us"] = e.mem_us;
      o["io_us"] = e.io_us;
      o["comm_us"] = e.comm_us;
      o["total_us"] = e.total_us;
      o["bytes"] = e.bytes;
      o["host_bytes"] = static_cast<uint64_t>(e.host_bytes);
      ops[prog.ops[i].name] = finfer::JsonValue(std::move(o));
    }
    root["ops"] = finfer::JsonValue(std::move(ops));
    std::cout << finfer::dump_json(finfer::JsonValue(std::move(root)), 2) << "\n";
    return 0;
  }

  std::cout << "Model: " << model << " | HW: " << profile.spec.name << "\n"
            << "Program: " << prog_id << " | tokens=" << tokens << " seqs=" << seqs
            << " kv_tokens=" << kv_tokens << " | PP=" << graph.topology.pp
            << " attn_tp=" << graph.topology.attn_tp << " moe_ep=" << graph.topology.moe_ep
            << " moe_tp=" << graph.topology.moe_tp << " overlap="
            << finfer::overlap_mode_name(graph.topology.overlap) << "\n";
  if (graph.host_resident_bytes > 0) {
    const double gib = static_cast<double>(graph.host_resident_bytes) / static_cast<double>(1ull << 30);
    const double per_rank =
        gib / static_cast<double>(std::max<uint32_t>(1, graph.topology.attn_tp));
    std::cout << "Pinned-host n-gram table: " << std::fixed << std::setprecision(2) << gib
              << " GiB total (" << per_rank << " GiB/rank at TP=" << graph.topology.attn_tp << ")\n";
  }
  std::cout << std::left << std::setw(34) << "op" << std::setw(6) << "rep" << std::setw(12) << "flops(G)"
            << std::setw(12) << "bytes(MB)" << std::setw(12) << "host(MB)" << std::setw(11) << "comp_us"
            << std::setw(11) << "mem_us" << std::setw(11) << "io_us" << std::setw(11) << "comm_us"
            << "total_us\n";
  std::cout << std::fixed << std::setprecision(1);
  for (size_t i = 0; i < prog.ops.size(); ++i) {
    const auto& e = ests[i];
    std::cout << std::left << std::setw(34) << prog.ops[i].name << std::setw(6) << prog.ops[i].cost.repeat
              << std::setw(12) << (e.flops / 1e9) << std::setw(12) << (e.bytes / 1e6) << std::setw(12)
              << (static_cast<double>(e.host_bytes) / 1e6) << std::setw(11) << e.compute_us
              << std::setw(11) << e.mem_us << std::setw(11) << e.io_us << std::setw(11) << e.comm_us
              << e.total_us << "\n";
  }
  std::cout << "------------------------------------------------------------\n"
            << "L1 compute ceiling (100% peak): " << l1_compute_us << " us\n"
            << "L1 memory  ceiling (100% peak): " << l1_mem_us << " us\n"
            << "L1 physical floor             : " << l1_us << " us\n"
            << "L2 operator-flow ideal        : " << l2_us << " us (sum max(compute, mem), no launch/comm)\n"
            << "Serial with launch/comm/IO    : " << serial_us << " us\n"
            << "Overlap saved                 : " << step.overlapped_us << " us\n"
            << "Simulated stage step total    : " << step.total_us << " us\n"
            << "Per-request latency (PP x" << static_cast<int>(pp) << ")  : " << per_request_us << " us ("
            << tok_per_s << " tok/s)\n";
  if (pp > 1.0) {
    std::cout << "Pipelined throughput          : " << pipelined_tok_per_s
              << " tok/s (needs batch >= 2*PP to fill the pipeline)\n";
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model = "qwen35-35b-a3b";
  std::string profile_path;
  std::string trace_path;
  std::string out_workload;
  std::string estimate_mode;
  bool plan_mode = false;
  bool json_out = false;
  uint32_t max_cards = 4;
  uint32_t cards = 1;
  uint32_t attn_tp = 1;
  uint32_t attn_dp = 1;
  uint32_t moe_ep = 1;
  uint32_t pp = 1;
  bool fp8_kv = false;
  bool ngram_host = true;
  finfer::OverlapMode overlap = finfer::OverlapMode::None;
  uint32_t chunk = 2048;
  uint32_t max_seqs = 64;
  uint32_t target_ctx = 4096;
  uint32_t batch = 1;
  uint32_t ctx_len = 4096;
  uint32_t prefill_tokens = 2048;
  uint32_t prefill_seqs = 1;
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
    else if (a == "--pp") pp = static_cast<uint32_t>(std::stoul(next_arg(i)));
    else if (a == "--estimate") estimate_mode = next_arg(i);
    else if (a == "--batch") batch = static_cast<uint32_t>(std::stoul(next_arg(i)));
    else if (a == "--ctx") ctx_len = static_cast<uint32_t>(std::stoul(next_arg(i)));
    else if (a == "--tokens") prefill_tokens = static_cast<uint32_t>(std::stoul(next_arg(i)));
    else if (a == "--seqs") prefill_seqs = static_cast<uint32_t>(std::stoul(next_arg(i)));
    else if (a == "--ngram-device") ngram_host = false;
    else if (a == "--fp8-kv") fp8_kv = true;
    else if (a == "--overlap") {
      std::string ov = next_arg(i);
      if (ov == "se" || ov == "se_overlap") overlap = finfer::OverlapMode::SharedExpert;
      else if (ov == "dbo") overlap = finfer::OverlapMode::DualBatch;
      else overlap = finfer::OverlapMode::None;
    }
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

  auto factory = make_factory(model, num_layers, fp8_kv, overlap, ngram_host);
  if (!factory) {
    std::cerr << "Unknown model: " << model << "\n";
    return 2;
  }
  if (!plan_mode && trace_path.empty() && estimate_mode.empty()) {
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

  if (!estimate_mode.empty()) {
    if (estimate_mode != "decode" && estimate_mode != "prefill") {
      std::cerr << "--estimate must be decode or prefill\n";
      return 2;
    }
    uint32_t stage_w = std::max<uint32_t>(1, cards / std::max<uint32_t>(1, pp));
    if (attn_tp * attn_dp != stage_w) {
      attn_dp = std::max<uint32_t>(1, stage_w / std::max<uint32_t>(1, attn_tp));
    }
    uint32_t moe_tp = std::max<uint32_t>(1, stage_w / std::max<uint32_t>(1, moe_ep));
    finfer::ParallelConfig topo{cards, attn_tp, attn_dp, 1u, moe_ep, moe_tp, pp, overlap};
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
    uint32_t tokens = batch;
    uint32_t seqs = batch;
    uint32_t kv_tokens = batch * ctx_len;
    if (estimate_mode == "prefill") {
      tokens = prefill_tokens;
      seqs = prefill_seqs;
      kv_tokens = prefill_tokens;
    }
    return run_estimate(model, verified.value().graph, profile, estimate_mode, tokens, seqs,
                        kv_tokens, json_out);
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
        o["pp"] = static_cast<uint64_t>(c.config.pp);
        o["feasible"] = c.feasible;
        o["weight_gib_per_rank"] = static_cast<double>(c.weight_bytes_per_rank) / static_cast<double>(1ull << 30);
        o["free_kv_gib_per_rank"] = static_cast<double>(c.free_kv_bytes_per_rank) / static_cast<double>(1ull << 30);
        o["host_gib_per_rank"] = static_cast<double>(c.host_bytes_per_rank) / static_cast<double>(1ull << 30);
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
      std::cout << std::left << std::setw(4) << "W" << std::setw(5) << "PP" << std::setw(12) << "ATTN(TP/DP)"
                << std::setw(12) << "MOE(EP/TP)" << std::setw(10) << "W_GiB" << std::setw(10) << "KV_GiB"
                << std::setw(10) << "H_GiB" << std::setw(11) << "B1_ms" << std::setw(14) << "SLO_tok/s"
                << "STATUS\n";
      for (const auto& c : recs) {
        std::cout << std::left << std::setw(4) << c.config.world_size
                  << std::setw(5) << c.config.pp
                  << std::setw(12) << (std::to_string(c.config.attn_tp) + "/" + std::to_string(c.config.attn_dp))
                  << std::setw(12) << (std::to_string(c.config.moe_ep) + "/" + std::to_string(c.config.moe_tp))
                  << std::fixed << std::setprecision(2)
                  << std::setw(10) << (static_cast<double>(c.weight_bytes_per_rank) / static_cast<double>(1ull << 30))
                  << std::setw(10) << (static_cast<double>(c.free_kv_bytes_per_rank) / static_cast<double>(1ull << 30))
                  << std::setw(10) << (static_cast<double>(c.host_bytes_per_rank) / static_cast<double>(1ull << 30))
                  << std::setw(11) << c.decode_step_ms_b1
                  << std::setw(14) << c.max_slo_output_tok_s
                  << (c.feasible ? "OK" : c.reject_reason) << "\n";
      }
    }
    return 0;
  }

  // Trace simulation mode: runs the exact same LockstepScheduler + RadixPrefixCache + FixedArenaStatePool.
  uint32_t stage_w = std::max<uint32_t>(1, cards / std::max<uint32_t>(1, pp));
  if (attn_tp * attn_dp != stage_w) attn_dp = std::max<uint32_t>(1, stage_w / std::max<uint32_t>(1, attn_tp));
  uint32_t moe_tp = std::max<uint32_t>(1, stage_w / std::max<uint32_t>(1, moe_ep));
  finfer::ParallelConfig topo{cards, attn_tp, attn_dp, 1u, moe_ep, moe_tp, pp, overlap};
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
