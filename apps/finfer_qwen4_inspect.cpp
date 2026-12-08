#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#include "finfer/core/json.hpp"
#include "finfer/models/qwen4_checkpoint.hpp"

namespace {

void usage() {
  std::cerr << "Usage: finfer-qwen4-inspect --model-dir <dir> [--tp 2] [--ep 2] [--json] [--no-validate]\n";
}

double gib(uint64_t b) { return static_cast<double>(b) / static_cast<double>(1ull << 30); }

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir;
  uint32_t tp = 2;
  uint32_t ep = 2;
  bool json = false;
  bool validate = true;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
    else if (a == "--tp" && i + 1 < argc) tp = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (a == "--ep" && i + 1 < argc) ep = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (a == "--json") json = true;
    else if (a == "--no-validate") validate = false;
    else {
      usage();
      return 2;
    }
  }
  if (model_dir.empty()) {
    usage();
    return 2;
  }

  auto ckpt_res = finfer::qwen4::Qwen4Checkpoint::open(model_dir);
  if (!ckpt_res.ok()) {
    std::cerr << "open failed: " << ckpt_res.status().message << "\n";
    return 1;
  }
  auto& ckpt = ckpt_res.value();
  const auto& cfg = ckpt.config();
  auto status = validate ? ckpt.validate() : finfer::Status::Ok();
  auto plan = ckpt.plan(tp, ep);

  uint32_t linear_layers = 0;
  for (const auto& t : cfg.layer_types) linear_layers += (t == "linear_attention") ? 1u : 0u;

  if (json) {
    finfer::JsonValue::Object o;
    o["model_dir"] = model_dir;
    o["shards"] = static_cast<uint64_t>(ckpt.shard_count());
    o["tensors"] = static_cast<uint64_t>(ckpt.tensor_count());
    o["valid"] = status.ok();
    if (!status.ok()) o["validation_error"] = status.message;
    o["hidden_size"] = static_cast<uint64_t>(cfg.hidden_size);
    o["num_layers"] = static_cast<uint64_t>(cfg.num_layers);
    o["linear_layers"] = static_cast<uint64_t>(linear_layers);
    o["full_attention_layers"] = static_cast<uint64_t>(cfg.num_layers - linear_layers);
    o["num_experts"] = static_cast<uint64_t>(cfg.num_experts);
    o["num_experts_per_tok"] = static_cast<uint64_t>(cfg.num_experts_per_tok);
    o["vocab_size"] = static_cast<uint64_t>(cfg.vocab_size);
    o["tp"] = static_cast<uint64_t>(plan.tp);
    o["ep"] = static_cast<uint64_t>(plan.ep);
    o["total_gib"] = gib(plan.total_tensor_bytes);
    o["dense_gib"] = gib(plan.dense_bytes);
    o["expert_gib"] = gib(plan.expert_bytes);
    o["ngram_gib"] = gib(plan.ngram_bytes);
    o["mtp_gib"] = gib(plan.mtp_bytes);
    o["dense_gib_per_rank"] = gib(plan.dense_bytes_per_rank);
    o["expert_gib_per_rank"] = gib(plan.expert_bytes_per_rank);
    o["hbm_gib_per_rank"] = gib(plan.total_hbm_bytes_per_rank);
    o["host_ngram_gib_per_rank"] = gib(plan.host_ngram_bytes_per_rank);
    finfer::JsonValue::Array errs;
    for (const auto& e : plan.errors) errs.emplace_back(e);
    o["plan_errors"] = finfer::JsonValue(std::move(errs));
    std::cout << finfer::dump_json(finfer::JsonValue(std::move(o)), 2) << "\n";
    return status.ok() ? 0 : 1;
  }

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "Qwen4 checkpoint: " << model_dir << "\n"
            << "  shards=" << ckpt.shard_count() << " tensors=" << ckpt.tensor_count()
            << " valid=" << (status.ok() ? "yes" : "no") << "\n";
  if (!status.ok()) std::cout << status.message << "\n";

  std::cout << "Config: layers=" << cfg.num_layers << " (" << linear_layers << " GDN / "
            << (cfg.num_layers - linear_layers) << " sparse-attn)"
            << " hidden=" << cfg.hidden_size << " experts=" << cfg.num_experts << " top"
            << cfg.num_experts_per_tok << " moe_inter=" << cfg.moe_intermediate_size
            << " heads=" << cfg.num_attention_heads << "/" << cfg.num_key_value_heads
            << " head_dim=" << cfg.head_dim << "\n"
            << "        GDN K/V heads=" << cfg.linear_num_key_heads << "/" << cfg.linear_num_value_heads
            << " dim=" << cfg.linear_key_head_dim << " HC=" << cfg.hc_count << "x" << cfg.hc_lowrank
            << " ngram=" << cfg.ngram_size << " split=" << cfg.split_ngram_parts << "\n";

  std::cout << "Bytes: total=" << gib(plan.total_tensor_bytes) << " GiB"
            << " dense=" << gib(plan.dense_bytes)
            << " expert=" << gib(plan.expert_bytes)
            << " ngram(host)=" << gib(plan.ngram_bytes)
            << " mtp=" << gib(plan.mtp_bytes) << " GiB\n";
  std::cout << "Plan TP" << plan.tp << "+EP" << plan.ep << " per rank:"
            << " dense=" << gib(plan.dense_bytes_per_rank)
            << " expert=" << gib(plan.expert_bytes_per_rank)
            << " HBM=" << gib(plan.total_hbm_bytes_per_rank) << " GiB"
            << " | host ngram=" << gib(plan.host_ngram_bytes_per_rank) << " GiB\n";
  for (const auto& e : plan.errors) std::cout << "  plan error: " << e << "\n";
  return status.ok() && plan.ok() ? 0 : 1;
}
