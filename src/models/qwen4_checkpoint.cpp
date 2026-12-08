#include "finfer/models/qwen4_checkpoint.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "finfer/core/json.hpp"

namespace finfer::qwen4 {
namespace {

bool starts_with(const std::string& s, std::string_view p) {
  return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

}  // namespace

Result<Qwen4Config> Qwen4Config::load(const std::string& model_dir) {
  const std::string path = model_dir + "/config.json";
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return Status::Error(ErrorCode::IoError, "cannot open " + path);
  std::ostringstream oss;
  oss << ifs.rdbuf();
  auto parsed = parse_json(oss.str());
  if (!parsed.ok()) return parsed.status();
  const auto& root = parsed.value();
  const auto& tc = root["text_config"];
  if (!tc.is_object()) return Status::Error(ErrorCode::InvalidArg, "config.json missing text_config");

  Qwen4Config c;
  auto u32 = [&](const char* k, uint32_t& dst) {
    if (tc.contains(k)) dst = static_cast<uint32_t>(tc[k].as_u64(dst));
  };
  u32("hidden_size", c.hidden_size);
  u32("num_hidden_layers", c.num_layers);
  u32("vocab_size", c.vocab_size);
  u32("num_experts", c.num_experts);
  u32("num_experts_per_tok", c.num_experts_per_tok);
  u32("moe_intermediate_size", c.moe_intermediate_size);
  u32("shared_expert_intermediate_size", c.shared_expert_intermediate_size);
  u32("num_attention_heads", c.num_attention_heads);
  u32("num_key_value_heads", c.num_key_value_heads);
  u32("head_dim", c.head_dim);
  u32("linear_num_key_heads", c.linear_num_key_heads);
  u32("linear_num_value_heads", c.linear_num_value_heads);
  u32("linear_key_head_dim", c.linear_key_head_dim);
  u32("linear_value_head_dim", c.linear_value_head_dim);
  u32("linear_conv_kernel_dim", c.linear_conv_kernel_dim);
  u32("hc_count", c.hc_count);
  u32("hc_lowrank", c.hc_lowrank);
  u32("ngram_size", c.ngram_size);
  u32("ngram_vocab_size_base", c.ngram_vocab_size_base);
  u32("split_ngram_parts", c.split_ngram_parts);
  u32("heads_per_ngram", c.heads_per_ngram);
  u32("ple_embed_dim", c.ple_embed_dim);
  u32("indexer_budget", c.indexer_budget);
  u32("indexer_head_dim", c.indexer_head_dim);
  if (tc.contains("rms_norm_eps")) c.rms_norm_eps = static_cast<float>(tc["rms_norm_eps"].as_double(c.rms_norm_eps));

  for (const auto& v : tc["layer_types"].as_array()) c.layer_types.push_back(v.as_string());
  if (c.layer_types.empty()) {
    return Status::Error(ErrorCode::InvalidArg, "config.json missing text_config.layer_types");
  }
  if (c.layer_types.size() != c.num_layers) {
    return Status::Error(ErrorCode::InvalidArg, "layer_types size does not match num_hidden_layers");
  }
  return c;
}

Result<Qwen4Checkpoint> Qwen4Checkpoint::open(const std::string& model_dir) {
  auto cfg = Qwen4Config::load(model_dir);
  if (!cfg.ok()) return cfg.status();

  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::is_directory(model_dir, ec)) {
    return Status::Error(ErrorCode::IoError, "model dir not found: " + model_dir);
  }
  std::vector<std::string> files;
  for (const auto& ent : fs::directory_iterator(model_dir, ec)) {
    if (!ent.is_regular_file()) continue;
    const std::string name = ent.path().filename().string();
    if (name.size() > 12 && name.substr(name.size() - 12) == ".safetensors") {
      files.push_back(ent.path().string());
    }
  }
  if (ec) return Status::Error(ErrorCode::IoError, "cannot list model dir: " + ec.message());
  std::sort(files.begin(), files.end());
  if (files.empty()) return Status::Error(ErrorCode::IoError, "no .safetensors shards in " + model_dir);

  Qwen4Checkpoint out;
  out.config_ = std::move(cfg.value());
  out.model_dir_ = model_dir;
  out.shards_.reserve(files.size());
  for (const auto& f : files) {
    auto sf = SafetensorsFile::open(f);
    if (!sf.ok()) return sf.status();
    out.shards_.push_back(std::move(sf.value()));
  }

  for (uint32_t s = 0; s < out.shards_.size(); ++s) {
    for (const auto& [name, info] : out.shards_[s].tensors()) {
      if (out.tensors_.count(name)) {
        return Status::Error(ErrorCode::VerifyFailed, "duplicate tensor across shards: " + name);
      }
      out.tensors_[name] = TensorLoc{s, &info};
    }
  }
  return out;
}

const TensorInfo* Qwen4Checkpoint::info(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : it->second.info;
}

const uint8_t* Qwen4Checkpoint::data(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) return nullptr;
  return shards_[it->second.shard].data_ptr(name);
}

Status Qwen4Checkpoint::validate() const {
  std::vector<std::string> errors;
  size_t error_count = 0;
  auto add_error = [&](std::string msg) {
    ++error_count;
    if (errors.size() < 80) errors.push_back(std::move(msg));
  };
  auto expect = [&](const std::string& name, DType dt, std::vector<uint64_t> shape) {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
      add_error("missing tensor: " + name);
      return;
    }
    const auto* ti = it->second.info;
    if (ti->dtype != dt) {
      add_error("dtype mismatch: " + name + " expected " + dtype_name(dt) + " got " + dtype_name(ti->dtype));
    }
    if (ti->shape != shape) {
      std::ostringstream oss;
      oss << "shape mismatch: " << name << " expected [";
      for (size_t i = 0; i < shape.size(); ++i) oss << (i ? "," : "") << shape[i];
      oss << "] got [";
      for (size_t i = 0; i < ti->shape.size(); ++i) oss << (i ? "," : "") << ti->shape[i];
      oss << "]";
      add_error(oss.str());
    }
  };

  const uint32_t H = config_.hidden_size;
  const uint32_t E = config_.num_experts;
  const uint32_t I = config_.moe_intermediate_size;
  const uint32_t SI = config_.shared_expert_intermediate_size;

  expect("model.language_model.embed_tokens.weight", DType::BF16, {config_.vocab_size, H});
  expect("model.language_model.hyper_connection_mixer.hc_norm.weight", DType::BF16, {config_.hc_count * H});
  expect("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", DType::BF16,
         {config_.hc_lowrank, config_.hc_count * H});
  expect("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", DType::BF16,
         {config_.hc_count * H, config_.hc_lowrank});
  expect("lm_head.weight", DType::BF16, {config_.vocab_size, H});

  for (uint32_t layer = 0; layer < config_.num_layers; ++layer) {
    const std::string p = "model.language_model.layers." + std::to_string(layer) + ".";
    const bool linear = config_.layer_types[layer] == "linear_attention";
    if (linear) {
      expect(p + "linear_attn.in_proj_qkv.weight", DType::BF16,
             {2ull * config_.linear_num_key_heads * config_.linear_key_head_dim +
                  config_.linear_num_value_heads * config_.linear_value_head_dim,
              H});
      expect(p + "linear_attn.in_proj_z.weight", DType::BF16,
             {static_cast<uint64_t>(config_.linear_num_value_heads) * config_.linear_value_head_dim, H});
      expect(p + "linear_attn.in_proj_a.weight", DType::BF16, {config_.linear_num_value_heads, H});
      expect(p + "linear_attn.in_proj_b.weight", DType::BF16, {config_.linear_num_value_heads, H});
      expect(p + "linear_attn.conv1d.weight", DType::BF16,
             {static_cast<uint64_t>(config_.linear_num_key_heads) * 2 * config_.linear_key_head_dim +
                  static_cast<uint64_t>(config_.linear_num_value_heads) * config_.linear_value_head_dim,
              1, config_.linear_conv_kernel_dim});
      expect(p + "linear_attn.A_log", DType::BF16, {config_.linear_num_value_heads});
      expect(p + "linear_attn.dt_bias", DType::BF16, {config_.linear_num_value_heads});
      expect(p + "linear_attn.norm.weight", DType::BF16, {config_.linear_value_head_dim});
      expect(p + "linear_attn.out_proj.weight", DType::BF16,
             {H, static_cast<uint64_t>(config_.linear_num_value_heads) * config_.linear_value_head_dim});
    } else {
      expect(p + "self_attn.q_proj.weight", DType::BF16,
             {2ull * config_.num_attention_heads * config_.head_dim, H});
      expect(p + "self_attn.k_proj.weight", DType::BF16,
             {static_cast<uint64_t>(config_.num_key_value_heads) * config_.head_dim, H});
      expect(p + "self_attn.v_proj.weight", DType::BF16,
             {static_cast<uint64_t>(config_.num_key_value_heads) * config_.head_dim, H});
      expect(p + "self_attn.o_proj.weight", DType::BF16,
             {H, static_cast<uint64_t>(config_.num_attention_heads) * config_.head_dim});
      expect(p + "self_attn.q_norm.weight", DType::BF16, {config_.head_dim});
      expect(p + "self_attn.k_norm.weight", DType::BF16, {config_.head_dim});
      expect(p + "self_attn.indexer.index_qk_proj.weight", DType::BF16,
             {static_cast<uint64_t>(config_.indexer_head_dim) * 5, H});
      expect(p + "self_attn.indexer.q_layernorm.weight", DType::BF16, {config_.indexer_head_dim});
      expect(p + "self_attn.indexer.k_layernorm.weight", DType::BF16, {config_.indexer_head_dim});
    }

    expect(p + "mlp.gate.weight", DType::BF16, {E, H});
    expect(p + "mlp.shared_expert.gate_proj.weight", DType::BF16, {SI, H});
    expect(p + "mlp.shared_expert.up_proj.weight", DType::BF16, {SI, H});
    expect(p + "mlp.shared_expert.down_proj.weight", DType::BF16, {H, SI});
    expect(p + "mlp.shared_expert_gate.weight", DType::BF16, {1, H});

    for (uint32_t e = 0; e < E; ++e) {
      const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
      expect(ep + "gate_proj.weight", DType::FP8E4M3, {I, H});
      expect(ep + "up_proj.weight", DType::FP8E4M3, {I, H});
      expect(ep + "down_proj.weight", DType::FP8E4M3, {H, I});
      expect(ep + "gate_proj.weight_scale_inv", DType::FP32, {I / 128, H / 128});
      expect(ep + "up_proj.weight_scale_inv", DType::FP32, {I / 128, H / 128});
      expect(ep + "down_proj.weight_scale_inv", DType::FP32, {H / 128, I / 128});
    }

    for (const char* hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
      const std::string hp = p + hc;
      expect(hp + "block_inject_weight.weight", DType::BF16, {config_.hc_count, config_.hc_count * H});
      expect(hp + "hc_norm.weight", DType::BF16, {config_.hc_count * H});
      expect(hp + "input_mix_weight_down.weight", DType::BF16,
             {config_.hc_lowrank, config_.hc_count * H});
      expect(hp + "input_mix_weight_up.weight", DType::BF16,
             {config_.hc_count * H, config_.hc_lowrank});
    }
  }

  // Layer-1 PLE: GPU projections + 128 pinned-host FP8 n-gram shards.
  {
    const std::string p = "model.language_model.layers.1.ple.";
    expect(p + "key_proj.weight", DType::BF16, {4ull * config_.ple_embed_dim, H});
    expect(p + "value_proj.weight", DType::BF16, {config_.ple_embed_dim, H});
    expect(p + "conv1d.weight", DType::BF16, {4ull * config_.ple_embed_dim, 1, 4});
    expect(p + "norm_query.weight", DType::BF16, {4ull * config_.ple_embed_dim});
    expect(p + "norm_key.weight", DType::BF16, {4ull * config_.ple_embed_dim});
    expect(p + "norm_conv.weight", DType::BF16, {4ull * config_.ple_embed_dim});
    expect(p + "ple_embedding.ngram_embedding.weight_scale", DType::BF16, {1});
    for (uint32_t s = 0; s < config_.split_ngram_parts; ++s) {
      expect(p + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight", DType::FP8E4M3,
             {1250028, 128});
    }
    expect(p + "ple_embedding.ngram_heads_offsets", DType::I64, {16});
    expect(p + "ple_embedding.ngram_heads_vocab_sizes", DType::I64, {16});
    expect(p + "ple_embedding.layer_multipliers", DType::I64, {3});
  }

  // MTP is optional (language-model-only serving). Validate its presence loosely.
  if (tensors_.count("mtp.pre_fc_norm_embedding.weight")) {
    expect("mtp.pre_fc_norm_embedding.weight", DType::BF16, {H});
    expect("mtp.pre_fc_norm_hidden.weight", DType::BF16, {config_.hc_count * H});
    expect("mtp.layers.0.self_attn.q_proj.weight", DType::BF16,
           {2ull * config_.num_attention_heads * config_.head_dim, H});
  }

  if (error_count > 0) {
    std::ostringstream oss;
    oss << error_count << " tensor validation error(s)";
    if (error_count > errors.size()) oss << " (first " << errors.size() << " shown)";
    for (const auto& e : errors) oss << "\n  " << e;
    return Status::Error(ErrorCode::VerifyFailed, oss.str());
  }
  return Status::Ok();
}

WeightPlan Qwen4Checkpoint::plan(uint32_t tp, uint32_t ep) const {
  WeightPlan p;
  p.tp = std::max<uint32_t>(1, tp);
  p.ep = std::max<uint32_t>(1, ep);

  for (const auto& [name, loc] : tensors_) {
    const uint64_t bytes = loc.info->byte_size;
    p.total_tensor_bytes += bytes;
    if (name.find("ngram_embedding.shard_") != std::string::npos) {
      p.ngram_bytes += bytes;
    } else if (starts_with(name, "mtp.")) {
      p.mtp_bytes += bytes;
    } else if (name.find(".mlp.experts.") != std::string::npos) {
      p.expert_bytes += bytes;
    } else {
      p.dense_bytes += bytes;
      if (name == "model.language_model.embed_tokens.weight" || name == "lm_head.weight") {
        p.embed_lm_bytes += bytes;
      }
    }
  }

  p.dense_bytes_per_rank = (p.dense_bytes + p.tp - 1) / p.tp;
  p.expert_bytes_per_rank = (p.expert_bytes + p.ep - 1) / p.ep;
  p.embed_lm_bytes_per_rank = (p.embed_lm_bytes + p.tp - 1) / p.tp;
  p.host_ngram_bytes_per_rank = (p.ngram_bytes + p.tp - 1) / p.tp;
  p.total_hbm_bytes_per_rank = p.dense_bytes_per_rank + p.expert_bytes_per_rank;

  if (p.total_tensor_bytes != p.dense_bytes + p.expert_bytes + p.ngram_bytes + p.mtp_bytes) {
    p.errors.push_back("tensor byte accounting mismatch");
  }
  if (p.expert_bytes % p.ep != 0) {
    p.errors.push_back("routed expert bytes are not divisible by EP");
  }
  return p;
}

}  // namespace finfer::qwen4
