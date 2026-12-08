#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "test_util.hpp"
#include "finfer/models/qwen4_checkpoint.hpp"
#include "finfer/models/qwen4_placement.hpp"
#include "finfer/models/qwen4_weights.hpp"

using bf16 = __nv_bfloat16;
using finfer::qwen4::Qwen4Checkpoint;
using finfer::qwen4::Qwen4Placement;
using finfer::qwen4::Qwen4RankWeights;

namespace {

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return {};
  ifs.seekg(0, std::ios::end);
  const auto n = static_cast<size_t>(ifs.tellg());
  ifs.seekg(0);
  std::vector<uint8_t> buf(n);
  ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n));
  return buf;
}

std::string first_full_attention_layer(const finfer::qwen4::Qwen4Config& cfg) {
  for (uint32_t i = 0; i < cfg.layer_types.size(); ++i) {
    if (cfg.layer_types[i] == "full_attention") return std::to_string(i);
  }
  return {};
}

void check_slice(const Qwen4RankWeights& w, const std::string& name, const std::string& ref_path,
                 bool is_bf16) {
  const auto& dev = w.tensor(name);
  const auto ref = read_file(ref_path);
  FINFER_CHECK(!ref.empty());
  FINFER_CHECK_EQ(dev.bytes, ref.size());
  std::vector<uint8_t> got(dev.bytes);
  FINFER_CHECK(dev.copy_to_host(got.data(), got.size()).ok());

  if (is_bf16) {
    const auto* g = reinterpret_cast<const bf16*>(got.data());
    const auto* r = reinterpret_cast<const bf16*>(ref.data());
    float max_abs = 0.0f;
    for (size_t i = 0; i < got.size() / 2; ++i) {
      max_abs = std::max(max_abs, std::fabs(__bfloat162float(g[i]) - __bfloat162float(r[i])));
    }
    std::printf("  %-70s max_abs=%.6f\n", name.c_str(), max_abs);
    FINFER_CHECK(max_abs == 0.0f);
  } else {
    size_t mismatches = 0;
    for (size_t i = 0; i < got.size(); ++i) mismatches += got[i] != ref[i] ? 1 : 0;
    std::printf("  %-70s byte_mismatches=%zu\n", name.c_str(), mismatches);
    FINFER_CHECK_EQ(mismatches, static_cast<size_t>(0));
  }
}

}  // namespace

FINFER_TEST(qwen4_weights_rank1_slices) {
  auto ckpt = Qwen4Checkpoint::open(FINFER_QWEN4_MODEL_DIR);
  if (!ckpt.ok()) std::fprintf(stderr, "%s\n", ckpt.status().message.c_str());
  FINFER_CHECK(ckpt.ok());
  const auto& cfg = ckpt.value().config();

  auto placement = Qwen4Placement::build(cfg, 2, 2);
  if (!placement.ok()) std::fprintf(stderr, "%s\n", placement.status().message.c_str());
  FINFER_CHECK(placement.ok());

  // Rank 1 alone fits on one GPU; rank 0 must not be loaded in this process.
  auto weights = Qwen4RankWeights::load(ckpt.value(), placement.value(), 1, 0);
  if (!weights.ok()) std::fprintf(stderr, "%s\n", weights.status().message.c_str());
  FINFER_CHECK(weights.ok());
  const auto& w = *weights.value();

  const std::string root = FINFER_QWEN4_WEIGHTS_REF_DIR;
  const std::string layer = first_full_attention_layer(cfg);
  FINFER_CHECK(!layer.empty());
  const std::string prefix = "model.language_model.layers." + layer + ".";
  const std::string q_proj = prefix + "self_attn.q_proj.weight";
  const std::string o_proj = prefix + "self_attn.o_proj.weight";
  const std::string expert = "model.language_model.layers.0.mlp.experts.128.gate_proj.weight";

  check_slice(w, q_proj, root + "/" + q_proj + "/slice.bin", true);
  check_slice(w, o_proj, root + "/" + o_proj + "/slice.bin", true);
  check_slice(w, expert, root + "/" + expert + "/slice.bin", false);

  // GDN layer 0 holds rank-local shapes for TP2.
  const auto& g = w.gdn(0);
  FINFER_CHECK_EQ(g.in_qkv.bytes, static_cast<size_t>(4096) * 2048 * 2);
  FINFER_CHECK_EQ(g.in_z.bytes, static_cast<size_t>(2048) * 2048 * 2);
  FINFER_CHECK_EQ(g.in_a.bytes, static_cast<size_t>(16) * 2048 * 2);
  FINFER_CHECK_EQ(g.in_b.bytes, static_cast<size_t>(16) * 2048 * 2);
  FINFER_CHECK_EQ(g.conv_w.bytes, static_cast<size_t>(4096) * 4 * 2);
  FINFER_CHECK_EQ(g.norm_w.bytes, static_cast<size_t>(128) * 2);
  FINFER_CHECK_EQ(g.out_proj.bytes, static_cast<size_t>(2048) * 2048 * 2);

  // Non-local experts, the host n-gram table and the MTP head stay unmapped.
  const auto missing = [&](const std::string& name) {
    try {
      (void)w.tensor(name);
    } catch (const std::out_of_range&) {
      return true;
    }
    return false;
  };
  FINFER_CHECK(missing("model.language_model.layers.0.mlp.experts.0.gate_proj.weight"));
  FINFER_CHECK(missing("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"));
  FINFER_CHECK(missing("mtp.layers.0.self_attn.q_proj.weight"));
}
