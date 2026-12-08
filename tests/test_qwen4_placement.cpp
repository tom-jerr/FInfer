#include <cstdint>
#include <iostream>
#include <string>

#include "test_util.hpp"
#include "finfer/models/qwen4_placement.hpp"

using namespace finfer;
using namespace finfer::qwen4;

namespace {

std::string layer_prefix(uint32_t layer) {
  return "model.language_model.layers." + std::to_string(layer) + ".";
}

void check_spans(const std::vector<Span>& got, const std::vector<Span>& want) {
  FINFER_CHECK_EQ(got.size(), want.size());
  for (size_t i = 0; i < want.size(); ++i) {
    FINFER_CHECK_EQ(got[i].begin, want[i].begin);
    FINFER_CHECK_EQ(got[i].end, want[i].end);
  }
}

}  // namespace

FINFER_TEST(qwen4_placement_tp2_ep2) {
  auto cfg_res = Qwen4Config::load(FINFER_QWEN4_MODEL_DIR);
  if (!cfg_res.ok()) std::cerr << cfg_res.status().message << "\n";
  FINFER_CHECK(cfg_res.ok());
  const auto& cfg = cfg_res.value();

  auto built = Qwen4Placement::build(cfg, 2, 2);
  if (!built.ok()) std::cerr << built.status().message << "\n";
  FINFER_CHECK(built.ok());
  const auto& placement = built.value();

  uint32_t dsa_layer = UINT32_MAX;
  uint32_t gdn_layer = UINT32_MAX;
  for (uint32_t i = 0; i < cfg.layer_types.size(); ++i) {
    if (cfg.layer_types[i] == "full_attention" && dsa_layer == UINT32_MAX) dsa_layer = i;
    if (cfg.layer_types[i] == "linear_attention" && gdn_layer == UINT32_MAX) gdn_layer = i;
  }
  FINFER_CHECK(dsa_layer != UINT32_MAX);
  FINFER_CHECK(gdn_layer != UINT32_MAX);
  const std::string dsa = layer_prefix(dsa_layer);
  const std::string gdn = layer_prefix(gdn_layer);

  // DSA q_proj is column-parallel: rank 0 gets the first half of the output rows.
  {
    const auto s = placement.slice(dsa + "self_attn.q_proj.weight", 0);
    FINFER_CHECK(!s.replicated);
    FINFER_CHECK(!s.allreduce_after);
    check_spans(s.rows, {{0, 4096}});
    const auto s1 = placement.slice(dsa + "self_attn.q_proj.weight", 1);
    check_spans(s1.rows, {{4096, 8192}});
  }

  // DSA o_proj is row-parallel: rank 0 gets the first half of the input columns.
  {
    const auto s = placement.slice(dsa + "self_attn.o_proj.weight", 0);
    FINFER_CHECK(!s.replicated);
    FINFER_CHECK(s.allreduce_after);
    FINFER_CHECK(s.rows.empty());
    FINFER_CHECK_EQ(s.cols.begin, static_cast<uint64_t>(0));
    FINFER_CHECK_EQ(s.cols.end, static_cast<uint64_t>(2048));
    const auto s1 = placement.slice(dsa + "self_attn.o_proj.weight", 1);
    FINFER_CHECK_EQ(s1.cols.begin, static_cast<uint64_t>(2048));
    FINFER_CHECK_EQ(s1.cols.end, static_cast<uint64_t>(4096));
  }

  // GDN in_proj_qkv packs q (16 key heads), k (16 key heads), v (32 value heads).
  const std::vector<Span> qkv_rank0 = {{0, 1024}, {2048, 3072}, {4096, 6144}};
  const std::vector<Span> qkv_rank1 = {{1024, 2048}, {3072, 4096}, {6144, 8192}};
  {
    const auto s = placement.slice(gdn + "linear_attn.in_proj_qkv.weight", 0);
    FINFER_CHECK(!s.replicated);
    check_spans(s.rows, qkv_rank0);
    check_spans(placement.slice(gdn + "linear_attn.in_proj_qkv.weight", 1).rows, qkv_rank1);
  }
  // conv1d channels follow the same q/k/v head split.
  {
    const auto s = placement.slice(gdn + "linear_attn.conv1d.weight", 0);
    FINFER_CHECK(!s.replicated);
    check_spans(s.rows, qkv_rank0);
    check_spans(placement.slice(gdn + "linear_attn.conv1d.weight", 1).rows, qkv_rank1);
  }

  // GDN z/a projections split output rows; out_proj splits input columns.
  {
    const auto z = placement.slice(gdn + "linear_attn.in_proj_z.weight", 0);
    FINFER_CHECK(!z.replicated);
    check_spans(z.rows, {{0, 2048}});
    const auto a = placement.slice(gdn + "linear_attn.in_proj_a.weight", 0);
    FINFER_CHECK(!a.replicated);
    check_spans(a.rows, {{0, 16}});
    const auto out = placement.slice(gdn + "linear_attn.out_proj.weight", 0);
    FINFER_CHECK(!out.replicated);
    FINFER_CHECK(out.allreduce_after);
    FINFER_CHECK_EQ(out.cols.begin, static_cast<uint64_t>(0));
    FINFER_CHECK_EQ(out.cols.end, static_cast<uint64_t>(2048));
  }

  // DSA k/v projections split the KV heads.
  {
    check_spans(placement.slice(dsa + "self_attn.k_proj.weight", 0).rows, {{0, 256}});
    check_spans(placement.slice(dsa + "self_attn.k_proj.weight", 1).rows, {{256, 512}});
    check_spans(placement.slice(dsa + "self_attn.v_proj.weight", 0).rows, {{0, 256}});
    check_spans(placement.slice(dsa + "self_attn.v_proj.weight", 1).rows, {{256, 512}});
  }

  // DSA indexer and the whole MTP head are replicated in M3.
  {
    const auto indexer = placement.slice(dsa + "self_attn.indexer.index_qk_proj.weight", 0);
    FINFER_CHECK(indexer.replicated);
    FINFER_CHECK(indexer.rows.empty());
    const auto mtp_q = placement.slice("mtp.layers.0.self_attn.q_proj.weight", 1);
    FINFER_CHECK(mtp_q.replicated);
    FINFER_CHECK(mtp_q.rows.empty());
    const auto mtp_expert = placement.slice("mtp.layers.0.mlp.experts.0.gate_proj.weight", 1);
    FINFER_CHECK(mtp_expert.replicated);
    FINFER_CHECK(mtp_expert.rows.empty());
    FINFER_CHECK_EQ(mtp_expert.cols.begin, static_cast<uint64_t>(0));
    FINFER_CHECK_EQ(mtp_expert.cols.end, static_cast<uint64_t>(0));
  }

  // Routed experts are EP2 contiguous: rank0 0-127, rank1 128-255.
  FINFER_CHECK_EQ(placement.local_expert_begin(0), static_cast<uint32_t>(0));
  FINFER_CHECK_EQ(placement.local_expert_end(0), static_cast<uint32_t>(128));
  FINFER_CHECK_EQ(placement.local_expert_begin(1), static_cast<uint32_t>(128));
  FINFER_CHECK_EQ(placement.local_expert_end(1), static_cast<uint32_t>(256));
  FINFER_CHECK(placement.is_local_expert(0, 0));
  FINFER_CHECK(placement.is_local_expert(0, 127));
  FINFER_CHECK(!placement.is_local_expert(0, 128));
  FINFER_CHECK(placement.is_local_expert(1, 128));
  FINFER_CHECK(placement.is_local_expert(1, 255));
  FINFER_CHECK(!placement.is_local_expert(1, 127));

  // Embeddings, lm_head, router, HC and the shared expert are replicated.
  {
    const auto emb = placement.slice("model.language_model.embed_tokens.weight", 0);
    FINFER_CHECK(emb.replicated);
    FINFER_CHECK(emb.rows.empty());
    FINFER_CHECK(placement.slice("lm_head.weight", 1).replicated);
    const auto router = placement.slice(gdn + "mlp.gate.weight", 0);
    FINFER_CHECK(router.replicated);
    const auto shared = placement.slice(gdn + "mlp.shared_expert.gate_proj.weight", 0);
    FINFER_CHECK(shared.replicated);
    const auto hc = placement.slice(gdn + "attn_hyper_connection.hc_norm.weight", 0);
    FINFER_CHECK(hc.replicated);
  }
}
