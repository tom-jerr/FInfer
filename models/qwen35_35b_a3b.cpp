#include "models/qwen35_35b_a3b.hpp"

#include <algorithm>
#include <memory>

namespace finfer::models {

// ponytail: exact HF config.json head/layer dims to be synced against real checkpoint in Phase 3.
ModelGraph build_qwen35_35b_a3b_mxfp4(const ParallelConfig& topo,
                                      std::optional<uint32_t> num_layers_opt) {
  SingleNodeTopology t(topo);
  ModelGraphBuilder b("Qwen3.5-35B-A3B-MXFP4-FP8KV-FP8Attn", topo);

  const uint32_t layers = num_layers_opt.value_or(40u);
  const uint32_t attn_layers = std::max<uint32_t>(1, layers / 4);
  const uint32_t gdn_layers = layers - attn_layers;

  constexpr uint64_t kHidden = 2048;
  constexpr uint64_t kVocab = 152064;
  constexpr uint64_t kMoeInter = 512;
  constexpr uint64_t kSharedInter = 2048;
  constexpr uint64_t kExperts = 256;
  constexpr uint64_t kTopK = 8;
  constexpr uint64_t kQHeads = 16;
  constexpr uint64_t kKvHeads = 2;
  constexpr uint64_t kHeadDim = 256;

  // FP8 KV cache across Full-Attn layers: 2 (K+V) * kKvHeads * kHeadDim * 1 byte * attn_layers.
  const uint64_t kv_bytes_per_tok =
      (2ull * kKvHeads * kHeadDim * attn_layers) / std::max<uint32_t>(1, topo.attn_tp);
  // GDN recurrent conv + delta-state per sequence across GDN layers (~1 MiB/layer sharded by attn_tp).
  const uint64_t gdn_bytes_per_seq =
      (1048576ull * gdn_layers) / std::max<uint32_t>(1, topo.attn_tp);

  b.add_state(StateDesc::paged("fp8_kv", std::max<uint64_t>(256, kv_bytes_per_tok), /*page_tokens=*/16));
  if (gdn_layers > 0) {
    b.add_state(StateDesc::per_seq_slot("gdn_state", std::max<uint64_t>(4096, gdn_bytes_per_seq)));
  }

  auto x = b.add_buffer("hidden", DType::BF16, BufferKind::Input, 4096ull * kHidden);
  auto act = b.add_buffer("act_ws", DType::BF16, BufferKind::Workspace, 4096ull * kHidden * 4);
  auto logits = b.add_buffer("logits", DType::FP32, BufferKind::Output, 128ull * kVocab);

  // Sharded weight budgets (~18.4 GiB total at world_size=1, fits 24 GiB RTX 4090).
  const uint64_t routed_elems_per_layer = kExperts * 3ull * kHidden * kMoeInter;
  const uint64_t routed_elems_rank =
      (layers * routed_elems_per_layer) / t.weight_shard_factor(WeightRole::RoutedExpert);
  const uint64_t shared_elems_per_layer = 3ull * kHidden * kSharedInter;
  const uint64_t gdn_elems_per_layer = 10ull * kHidden * kHidden;
  const uint64_t attn_elems_per_layer =
      kHidden * (kQHeads * kHeadDim + 2 * kKvHeads * kHeadDim) + (kQHeads * kHeadDim) * kHidden;
  const uint64_t dense_fp8_rank =
      (layers * shared_elems_per_layer + gdn_layers * gdn_elems_per_layer + attn_layers * attn_elems_per_layer) /
      t.weight_shard_factor(WeightRole::DenseOrRecurrent);
  const uint64_t embed_lmhead_bf16 = 2ull * kVocab * kHidden;

  auto w_moe = b.add_buffer("w_moe_mxfp4", DType::MXFP4, BufferKind::Weight, routed_elems_rank,
                            WeightRole::RoutedExpert);
  auto w_dense = b.add_buffer("w_dense_fp8", DType::FP8E4M3, BufferKind::Weight, dense_fp8_rank,
                              WeightRole::DenseOrRecurrent);
  auto w_embed = b.add_buffer("w_embed_lmhead", DType::BF16, BufferKind::Weight, embed_lmhead_bf16,
                              WeightRole::Replicated);

  b.add_program("prefill", /*graph_enabled=*/false, /*max_tokens=*/4096, /*max_seqs=*/64);
  b.add_program("decode", /*graph_enabled=*/true, /*max_tokens=*/128, /*max_seqs=*/128);

  auto populate = [&](const std::string& prog, uint32_t max_tok) {
    auto single = [&](const char* n) {
      return std::vector<DispatchedKernel>{{WhenPredicate{}, std::make_shared<StubKernelImpl>(n)}};
    };

    if (gdn_layers > 0) {
      OpNode op;
      op.name = "gdn_linear_attn";
      op.kind = OpKind::RecurrentStep;
      op.reads = {{x, DType::BF16}, {w_dense, DType::FP8E4M3}};
      op.writes = {{act, DType::BF16}};
      op.cost.compute_dtype = DType::BF16;
      op.cost.flops_per_token = 2.0 * static_cast<double>(gdn_elems_per_layer) / topo.attn_tp;
      op.cost.weight_bytes = tensor_bytes(DType::FP8E4M3, gdn_elems_per_layer / topo.attn_tp);
      op.cost.state_bytes_per_seq = (1048576ull * 2) / topo.attn_tp;
      op.cost.repeat = gdn_layers;
      op.variants = single("qwen35_gdn_step");
      b.add_op(prog, std::move(op));
    }

    {
      OpNode op;
      op.name = "fp8_attention";
      op.kind = OpKind::Attention;
      op.reads = {{act, DType::BF16}, {w_dense, DType::FP8E4M3}};
      op.writes = {{act, DType::BF16}};
      op.cost.compute_dtype = DType::FP8E4M3;
      op.cost.flops_per_token = 2.0 * static_cast<double>(attn_elems_per_layer) / topo.attn_tp;
      op.cost.flops_per_kv_token = 4.0 * static_cast<double>(kQHeads * kHeadDim) / topo.attn_tp;
      op.cost.weight_bytes = tensor_bytes(DType::FP8E4M3, attn_elems_per_layer / topo.attn_tp);
      op.cost.kv_bytes_per_kv_token = (2ull * kKvHeads * kHeadDim) / topo.attn_tp;
      op.cost.repeat = attn_layers;
      op.variants = single("qwen35_fp8_attn");
      b.add_op(prog, std::move(op));
    }

    if (topo.moe_ep > 1) {
      OpNode op;
      op.name = "moe_alltoall_dispatch_combine";
      op.kind = OpKind::MoEAllToAll;
      op.reads = {{act, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      // Dispatch + combine payload in BF16/FP8 per routed token across EP ranks.
      op.cost.comm_bytes_per_token = kHidden * 2ull * kTopK * 2ull;
      op.cost.comm_group_size = topo.moe_ep;
      op.cost.repeat = layers;
      op.cost.is_moe_routed = true;
      op.variants = single("qwen35_ep_a2a");
      b.add_op(prog, std::move(op));
    }

    {
      OpNode op;
      op.name = "moe_mxfp4_grouped_gemm";
      op.kind = OpKind::GroupedGemm;
      op.reads = {{act, DType::BF16}, {w_moe, DType::MXFP4}};
      op.writes = {{act, DType::BF16}};
      // On sm_89 (RTX 4090), MXFP4 weights dequantize in registers to FP8 Tensor Cores.
      op.cost.compute_dtype = DType::FP8E4M3;
      op.cost.flops_per_token = 2.0 * 3.0 * static_cast<double>(kHidden * kMoeInter * kTopK);
      op.cost.weight_bytes = tensor_bytes(DType::MXFP4, routed_elems_per_layer / topo.world_size);
      op.cost.repeat = layers;
      op.cost.is_moe_routed = true;
      // Two tiled variants demonstrating clean WhenPredicate coverage over [1, max_tok].
      op.variants = {
          {{"tokens", 1, 16}, std::make_shared<StubKernelImpl>("mxfp4_gemm_sm89_small")},
          {{"tokens", 17, max_tok}, std::make_shared<StubKernelImpl>("mxfp4_gemm_sm89_large")},
      };
      b.add_op(prog, std::move(op));
    }

    {
      OpNode op;
      op.name = "shared_expert_gemm";
      op.kind = OpKind::Gemm;
      op.reads = {{act, DType::BF16}, {w_dense, DType::FP8E4M3}};
      op.writes = {{act, DType::BF16}};
      op.cost.compute_dtype = DType::FP8E4M3;
      op.cost.flops_per_token = 2.0 * static_cast<double>(shared_elems_per_layer) / topo.attn_tp;
      op.cost.weight_bytes = tensor_bytes(DType::FP8E4M3, shared_elems_per_layer / topo.attn_tp);
      op.cost.repeat = layers;
      op.variants = single("qwen35_shared_mlp");
      b.add_op(prog, std::move(op));
    }

    if (topo.moe_tp > 1) {
      // MoE-TP requires reducing partial expert outputs across moe_tp ranks (and gathering DP tokens if DP > 1).
      const uint64_t dp_mult = std::min<uint64_t>(topo.attn_dp, topo.moe_tp);
      OpNode op;
      op.name = "moe_tp_allreduce";
      op.kind = OpKind::CollectiveAllReduce;
      op.reads = {{act, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      op.cost.comm_bytes_per_token = kHidden * 2ull * dp_mult * (dp_mult > 1 ? 2ull : 1ull);
      op.cost.comm_group_size = topo.moe_tp;
      op.cost.repeat = layers;
      op.variants = single("nccl_moe_tp_ar");
      b.add_op(prog, std::move(op));
    }

    if (topo.attn_tp > 1) {
      OpNode op;
      op.name = "tp_allreduce";
      op.kind = OpKind::CollectiveAllReduce;
      op.reads = {{act, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      op.cost.comm_bytes_per_token = kHidden * 2ull;
      op.cost.comm_group_size = topo.attn_tp;
      op.cost.repeat = layers;
      op.variants = single("nccl_allreduce_bf16");
      b.add_op(prog, std::move(op));
    }

    {
      OpNode op;
      op.name = "lm_head";
      op.kind = OpKind::Gemm;
      op.reads = {{act, DType::BF16}, {w_embed, DType::BF16}};
      op.writes = {{logits, DType::FP32}};
      op.cost.compute_dtype = DType::BF16;
      op.cost.flops_per_token = 2.0 * static_cast<double>(kVocab * kHidden);
      op.cost.weight_bytes = tensor_bytes(DType::BF16, kVocab * kHidden);
      op.cost.repeat = 1;
      op.variants = single("qwen35_lm_head");
      b.add_op(prog, std::move(op));
    }
  };

  populate("prefill", 4096);
  populate("decode", 128);
  return b.build();
}

}  // namespace finfer::models
