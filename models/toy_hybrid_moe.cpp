#include "models/toy_hybrid_moe.hpp"

#include <algorithm>
#include <memory>

namespace finfer::models {

ModelGraph build_toy_hybrid_moe(const ParallelConfig& topo) {
  SingleNodeTopology t(topo);
  ModelGraphBuilder b("toy-hybrid-moe", topo);
  constexpr uint32_t kHidden = 512;
  constexpr uint32_t kInter = 256;
  constexpr uint32_t kExperts = 8;
  constexpr uint32_t kTopK = 2;
  constexpr uint32_t kLayers = 4;

  b.add_state(StateDesc::paged("kv", /*bytes_per_token=*/2048, /*page_tokens=*/16));
  b.add_state(StateDesc::per_seq_slot("recurrent", /*bytes_per_seq=*/262144));

  auto x = b.add_buffer("hidden", DType::BF16, BufferKind::Input, 2048ull * kHidden);
  auto ws = b.add_buffer("ws", DType::BF16, BufferKind::Workspace, 2048ull * kHidden * 2);
  auto out = b.add_buffer("logits", DType::FP32, BufferKind::Output, 2048ull * 1024);

  const uint64_t dense_elems = static_cast<uint64_t>(kLayers) * kHidden * kHidden * 4 / t.weight_shard_factor(WeightRole::DenseOrRecurrent);
  const uint64_t moe_elems = static_cast<uint64_t>(kLayers) * kExperts * 3 * kHidden * kInter / t.weight_shard_factor(WeightRole::RoutedExpert);
  auto w_dense = b.add_buffer("w_dense", DType::BF16, BufferKind::Weight, dense_elems, WeightRole::DenseOrRecurrent);
  auto w_moe = b.add_buffer("w_moe", DType::MXFP4, BufferKind::Weight, moe_elems, WeightRole::RoutedExpert);

  b.add_program("prefill", /*graph_enabled=*/false, /*max_tokens=*/2048, /*max_seqs=*/32);
  b.add_program("decode", /*graph_enabled=*/true, /*max_tokens=*/64, /*max_seqs=*/64);

  auto populate = [&](const std::string& prog) {
    auto k = [&](const char* n) {
      return std::vector<DispatchedKernel>{{WhenPredicate{}, std::make_shared<StubKernelImpl>(n)}};
    };
    {
      OpNode op;
      op.name = "gdn_layers";
      op.kind = OpKind::RecurrentStep;
      op.reads = {{x, DType::BF16}, {w_dense, DType::BF16}};
      op.writes = {{ws, DType::BF16}};
      op.cost.compute_dtype = DType::BF16;
      op.cost.flops_per_token = 2.0 * kHidden * kHidden * 4.0 / topo.attn_tp;
      op.cost.weight_bytes = tensor_bytes(DType::BF16, kHidden * kHidden * 4 / topo.attn_tp);
      op.cost.state_bytes_per_seq = 262144 / 3;
      op.cost.repeat = 3;
      op.variants = k("toy_gdn");
      b.add_op(prog, std::move(op));
    }
    {
      OpNode op;
      op.name = "attn_layer";
      op.kind = OpKind::Attention;
      op.reads = {{ws, DType::BF16}};
      op.writes = {{ws, DType::BF16}};
      op.cost.compute_dtype = DType::FP8E4M3;
      op.cost.flops_per_kv_token = 4.0 * kHidden / topo.attn_tp;
      op.cost.kv_bytes_per_kv_token = 2048 / topo.attn_tp;
      op.cost.repeat = 1;
      op.variants = k("toy_attn");
      b.add_op(prog, std::move(op));
    }
    if (topo.moe_ep > 1) {
      OpNode op;
      op.name = "moe_alltoall";
      op.kind = OpKind::MoEAllToAll;
      op.reads = {{ws, DType::BF16}};
      op.writes = {{ws, DType::BF16}};
      op.cost.comm_bytes_per_token = static_cast<uint64_t>(kHidden) * 2 * kTopK;
      op.cost.comm_group_size = topo.moe_ep;
      op.cost.repeat = kLayers;
      op.cost.is_moe_routed = true;
      op.variants = k("toy_a2a");
      b.add_op(prog, std::move(op));
    }
    {
      OpNode op;
      op.name = "moe_grouped_gemm";
      op.kind = OpKind::GroupedGemm;
      op.reads = {{ws, DType::BF16}, {w_moe, DType::MXFP4}};
      op.writes = {{out, DType::FP32}};
      op.cost.compute_dtype = DType::FP8E4M3;
      op.cost.flops_per_token = 2.0 * 3.0 * kHidden * kInter * kTopK;
      op.cost.weight_bytes = tensor_bytes(DType::MXFP4, kExperts * 3ull * kHidden * kInter / topo.world_size);
      op.cost.repeat = kLayers;
      op.cost.is_moe_routed = true;
      op.variants = k("toy_moe_gemm");
      b.add_op(prog, std::move(op));
    }
    if (topo.attn_tp > 1) {
      OpNode op;
      op.name = "tp_allreduce";
      op.kind = OpKind::CollectiveAllReduce;
      op.reads = {{ws, DType::BF16}};
      op.writes = {{ws, DType::BF16}};
      op.cost.comm_bytes_per_token = static_cast<uint64_t>(kHidden) * 2;
      op.cost.comm_group_size = topo.attn_tp;
      op.cost.repeat = kLayers;
      op.variants = k("toy_ar");
      b.add_op(prog, std::move(op));
    }
  };

  populate("prefill");
  populate("decode");
  return b.build();
}

}  // namespace finfer::models
