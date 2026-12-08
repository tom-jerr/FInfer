#include "models/qwen4_35b_a3b_fp8.hpp"

#include <algorithm>
#include <memory>
#include <string>

namespace finfer::models {

ModelGraph build_qwen4_35b_a3b_fp8(const ParallelConfig& topo,
                                   const Qwen4SimOptions& opts) {
  SingleNodeTopology t(topo);
  ModelGraphBuilder b("Qwen4-35B-A3B-FP8", topo);

  const uint32_t total_layers = opts.num_layers.value_or(40u);
  const uint32_t pp = std::max<uint32_t>(1, topo.pp);
  const uint32_t layers_stage = std::max<uint32_t>(1, total_layers / pp);
  const uint32_t attn_layers_total = std::max<uint32_t>(1, total_layers / 4);
  const uint32_t attn_layers = std::max<uint32_t>(1, attn_layers_total / pp);
  const uint32_t gdn_layers = (layers_stage > attn_layers) ? (layers_stage - attn_layers) : 0u;

  constexpr uint64_t kHidden = 2048;
  constexpr uint64_t kVocab = 248320;
  constexpr uint64_t kMoeInter = 512;
  constexpr uint64_t kSharedInter = 512;
  constexpr uint64_t kExperts = 256;
  constexpr uint64_t kTopK = 8;
  constexpr uint64_t kQHeads = 16;
  constexpr uint64_t kKvHeads = 2;
  constexpr uint64_t kHeadDim = 256;
  constexpr uint64_t kSparseBudget = 2048;
  constexpr uint64_t kGdnVHeads = 32;
  constexpr uint64_t kGdnHeadDim = 128;

  // Exact per-layer element counts verified from Qwen4-35B-A3B-FP8 safetensors:
  // 1) Routed MoE experts (FP8 E4M3 + ~0.3% FP32 block-128 scales):
  //    256 * 3 * 2048 * 512 = 805,306,368 elems/layer (30.007 GiB across 40 layers).
  constexpr uint64_t kRoutedElemsPerLayer = kExperts * 3ull * kHidden * kMoeInter;
  // 2) Gated DeltaNet (BF16):
  //    in_qkv [8192,2048] + in_z [4096,2048] + out [2048,4096] + in_a/b [64,2048] + conv1d = 33,720,000 elems/layer.
  constexpr uint64_t kGdnElemsPerLayer =
      8192ull * kHidden + 4096ull * kHidden + kHidden * 4096ull + 64ull * kHidden + 32768ull;
  // 3) Qwen Sparse Attention + Indexer (BF16):
  //    q_proj [8192,2048] (output-gated) + k [512,2048] + v [512,2048] + o [2048,4096] + indexer [640,2048]
  //    = 28,573,696 elems/layer (57.15 MB/layer, 0.532 GiB across 10 layers).
  constexpr uint64_t kAttnElemsPerLayer =
      8192ull * kHidden + 2ull * 512ull * kHidden + kHidden * 4096ull + 640ull * kHidden;
  // 4) Hyper-Connections (hc_count=4 -> 8192 wide, lowrank=256, 2 blocks/layer, BF16):
  //    2 * (256*8192 + 8192*256 + 4*8192) = 8,454,144 elems/layer (16.91 MB/layer, 0.639 GiB across 40 layers).
  constexpr uint64_t kHcElemsPerLayer = 2ull * (256ull * 8192ull * 2ull + 4ull * 8192ull);
  // 5) Shared Expert + Router Gate (BF16):
  //    shared: 3 * 2048 * 512 = 3,145,728; router gate: 256 * 2048 = 524,288 -> 3,670,016 elems/layer (7.34 MB/layer).
  constexpr uint64_t kSharedElemsPerLayer = 3ull * kHidden * kSharedInter + kExperts * kHidden;
  // 6) Layer-1 PLE GPU projections (key_proj [8192,2048] + value_proj [2048,2048] = 20,971,520 elems, 41.94 MB BF16).
  //    The 19.11 GiB n-gram table stays in CPU pinned RAM and streams [T, 2048] asynchronously during layer 0.
  constexpr uint64_t kPleGpuElems = 8192ull * kHidden + kHidden * kHidden;
  // 7. Untied embed_tokens + lm_head (2 * 248320 * 2048 BF16 = 1.895 GiB total).
  constexpr uint64_t kEmbedLmElems = 2ull * kVocab * kHidden;

  // PLE n-gram table: 128 shards * 1,250,028 rows * 128 dims * FP8 = 20.48 GB (19.07 GiB).
  // Stays in pinned host RAM (TP-sharded); each token gathers 16 heads * 128 B = 2 KiB.
  constexpr uint64_t kNgramTableBytes = 128ull * 1250028ull * 128ull;
  constexpr uint64_t kNgramBytesPerToken = 16ull * 128ull;
  constexpr uint64_t kPleOutBytesPerToken = kHidden * 2ull;  // BF16 [2048]
  if (opts.ngram_host_offload) {
    b.add_host_resident(kNgramTableBytes);
  } else {
    // Device-resident alternative: TP-sharded FP8 table in HBM (does not fit on 2x24 GiB).
    b.add_buffer("w_ngram_fp8", DType::FP8E4M3, BufferKind::Weight,
                 kNgramTableBytes / std::max<uint32_t>(1, topo.attn_tp), WeightRole::DenseOrRecurrent);
  }

  // KV cache per token across Sparse-Attn layers on this rank:
  // BF16: 2 (K+V) * 2 kv_heads * 256 head_dim * 2B = 2048 B/tok/layer (+ 64 B/tok compressed indexer K).
  const uint64_t kv_elem_bytes = opts.fp8_kv_cache ? 1ull : 2ull;
  const uint64_t kv_bytes_per_tok_layer =
      (2ull * kKvHeads * kHeadDim * kv_elem_bytes) / std::max<uint32_t>(1, topo.attn_tp);
  const uint64_t idx_bytes_per_tok_layer = 64ull;  // 1 head * 128 * 2B / compress_ratio(4)
  const uint64_t kv_bytes_per_tok_rank = (kv_bytes_per_tok_layer + idx_bytes_per_tok_layer) * attn_layers;

  // GDN recurrent state per seq across GDN layers on this rank:
  // FP32 SSM state: 32 V-heads * 128 * 128 * 4B = 2,097,152 B/layer + BF16 conv1d: 8192 * 3 * 2B = 49,152 B/layer.
  const uint64_t gdn_state_per_layer_rank =
      (kGdnVHeads * kGdnHeadDim * kGdnHeadDim * 4ull + 8192ull * 3ull * 2ull) /
      std::max<uint32_t>(1, topo.attn_tp);
  const uint64_t gdn_bytes_per_seq_rank = gdn_state_per_layer_rank * gdn_layers;

  b.add_state(StateDesc::paged("qwen4_kv", std::max<uint64_t>(256, kv_bytes_per_tok_rank), /*page_tokens=*/16));
  if (gdn_layers > 0) {
    b.add_state(StateDesc::per_seq_slot("qwen4_gdn_state", std::max<uint64_t>(4096, gdn_bytes_per_seq_rank)));
  }

  // Per-rank weight budgets
  const uint64_t routed_shard = std::max<uint32_t>(1, topo.moe_ep * topo.moe_tp);
  const uint64_t routed_elems_rank =
      (layers_stage * kRoutedElemsPerLayer) / routed_shard +
      (opts.include_mtp ? (kRoutedElemsPerLayer / (routed_shard * pp)) : 0ull);
  const uint64_t dense_bf16_rank =
      (gdn_layers * kGdnElemsPerLayer + attn_layers * kAttnElemsPerLayer +
       layers_stage * (kHcElemsPerLayer + kSharedElemsPerLayer) + kPleGpuElems / pp) /
          std::max<uint32_t>(1, topo.attn_tp) +
      (opts.include_mtp ? ((kAttnElemsPerLayer + kHcElemsPerLayer + kSharedElemsPerLayer) /
                           std::max<uint32_t>(1, topo.attn_tp * pp))
                        : 0ull) +
      (opts.language_model_only ? 0ull : (447000000ull / std::max<uint32_t>(1, topo.attn_tp * pp)));
  // Under PP=2, stage 0 holds embed_tokens and stage 1 holds lm_head -> kEmbedLmElems / (attn_tp * pp) per rank.
  const uint64_t embed_lm_rank = kEmbedLmElems / std::max<uint32_t>(1, topo.attn_tp * pp);

  auto x = b.add_buffer("hidden_hc", DType::BF16, BufferKind::Input, 4096ull * 8192ull);
  auto act = b.add_buffer("act_ws", DType::BF16, BufferKind::Workspace, 4096ull * kHidden * 8ull);
  auto logits = b.add_buffer("logits", DType::FP32, BufferKind::Output, 128ull * kVocab / std::max<uint32_t>(1, topo.attn_tp));

  auto w_moe = b.add_buffer("w_moe_fp8", DType::FP8E4M3, BufferKind::Weight, routed_elems_rank,
                            WeightRole::RoutedExpert);
  auto w_dense = b.add_buffer("w_dense_bf16", DType::BF16, BufferKind::Weight, dense_bf16_rank,
                              WeightRole::DenseOrRecurrent);
  auto w_embed = b.add_buffer("w_embed_lmhead_bf16", DType::BF16, BufferKind::Weight, embed_lm_rank,
                              WeightRole::Attention);

  b.add_program("prefill", /*graph_enabled=*/false, /*max_tokens=*/4096, /*max_seqs=*/64);
  b.add_program("decode", /*graph_enabled=*/true, /*max_tokens=*/128, /*max_seqs=*/128);

  const bool use_se_ov = (topo.overlap == OverlapMode::SharedExpert);
  const bool use_dbo = (topo.overlap == OverlapMode::DualBatch);

  auto populate = [&](const std::string& prog, uint32_t max_tok) {
    auto single = [&](const char* n) {
      return std::vector<DispatchedKernel>{{WhenPredicate{}, std::make_shared<StubKernelImpl>(n)}};
    };

    // 1. Gated DeltaNet (30/pp layers, BF16 projections + FP32 recurrent state)
    if (gdn_layers > 0) {
      OpNode op;
      op.name = "qwen4_gdn_linear_attn";
      op.kind = OpKind::RecurrentStep;
      op.reads = {{x, DType::BF16}, {w_dense, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      op.cost.compute_dtype = DType::BF16;
      // Projections + delta-rule recurrence (4 * V_heads * K_dim * V_dim per token)
      op.cost.flops_per_token =
          (2.0 * static_cast<double>(kGdnElemsPerLayer) +
           4.0 * static_cast<double>(kGdnVHeads * kGdnHeadDim * kGdnHeadDim)) /
          static_cast<double>(topo.attn_tp);
      op.cost.weight_bytes = tensor_bytes(DType::BF16, kGdnElemsPerLayer / topo.attn_tp);
      // Read + write full SSM+conv state per sequence per step
      op.cost.state_bytes_per_seq = 2ull * gdn_state_per_layer_rank;
      op.cost.repeat = gdn_layers;
      op.variants = single("qwen4_gdn_step");
      b.add_op(prog, std::move(op));
    }

    // 1b. PLE n-gram embedding: lookup on a side stream, prefetched under the preceding GDN
    //     layer. Each TP rank owns a vocabulary shard, then a TP reduce reconstructs the full
    //     [T, 2048] embedding. Default placement is pinned host RAM (20.48 GB table).
    {
      OpNode op;
      op.name = "qwen4_ple_ngram_fetch";
      op.kind = OpKind::Embedding;
      op.stream_id = 1;
      op.reads = {{act, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      op.cost.compute_dtype = DType::BF16;
      op.cost.act_bytes_per_token = kPleOutBytesPerToken;
      if (opts.ngram_host_offload) {
        op.cost.host_bytes_per_token =
            std::max<uint64_t>(1, kNgramBytesPerToken / std::max<uint32_t>(1, topo.attn_tp));
        op.cost.overlap_fraction = 1.0;
        op.cost.overlap_partner = "*";
        op.variants = single("ngram_pinned_uva_lookup");
      } else {
        // Device-resident FP8 shard: gather rows from HBM, no PCIe traffic.
        op.cost.act_bytes_per_token +=
            std::max<uint64_t>(1, kNgramBytesPerToken / std::max<uint32_t>(1, topo.attn_tp));
        op.variants = single("ngram_hbm_lookup");
      }
      op.cost.repeat = 1;
      b.add_op(prog, std::move(op));

      if (topo.attn_tp > 1) {
        OpNode reduce;
        reduce.name = "qwen4_ple_tp_reduce";
        reduce.kind = OpKind::CollectiveAllReduce;
        reduce.reads = {{act, DType::BF16}};
        reduce.writes = {{act, DType::BF16}};
        reduce.cost.comm_bytes_per_token = kPleOutBytesPerToken;
        reduce.cost.comm_group_size = topo.attn_tp;
        reduce.cost.repeat = 1;
        reduce.variants = single("nccl_ple_tp_ar");
        b.add_op(prog, std::move(reduce));
      }
    }

    // 2. Qwen Sparse Attention + Indexer (10/pp layers, BF16, sparse budget = 2048 tokens!)
    {
      OpNode op;
      op.name = "qwen4_sparse_attn";
      op.kind = OpKind::Attention;
      op.reads = {{act, DType::BF16}, {w_dense, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      op.cost.compute_dtype = DType::BF16;
      op.cost.flops_per_token =
          2.0 * static_cast<double>(kAttnElemsPerLayer) / static_cast<double>(topo.attn_tp);
      // Sparse attention attends to at most sparse_kv_budget=2048 tokens per seq
      op.cost.flops_per_kv_token =
          4.0 * static_cast<double>(kQHeads * kHeadDim) / static_cast<double>(topo.attn_tp);
      op.cost.weight_bytes = tensor_bytes(DType::BF16, kAttnElemsPerLayer / topo.attn_tp);
      op.cost.kv_bytes_per_kv_token = kv_bytes_per_tok_layer;
      op.cost.sparse_kv_budget = static_cast<uint32_t>(kSparseBudget);
      op.cost.repeat = attn_layers;
      op.variants = single("qwen4_sparse_attn");
      b.add_op(prog, std::move(op));
    }

    // 3. Attention TP AllReduce (only when attn_tp > 1)
    if (topo.attn_tp > 1) {
      OpNode op;
      op.name = "attn_tp_allreduce";
      op.kind = OpKind::CollectiveAllReduce;
      op.stream_id = use_dbo ? 1 : 0;
      op.reads = {{act, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      op.cost.comm_bytes_per_token = kHidden * 2ull;
      op.cost.comm_group_size = topo.attn_tp;
      op.cost.repeat = layers_stage;
      if (use_dbo) {
        op.cost.overlap_fraction = 1.0;
        op.cost.overlap_partner = "*";
      }
      op.variants = single("nccl_attn_tp_ar");
      b.add_op(prog, std::move(op));
    }

    // 4. Hyper-Connections + Shared Expert + Router Gate (BF16, independent of routed MoE comm!)
    {
      OpNode op;
      op.name = "shared_expert_hc";
      op.kind = OpKind::Gemm;
      op.reads = {{act, DType::BF16}, {w_dense, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      op.cost.compute_dtype = DType::BF16;
      const uint64_t elems = (kHcElemsPerLayer + kSharedElemsPerLayer) / topo.attn_tp;
      op.cost.flops_per_token = 2.0 * static_cast<double>(elems);
      op.cost.weight_bytes = tensor_bytes(DType::BF16, elems);
      op.cost.repeat = layers_stage;
      op.variants = single("qwen4_hc_shared_mlp");
      b.add_op(prog, std::move(op));
    }

    // 5. MoE Dispatch communication (only needed when attn_dp > 1 and MoE is sharded across DP!)
    //    When attn_tp == world_size/pp, hidden states are already replicated after attn_tp_allreduce,
    //    so MoE-EP2 needs ZERO dispatch collective — each rank runs its 128 local experts and does 1 combine AR!
    if (topo.attn_dp > 1 && (topo.moe_ep > 1 || topo.moe_tp > 1)) {
      OpNode op;
      op.name = "moe_dp_dispatch_ag";
      op.kind = OpKind::CollectiveAllGather;
      op.stream_id = (use_dbo || use_se_ov) ? 1 : 0;
      op.reads = {{act, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      // AllGather across attn_dp ranks transfers (dp-1)/dp * B_dp * H * 2B (much smaller than kTopK=8x A2A on W=2!)
      op.cost.comm_bytes_per_token = kHidden * 2ull * topo.attn_dp;
      op.cost.comm_group_size = topo.attn_dp;
      op.cost.repeat = layers_stage;
      op.cost.is_moe_routed = true;
      op.cost.moe_num_experts = static_cast<uint32_t>(kExperts);
      if (use_dbo) {
        op.cost.overlap_fraction = 1.0;
        op.cost.overlap_partner = "*";
      } else if (use_se_ov) {
        op.cost.overlap_fraction = 1.0;
        op.cost.overlap_partner = "shared_expert_hc";
      }
      op.variants = single("nccl_moe_dp_ag");
      b.add_op(prog, std::move(op));
    }

    // 6. Routed MoE FP8 Block-128 Grouped GEMM (256 experts, top-8, inter=512, Coupon Collector saturation)
    {
      OpNode op;
      op.name = "qwen4_moe_fp8_grouped_gemm";
      op.kind = OpKind::GroupedGemm;
      op.reads = {{act, DType::BF16}, {w_moe, DType::FP8E4M3}};
      op.writes = {{act, DType::BF16}};
      op.cost.compute_dtype = DType::FP8E4M3;
      // Per-rank FLOPs for 1 token (before moe_tokens_mult & dynamic ep_gamma in CostModel):
      op.cost.flops_per_token =
          2.0 * 3.0 * static_cast<double>(kHidden * kMoeInter * kTopK) /
          static_cast<double>(routed_shard);
      // Full local expert weight footprint per layer; CostModel multiplies by f_active(T_moe)
      op.cost.weight_bytes = tensor_bytes(DType::FP8E4M3, kRoutedElemsPerLayer / routed_shard);
      op.cost.repeat = layers_stage;
      op.cost.is_moe_routed = true;
      op.cost.moe_num_experts = static_cast<uint32_t>(kExperts);
      op.cost.moe_top_k = static_cast<uint32_t>(kTopK);
      op.cost.moe_tokens_mult = topo.attn_dp;
      op.cost.moe_ep_ranks = topo.moe_ep;
      op.variants = {
          {{"tokens", 1, 16}, std::make_shared<StubKernelImpl>("fp8_moe_sm89_small")},
          {{"tokens", 17, max_tok}, std::make_shared<StubKernelImpl>("fp8_moe_sm89_large")},
      };
      b.add_op(prog, std::move(op));
    }

    // 7. MoE Combine communication
    if (topo.moe_ep > 1 || topo.moe_tp > 1) {
      OpNode op;
      const bool dp_combine = (topo.attn_dp > 1);
      op.name = dp_combine ? "moe_dp_combine_rs" : (topo.moe_ep > 1 ? "moe_ep_combine_ar" : "moe_tp_allreduce");
      op.kind = dp_combine ? OpKind::CollectiveReduceScatter : OpKind::CollectiveAllReduce;
      op.stream_id = (use_dbo || use_se_ov) ? 1 : 0;
      op.reads = {{act, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      op.cost.comm_bytes_per_token = dp_combine ? (kHidden * 2ull * topo.attn_dp) : (kHidden * 2ull);
      op.cost.comm_group_size = dp_combine ? topo.attn_dp : (topo.moe_ep * topo.moe_tp);
      op.cost.repeat = layers_stage;
      op.cost.is_moe_routed = true;
      op.cost.moe_num_experts = static_cast<uint32_t>(kExperts);
      if (use_dbo) {
        op.cost.overlap_fraction = 1.0;
        op.cost.overlap_partner = "*";
      } else if (use_se_ov) {
        op.cost.overlap_fraction = 1.0;
        op.cost.overlap_partner = "shared_expert_hc";
      }
      op.variants = single("nccl_moe_combine");
      b.add_op(prog, std::move(op));
    }

    // 8. Pipeline Parallelism P2P activation send (only 1 transfer per stage of 4-branch HC [T, 8192] BF16)
    if (pp > 1) {
      OpNode op;
      op.name = "pp_p2p_send";
      op.kind = OpKind::CollectiveAllGather;  // 1-way P2P modeled with (g-1)/g = 0.5 of 2x payload = 1x payload
      op.reads = {{act, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      op.cost.comm_bytes_per_token = 8192ull * 2ull * 2ull;  // *0.5 factor -> 16 KB/tok
      op.cost.comm_group_size = 2;
      op.cost.repeat = 1;
      op.variants = single("nccl_pp_p2p");
      b.add_op(prog, std::move(op));
    }

    // 9. LM Head (BF16 [248320, 2048] sharded by attn_tp; executed on last stage)
    {
      OpNode op;
      op.name = "qwen4_lm_head";
      op.kind = OpKind::Gemm;
      op.reads = {{act, DType::BF16}, {w_embed, DType::BF16}};
      op.writes = {{logits, DType::FP32}};
      op.cost.compute_dtype = DType::BF16;
      const uint64_t lm_elems = (kVocab * kHidden) / topo.attn_tp;
      op.cost.flops_per_token = 2.0 * static_cast<double>(lm_elems);
      op.cost.weight_bytes = tensor_bytes(DType::BF16, lm_elems);
      op.cost.tokens_from_seqs = true;  // only the sampled token per sequence is projected
      op.cost.repeat = 1;
      op.variants = single("qwen4_lm_head_bf16");
      b.add_op(prog, std::move(op));
    }
  };

  populate("prefill", 4096);
  populate("decode", 128);
  return b.build();
}

}  // namespace finfer::models
