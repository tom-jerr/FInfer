#include "models/qwen3_06b_bf16.hpp"

#include <algorithm>
#include <memory>

namespace finfer::models {

ModelGraph build_qwen3_06b_bf16(const ParallelConfig& topo,
                                std::optional<uint32_t> num_layers_opt) {
  SingleNodeTopology t(topo);
  ModelGraphBuilder b("Qwen3-0.6B-BF16", topo);

  const uint32_t layers = num_layers_opt.value_or(28u);

  constexpr uint64_t kH = 1024;
  constexpr uint64_t kInter = 3072;
  constexpr uint64_t kVocab = 151936;
  constexpr uint64_t kQHeads = 16;
  constexpr uint64_t kKvHeads = 8;
  constexpr uint64_t kHeadDim = 128;

  // BF16 KV cache: 28 * 2 (K+V) * 8 kv_heads * 128 dim * 2 B = 114,688 B/tok (112 KiB/tok, 2x INT8 KV)
  const uint64_t kv_bytes_per_tok = (2ull * kKvHeads * kHeadDim * 2ull * layers) / topo.attn_tp;
  b.add_state(StateDesc::paged("bf16_kv", kv_bytes_per_tok, /*page_tokens=*/64));

  auto x = b.add_buffer("hidden", DType::BF16, BufferKind::Input, 4096ull * kH);
  auto act = b.add_buffer("act_bf16_ws", DType::BF16, BufferKind::Workspace, 4096ull * kInter * 2);
  auto logits = b.add_buffer("logits", DType::BF16, BufferKind::Output, 128ull * kVocab);

  // 28 layers BF16 linears + norms: ((4096+2048+6144+3072)*1024 + 2*1024 + 2*128) elems/layer
  // Tied embed_tokens / lm_head: 151936 * 1024 + 1024 final norm -> total ~596.05M params = 1,192.10 MB BF16
  const uint64_t layer_elems = (4096ull + 2048ull + 6144ull + 3072ull) * kH + 2ull * kH + 2ull * kHeadDim;
  const uint64_t total_layer_elems = (layers * layer_elems) / t.weight_shard_factor(WeightRole::DenseOrRecurrent);
  const uint64_t embed_elems = kVocab * kH + kH;

  auto w_layers = b.add_buffer("w_layers_bf16", DType::BF16, BufferKind::Weight, total_layer_elems,
                               WeightRole::DenseOrRecurrent);
  auto w_embed = b.add_buffer("w_embed_tied_bf16", DType::BF16, BufferKind::Weight, embed_elems,
                              WeightRole::Replicated);

  b.add_program("prefill", /*graph_enabled=*/false, /*max_tokens=*/4096, /*max_seqs=*/32);
  b.add_program("decode", /*graph_enabled=*/true, /*max_tokens=*/128, /*max_seqs=*/128);

  auto populate = [&](const std::string& prog, bool is_prefill) {
    auto single = [&](const char* n) {
      return std::vector<DispatchedKernel>{{WhenPredicate{}, std::make_shared<StubKernelImpl>(n)}};
    };
    auto add_bf16_gemm = [&](const char* name, uint64_t N, uint64_t K, uint32_t repeat, bool tp_shard,
                             uint32_t w_buf, uint32_t out_buf, bool last_token_only = false) {
      uint64_t N_local = tp_shard ? (N / topo.attn_tp) : N;
      OpNode op;
      op.name = name;
      op.kind = OpKind::Gemm;
      op.reads = {{act, DType::BF16}, {w_buf, DType::BF16}};
      op.writes = {{out_buf, DType::BF16}};
      op.cost.compute_dtype = DType::BF16;
      op.cost.flops_per_token = last_token_only ? 0.0 : (2.0 * static_cast<double>(N_local * K));
      op.cost.weight_bytes = tensor_bytes(DType::BF16, N_local * K);
      op.cost.act_bytes_per_token = last_token_only ? 0 : (2ull * (K + N_local));
      op.cost.repeat = repeat;
      op.variants = single(name);
      b.add_op(prog, std::move(op));
    };

    // 1. RMSNorm (2 per layer + 1 final = 57)
    {
      OpNode op;
      op.name = "rmsnorm_bf16";
      op.kind = OpKind::Norm;
      op.reads = {{x, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      op.cost.compute_dtype = DType::BF16;
      op.cost.flops_per_token = 5.0 * kH;
      op.cost.act_bytes_per_token = 4ull * kH;
      op.cost.repeat = layers * 2 + 1;
      op.variants = single("rmsnorm_bf16");
      b.add_op(prog, std::move(op));
    }

    // 2. QKV BF16 projection (4096 x 1024)
    add_bf16_gemm("qkv_bf16_4096x1024", 4096, kH, layers, true, w_layers, act);

    // 3. Fused QK-Norm + NeoX RoPE + BF16 Paged KV Store (no R3 Hadamard)
    {
      OpNode op;
      op.name = is_prefill ? "qknorm_rope_kv_prefill" : "qknorm_rope_kv_decode";
      op.kind = OpKind::Elementwise;
      op.reads = {{act, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      op.cost.compute_dtype = DType::BF16;
      op.cost.flops_per_token = static_cast<double>((kQHeads + kKvHeads) * kHeadDim * 6) / topo.attn_tp;
      op.cost.act_bytes_per_token = (4096ull * 2ull + 4096ull * 2ull) / topo.attn_tp;
      op.cost.repeat = layers;
      op.variants = single(op.name.c_str());
      b.add_op(prog, std::move(op));
    }

    // 4. Paged BF16 GQA Attention (TC FlashAttention for prefill; GQA-2x Split-KV for decode)
    {
      OpNode op;
      op.name = is_prefill ? "attn_prefill_bf16_tc" : "attn_decode_split_bf16";
      op.kind = OpKind::Attention;
      op.reads = {{act, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      op.cost.compute_dtype = DType::BF16;
      op.cost.flops_per_kv_token = static_cast<double>(4ull * kQHeads * kHeadDim) / topo.attn_tp;
      op.cost.act_bytes_per_token = (2048ull * 2ull + 2048ull * 2ull) / topo.attn_tp;
      op.cost.kv_bytes_per_kv_token = (2ull * kKvHeads * kHeadDim * 2ull) / topo.attn_tp;
      op.cost.repeat = layers;
      op.variants = single(op.name.c_str());
      b.add_op(prog, std::move(op));
    }

    // 5. O-proj BF16 (1024 x 2048) + fused residual add
    add_bf16_gemm("o_proj_bf16_1024x2048", kH, 2048, layers, true, w_layers, x);

    // 6. MLP gate_up BF16 (6144 x 1024)
    add_bf16_gemm("mlp_gate_up_bf16_6144x1024", 2 * kInter, kH, layers, true, w_layers, act);

    // 7. Fused SwiGLU (no R4 Hadamard, no quant)
    {
      OpNode op;
      op.name = "swiglu_bf16";
      op.kind = OpKind::Elementwise;
      op.reads = {{act, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      op.cost.compute_dtype = DType::BF16;
      op.cost.flops_per_token = static_cast<double>(kInter * 5) / topo.attn_tp;
      op.cost.act_bytes_per_token = (2ull * kInter * 2ull + kInter * 2ull) / topo.attn_tp;
      op.cost.repeat = layers;
      op.variants = single("swiglu_bf16");
      b.add_op(prog, std::move(op));
    }

    // 8. MLP down_proj BF16 (1024 x 3072) + fused residual add
    add_bf16_gemm("mlp_down_bf16_1024x3072", kH, kInter, layers, true, w_layers, x);

    // 9. Tied LM Head BF16 (151936 x 1024)
    add_bf16_gemm("lm_head_bf16_151936x1024", kVocab, kH, 1, false, w_embed, logits,
                  /*last_token_only=*/is_prefill);
  };

  populate("prefill", true);
  populate("decode", false);
  return b.build();
}

}  // namespace finfer::models
