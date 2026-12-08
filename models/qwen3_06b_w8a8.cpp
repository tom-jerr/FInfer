#include "models/qwen3_06b_w8a8.hpp"

#include <algorithm>
#include <memory>

namespace finfer::models {

ModelGraph build_qwen3_06b_w8a8(const ParallelConfig& topo,
                                std::optional<uint32_t> num_layers_opt) {
  SingleNodeTopology t(topo);
  ModelGraphBuilder b("Qwen3-0.6B-W8A8-QuaRot-KV8", topo);

  const uint32_t layers = num_layers_opt.value_or(28u);

  constexpr uint64_t kH = 1024;
  constexpr uint64_t kInter = 3072;
  constexpr uint64_t kVocab = 151936;
  constexpr uint64_t kQHeads = 16;
  constexpr uint64_t kKvHeads = 8;
  constexpr uint64_t kHeadDim = 128;

  // 2D dynamic per-block [16, 64] INT8 KV cache:
  //   Data:   28 * 2 (K+V) * 8 kv_heads * 128 dim * 1 B = 57,344 B/tok (56 KiB/tok)
  //   Scales: 28 * 2 * 8 * 2 (d_blks) / 16 (t_blk) * 4 B = 224 B/tok
  const uint64_t kv_bytes_per_tok =
      ((2ull * kKvHeads * kHeadDim + 2ull * kKvHeads * 2ull * 4ull / 16ull) * layers) / topo.attn_tp;
  b.add_state(StateDesc::paged("int8_block_kv", kv_bytes_per_tok, /*page_tokens=*/64));

  auto x = b.add_buffer("hidden", DType::BF16, BufferKind::Input, 4096ull * kH);
  auto act_i8 = b.add_buffer("act_i8_ws", DType::I8, BufferKind::Workspace, 4096ull * kInter);
  auto act_bf16 = b.add_buffer("act_bf16_ws", DType::BF16, BufferKind::Workspace, 4096ull * kInter * 2);
  auto logits = b.add_buffer("logits", DType::BF16, BufferKind::Output, 128ull * kVocab);

  // 28 layers INT8 linears: qkv(4096x1024) + o(1024x2048) + gate_up(6144x1024) + down(1024x3072) = 15,728,640 B/layer
  // + BF16 norms (2*1024 + 2*128)*2B + FP32 scales (4096+1024+6144+1024)*4B = 53,760 B/layer
  const uint64_t layer_linear_bytes = (4096ull + 2048ull + 6144ull + 3072ull) * kH;  // 15,728,640 B
  const uint64_t total_layer_bytes = (layers * layer_linear_bytes) / t.weight_shard_factor(WeightRole::DenseOrRecurrent);
  const uint64_t embed_bytes = kVocab * kH * 2ull + kH * 2ull;  // BF16 embed_tokens + final_norm
  const uint64_t lm_head_bytes = kVocab * kH;                   // INT8 lm_head (untied)

  auto w_layers = b.add_buffer("w_layers_i8", DType::I8, BufferKind::Weight, total_layer_bytes,
                               WeightRole::DenseOrRecurrent);
  auto w_embed = b.add_buffer("w_embed_bf16", DType::BF16, BufferKind::Weight, embed_bytes / 2ull,
                              WeightRole::Replicated);
  auto w_lm = b.add_buffer("w_lm_head_i8", DType::I8, BufferKind::Weight, lm_head_bytes,
                           WeightRole::Replicated);
  (void)w_embed;

  b.add_program("prefill", /*graph_enabled=*/false, /*max_tokens=*/4096, /*max_seqs=*/32);
  b.add_program("decode", /*graph_enabled=*/true, /*max_tokens=*/128, /*max_seqs=*/128);

  auto populate = [&](const std::string& prog, bool is_prefill) {
    auto single = [&](const char* n) {
      return std::vector<DispatchedKernel>{{WhenPredicate{}, std::make_shared<StubKernelImpl>(n)}};
    };
    auto add_w8a8_gemm = [&](const char* name, uint64_t N, uint64_t K, uint32_t repeat, bool tp_shard,
                             uint32_t w_buf, uint32_t out_buf, bool last_token_only = false) {
      uint64_t N_local = tp_shard ? (N / topo.attn_tp) : N;
      OpNode op;
      op.name = name;
      op.kind = OpKind::Gemm;
      op.reads = {{act_i8, DType::I8}, {w_buf, DType::I8}};
      op.writes = {{out_buf, DType::BF16}};
      op.cost.compute_dtype = DType::I8;
      op.cost.flops_per_token = last_token_only ? 0.0 : (2.0 * static_cast<double>(N_local * K));
      // INT8 weight + per-channel FP32 scale
      op.cost.weight_bytes = N_local * K + N_local * 4ull;
      // INT8 input activation + BF16 output activation
      op.cost.act_bytes_per_token = last_token_only ? 0 : (K + 2ull * N_local);
      op.cost.repeat = repeat;
      op.variants = single(name);
      b.add_op(prog, std::move(op));
    };

    // 1. RMSNorm + dynamic per-token INT8 quant (2 per layer + 1 final = 57)
    {
      OpNode op;
      op.name = "rmsnorm_quant_i8";
      op.kind = OpKind::Norm;
      op.reads = {{x, DType::BF16}};
      op.writes = {{act_i8, DType::I8}};
      op.cost.compute_dtype = DType::BF16;
      op.cost.flops_per_token = 7.0 * kH;
      op.cost.act_bytes_per_token = 2ull * kH + kH;  // read BF16, write I8
      op.cost.repeat = layers * 2 + 1;
      op.variants = single("rmsnorm_quant_i8");
      b.add_op(prog, std::move(op));
    }

    // 2. QKV W8A8 projection (4096 x 1024)
    add_w8a8_gemm("qkv_w8a8_4096x1024", 4096, kH, layers, true, w_layers, act_bf16);

    // 3. Fused QK-Norm + NeoX RoPE + Online R3 Block-128 Hadamard (24 heads x 128 x 7 log2(128)) + KV8 [16,64] store
    {
      OpNode op;
      op.name = is_prefill ? "qknorm_rope_r3_kv8_prefill" : "qknorm_rope_r3_kv8_decode";
      op.kind = OpKind::Elementwise;
      op.reads = {{act_bf16, DType::BF16}};
      op.writes = {{act_bf16, DType::BF16}};
      op.cost.compute_dtype = DType::BF16;
      // 24 heads * (128 * 7 FWHT + 128 * 6 norm/rope) + 16*128 quant
      op.cost.flops_per_token = static_cast<double>((kQHeads + kKvHeads) * kHeadDim * 14) / topo.attn_tp;
      op.cost.act_bytes_per_token = (4096ull * 2ull + 2048ull * 2ull + 2048ull) / topo.attn_tp;
      op.cost.repeat = layers;
      op.variants = single(op.name.c_str());
      b.add_op(prog, std::move(op));
    }

    // 4. Paged 2D [16, 64] INT8 GQA Attention (Tensor Core INT8 QK^T + TC PV for prefill; Split-KV GQA-2x for decode)
    {
      OpNode op;
      op.name = is_prefill ? "attn_prefill_kv8_tc" : "attn_decode_split_kv8";
      op.kind = OpKind::Attention;
      op.reads = {{act_bf16, DType::BF16}};
      op.writes = {{act_i8, DType::I8}};
      op.cost.compute_dtype = is_prefill ? DType::I8 : DType::BF16;
      // 4 * num_q_heads * head_dim FLOPs per (q_tok, kv_tok) pair (2*d for QK^T + 2*d for PV)
      op.cost.flops_per_kv_token = static_cast<double>(4ull * kQHeads * kHeadDim) / topo.attn_tp;
      op.cost.act_bytes_per_token = (2048ull * 2ull + 2048ull) / topo.attn_tp;
      op.cost.kv_bytes_per_kv_token = (2ull * kKvHeads * kHeadDim + 2ull * kKvHeads * 2ull * 4ull / 16ull) / topo.attn_tp;
      op.cost.repeat = layers;
      op.variants = single(op.name.c_str());
      b.add_op(prog, std::move(op));
    }

    // 5. O-proj W8A8 (1024 x 2048) + residual add
    add_w8a8_gemm("o_proj_w8a8_1024x2048", kH, 2048, layers, true, w_layers, x);

    // 6. MLP gate_up W8A8 (6144 x 1024)
    add_w8a8_gemm("mlp_gate_up_w8a8_6144x1024", 2 * kInter, kH, layers, true, w_layers, act_bf16);

    // 7. Fused SwiGLU + Online R4 Block-128 Hadamard (24 blocks x 128 x 7) + dynamic INT8 quant
    {
      OpNode op;
      op.name = "swiglu_r4_quant_i8";
      op.kind = OpKind::Elementwise;
      op.reads = {{act_bf16, DType::BF16}};
      op.writes = {{act_i8, DType::I8}};
      op.cost.compute_dtype = DType::BF16;
      op.cost.flops_per_token = static_cast<double>(kInter * (6 + 7)) / topo.attn_tp;  // SwiGLU + FWHT-128
      op.cost.act_bytes_per_token = (2ull * kInter * 2ull + kInter) / topo.attn_tp;
      op.cost.repeat = layers;
      op.variants = single("swiglu_r4_quant_i8");
      b.add_op(prog, std::move(op));
    }

    // 8. MLP down_proj W8A8 (1024 x 3072) + residual add
    add_w8a8_gemm("mlp_down_w8a8_1024x3072", kH, kInter, layers, true, w_layers, x);

    // 9. LM Head W8A8 (151936 x 1024) — last token only in prefill, all B tokens in decode
    add_w8a8_gemm("lm_head_w8a8_151936x1024", kVocab, kH, 1, false, w_lm, logits,
                  /*last_token_only=*/is_prefill);
  };

  populate("prefill", true);
  populate("decode", false);
  return b.build();
}

}  // namespace finfer::models
