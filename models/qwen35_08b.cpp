#include "models/qwen35_08b.hpp"

#include <algorithm>
#include <memory>

namespace finfer::models {

ModelGraph build_qwen35_08b_bf16(const ParallelConfig& topo,
                                 std::optional<uint32_t> num_layers_opt) {
  SingleNodeTopology t(topo);
  ModelGraphBuilder b("Qwen3.5-0.8B-BF16", topo);

  const uint32_t layers = num_layers_opt.value_or(24u);
  const uint32_t full_layers = layers / 4;
  const uint32_t gdn_layers = layers - full_layers;

  constexpr uint64_t kH = 1024;
  constexpr uint64_t kInter = 3584;
  constexpr uint64_t kVocab = 248320;
  constexpr uint64_t kQHeads = 8;
  constexpr uint64_t kKvHeads = 2;
  constexpr uint64_t kHeadDim = 256;
  constexpr uint64_t kLinHeads = 16;
  constexpr uint64_t kLinDim = 128;

  // Exact state sizes from config.json:
  // Full-Attn BF16 KV: 6 layers * 2 (K+V) * 2 KV-heads * 256 dim * 2 B = 12,288 B/token.
  const uint64_t kv_bytes_per_tok =
      (2ull * kKvHeads * kHeadDim * 2ull * std::max<uint32_t>(1, full_layers)) / topo.attn_tp;
  // GDN FP32 SSM (16*128*128*4 = 1 MiB/layer) + BF16 conv (6144*3*2 = 36,864 B/layer) = 1,085,440 B/layer.
  const uint64_t gdn_bytes_per_layer = kLinHeads * kLinDim * kLinDim * 4ull + 6144ull * 3ull * 2ull;
  const uint64_t gdn_bytes_per_seq = (gdn_bytes_per_layer * gdn_layers) / topo.attn_tp;

  b.add_state(StateDesc::paged("bf16_kv", kv_bytes_per_tok, /*page_tokens=*/16));
  if (gdn_layers > 0) {
    b.add_state(StateDesc::per_seq_slot("gdn_state", gdn_bytes_per_seq));
  }

  auto x = b.add_buffer("hidden", DType::BF16, BufferKind::Input, 4096ull * kH);
  auto act = b.add_buffer("act_ws", DType::BF16, BufferKind::Workspace, 4096ull * kInter * 2);
  auto logits = b.add_buffer("logits", DType::BF16, BufferKind::Output, 128ull * kVocab);

  // Exact text weight elements from safetensors header (tie_word_embeddings=true -> 752,393,024 params = 1,504.79 MB).
  const uint64_t gdn_layer_elems =
      6144 * kH + 2048 * kH + 32 * kH + 6144 * 4 + kH * 2048 + 3 * kH * kInter + 2 * kH + 128 + 32;
  const uint64_t full_layer_elems =
      4096 * kH + 1024 * kH + kH * 2048 + 3 * kH * kInter + 2 * kH + 512;
  const uint64_t layer_elems_rank =
      (gdn_layers * gdn_layer_elems + full_layers * full_layer_elems) /
      t.weight_shard_factor(WeightRole::DenseOrRecurrent);
  const uint64_t embed_elems = kVocab * kH + kH;  // tied embed_tokens/lm_head + final norm

  auto w_layers = b.add_buffer("w_layers_bf16", DType::BF16, BufferKind::Weight, layer_elems_rank,
                               WeightRole::DenseOrRecurrent);
  auto w_embed = b.add_buffer("w_embed_tied_bf16", DType::BF16, BufferKind::Weight, embed_elems,
                              WeightRole::Replicated);

  b.add_program("prefill", /*graph_enabled=*/false, /*max_tokens=*/4096, /*max_seqs=*/32);
  b.add_program("decode", /*graph_enabled=*/true, /*max_tokens=*/128, /*max_seqs=*/128);

  auto populate = [&](const std::string& prog, bool is_prefill) {
    auto single = [&](const char* n) {
      return std::vector<DispatchedKernel>{{WhenPredicate{}, std::make_shared<StubKernelImpl>(n)}};
    };
    auto add_gemm = [&](const char* name, uint64_t N, uint64_t K, uint32_t repeat, bool tp_shard,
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

    // 1. RMSNorms (2 per layer + 1 final norm = 49)
    {
      OpNode op;
      op.name = "rmsnorm_1024";
      op.kind = OpKind::Norm;
      op.reads = {{x, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      op.cost.compute_dtype = DType::BF16;
      op.cost.flops_per_token = 5.0 * kH;
      op.cost.act_bytes_per_token = 4ull * kH;
      op.cost.repeat = layers * 2 + 1;
      op.variants = single("rmsnorm_1024");
      b.add_op(prog, std::move(op));
    }

    // 2. 18 GDN linear-attention layers
    if (gdn_layers > 0) {
      add_gemm("gdn_in_qkv_6144x1024", 6144, kH, gdn_layers, true, w_layers, act);
      add_gemm("gdn_in_z_2048x1024", 2048, kH, gdn_layers, true, w_layers, act);
      add_gemm("gdn_in_ab_32x1024", 32, kH, gdn_layers, false, w_layers, act);
      {
        OpNode op;
        op.name = "conv1d_6144_k4";
        op.kind = OpKind::Elementwise;
        op.reads = {{act, DType::BF16}};
        op.writes = {{act, DType::BF16}};
        op.cost.compute_dtype = DType::BF16;
        op.cost.flops_per_token = 2.0 * 6144.0 * 4.0 / topo.attn_tp;
        op.cost.act_bytes_per_token = 4ull * 6144 / topo.attn_tp;
        op.cost.repeat = gdn_layers;
        op.variants = single("conv1d_6144_k4");
        b.add_op(prog, std::move(op));
      }
      {
        OpNode op;
        op.name = is_prefill ? "gdn_chunk_prefill" : "gdn_recurrent_decode";
        op.kind = OpKind::RecurrentStep;
        op.reads = {{act, DType::BF16}};
        op.writes = {{act, DType::BF16}};
        op.cost.compute_dtype = DType::BF16;
        // Delta rule: ~6 * H_lin * D_k * D_v FLOPs/token/layer; decode reads+writes 1 MiB FP32 state/seq/layer.
        op.cost.flops_per_token = 6.0 * static_cast<double>(kLinHeads * kLinDim * kLinDim) / topo.attn_tp;
        op.cost.state_bytes_per_seq = (2ull * kLinHeads * kLinDim * kLinDim * 4ull) / topo.attn_tp;
        op.cost.act_bytes_per_token = 8ull * 2048 / topo.attn_tp;
        op.cost.repeat = gdn_layers;
        op.variants = single(is_prefill ? "gdn_chunk_prefill" : "gdn_recurrent_decode");
        b.add_op(prog, std::move(op));
      }
      {
        OpNode op;
        op.name = "gdn_glue_ops";
        op.kind = OpKind::Elementwise;
        op.reads = {{act, DType::BF16}};
        op.writes = {{act, DType::BF16}};
        op.cost.compute_dtype = DType::BF16;
        op.cost.flops_per_token = 8.0 * 2048.0 / topo.attn_tp;
        op.cost.act_bytes_per_token = 6ull * 2048 / topo.attn_tp;
        op.cost.repeat = gdn_layers;
        op.variants = single("gdn_glue_ops");
        b.add_op(prog, std::move(op));
      }
      add_gemm("gdn_out_1024x2048", kH, 2048, gdn_layers, true, w_layers, act);
    }

    // 3. 6 Full-Attention layers (with output gate)
    if (full_layers > 0) {
      add_gemm("attn_q_4096x1024", 4096, kH, full_layers, true, w_layers, act);
      add_gemm("attn_kv_1024x1024", 1024, kH, full_layers, true, w_layers, act);
      {
        OpNode op;
        op.name = is_prefill ? "attn_sdpa_prefill" : "attn_sdpa_decode_b1";
        op.kind = OpKind::Attention;
        op.reads = {{act, DType::BF16}};
        op.writes = {{act, DType::BF16}};
        op.cost.compute_dtype = DType::BF16;
        op.cost.flops_per_kv_token = 4.0 * static_cast<double>(kQHeads * kHeadDim) / topo.attn_tp;
        op.cost.kv_bytes_per_kv_token = (2ull * kKvHeads * kHeadDim * 2ull) / topo.attn_tp;
        op.cost.repeat = full_layers;
        op.variants = single(is_prefill ? "attn_sdpa_prefill" : "attn_sdpa_decode_b1");
        b.add_op(prog, std::move(op));
      }
      {
        OpNode op;
        op.name = "attn_glue_ops";
        op.kind = OpKind::Elementwise;
        op.reads = {{act, DType::BF16}};
        op.writes = {{act, DType::BF16}};
        op.cost.compute_dtype = DType::BF16;
        op.cost.flops_per_token = 6.0 * 2048.0 / topo.attn_tp;
        op.cost.act_bytes_per_token = 6ull * 2048 / topo.attn_tp;
        op.cost.repeat = full_layers;
        op.variants = single("attn_glue_ops");
        b.add_op(prog, std::move(op));
      }
      add_gemm("attn_o_1024x2048", kH, 2048, full_layers, true, w_layers, act);
    }

    // 4. 24 SwiGLU MLP layers
    add_gemm("mlp_gate_up_7168x1024", kInter * 2, kH, layers, true, w_layers, act);
    {
      OpNode op;
      op.name = "silu_mul_3584";
      op.kind = OpKind::Elementwise;
      op.reads = {{act, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      op.cost.compute_dtype = DType::BF16;
      op.cost.flops_per_token = 4.0 * kInter / topo.attn_tp;
      op.cost.act_bytes_per_token = 6ull * kInter / topo.attn_tp;
      op.cost.repeat = layers;
      op.variants = single("silu_mul_3584");
      b.add_op(prog, std::move(op));
    }
    add_gemm("mlp_down_1024x3584", kH, kInter, layers, true, w_layers, act);

    // 4b. Residual adds + QKV/output transpose/layout copies (2x residual + QKV/attn layout per layer)
    {
      OpNode op;
      op.name = "residual_and_layout";
      op.kind = OpKind::Elementwise;
      op.reads = {{act, DType::BF16}};
      op.writes = {{act, DType::BF16}};
      op.cost.compute_dtype = DType::BF16;
      op.cost.flops_per_token = 2.0 * kH;
      // 2 residual adds (6*H*2B) + layout/transpose traffic (~8*H*2B) = 28 KiB/token/layer.
      op.cost.act_bytes_per_token = 14ull * kH * 2ull;
      op.cost.repeat = layers;
      op.variants = single("residual_and_layout");
      b.add_op(prog, std::move(op));
    }

    // 5. Tied LM Head (prefill runs only on the last token; decode runs on all B tokens)
    if (is_prefill) {
      add_gemm("lm_head_last1", kVocab, kH, 1, false, w_embed, logits, /*last_token_only=*/true);
    } else {
      add_gemm("lm_head_248320x1024", kVocab, kH, 1, false, w_embed, logits, /*last_token_only=*/false);
    }
  };

  populate("prefill", true);
  populate("decode", false);
  return b.build();
}

}  // namespace finfer::models
