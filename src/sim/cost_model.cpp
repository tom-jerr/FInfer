#include "finfer/sim/cost_model.hpp"

#include <algorithm>
#include <cmath>

namespace finfer {

bool CostModel::try_interpolate(const std::string& key, double x, double& out_us) const {
  auto it = profile_.calibrated_tables.find(key);
  if (it == profile_.calibrated_tables.end() || it->second.empty()) return false;
  const auto& pts = it->second;
  if (x < pts.front().x || x > pts.back().x) return false;
  if (pts.size() == 1 || x == pts.front().x) {
    out_us = pts.front().us;
    return true;
  }
  auto hi_it = std::lower_bound(pts.begin(), pts.end(), x,
                                [](const CalibPoint& p, double v) { return p.x < v; });
  if (hi_it == pts.end()) {
    out_us = pts.back().us;
    return true;
  }
  if (hi_it->x == x) {
    out_us = hi_it->us;
    return true;
  }
  const auto& lo = *(hi_it - 1);
  const auto& hi = *hi_it;
  // Piecewise log-linear interpolation.
  double t = (std::log(x) - std::log(lo.x)) / (std::log(hi.x) - std::log(lo.x));
  out_us = std::exp(std::log(lo.us) + t * (std::log(hi.us) - std::log(lo.us)));
  return true;
}

OpTimeEstimate CostModel::estimate_op_us(const OpNode& op, const ShapeCtx& ctx, bool graph_mode) const {
  const auto& sp = profile_.spec;
  const double tokens = static_cast<double>(ctx.tokens);
  const double seqs = static_cast<double>(ctx.seqs);
  const double kv_sum = static_cast<double>(ctx.kv_tokens_sum);

  // Sparse Attention KV budget cap (e.g. Qwen4 DSA budget = 2048 tokens per seq)
  double eff_kv_sum = kv_sum;
  if (op.cost.sparse_kv_budget > 0 && seqs > 0.0) {
    const double ctx_per_seq = kv_sum / seqs;
    const double eff_ctx = std::min(ctx_per_seq, static_cast<double>(op.cost.sparse_kv_budget));
    eff_kv_sum = eff_ctx * seqs;
  }

  // MoE Coupon-Collector active expert saturation & dynamic EP load imbalance
  double flop_scale = op.cost.is_moe_routed ? moe_gamma_ : 1.0;
  double weight_scale = op.cost.is_moe_routed ? moe_gamma_ : 1.0;
  double moe_tok_scale = 1.0;
  if (op.cost.is_moe_routed && op.cost.moe_num_experts > 0 && op.cost.moe_top_k > 0) {
    moe_tok_scale = static_cast<double>(std::max<uint32_t>(1, op.cost.moe_tokens_mult));
    const double t_moe = tokens * moe_tok_scale;
    const double p = static_cast<double>(op.cost.moe_top_k) / static_cast<double>(op.cost.moe_num_experts);
    const double f_active = 1.0 - std::pow(std::max(0.0, 1.0 - p), t_moe);
    double ep_gamma = 1.0;
    if (op.cost.moe_ep_ranks > 1) {
      const double n_act = std::max(1.0, t_moe * static_cast<double>(op.cost.moe_top_k));
      const double ep = static_cast<double>(op.cost.moe_ep_ranks);
      // Expected max/mean load across EP ranks (binomial normal approx, validated for ep=2..8)
      ep_gamma = 1.0 + std::sqrt((2.0 * (ep - 1.0)) / (3.14159265358979323846 * n_act));
      ep_gamma = std::min(ep_gamma, 1.0 + (ep - 1.0) * 0.5);
    }
    flop_scale = ep_gamma * moe_tok_scale;
    weight_scale = std::min(1.0, f_active * (f_active < 0.95 ? ep_gamma : 1.0));
  }

  // Prefill/sample rows: lm_head only projects the last token of each sequence.
  const double row_tokens = op.cost.tokens_from_seqs ? seqs : tokens;

  double attn_pairs = eff_kv_sum;
  if (ctx.tokens > ctx.seqs) {
    const double per_seq_q = tokens / std::max(1.0, seqs);
    const double per_seq_kv = eff_kv_sum / std::max(1.0, seqs);
    if (op.cost.sparse_kv_budget > 0) {
      // Causal sparse attention: query i sees min(i, budget) keys. Full prefill T > budget
      // costs T*budget - budget^2/2 pairs, not T*budget/2.
      const double w = std::min(per_seq_kv, per_seq_q);
      attn_pairs = seqs * (per_seq_q * w - 0.5 * w * w);
    } else {
      attn_pairs = 0.5 * tokens * eff_kv_sum / std::max(1.0, seqs);
    }
  }
  const double flops = op.cost.flops_per_token * row_tokens * flop_scale +
                       op.cost.flops_per_kv_token * attn_pairs;
  const double bytes =
      static_cast<double>(op.cost.weight_bytes) * weight_scale +
      static_cast<double>(op.cost.act_bytes_per_token) * row_tokens * moe_tok_scale +
      static_cast<double>(op.cost.kv_bytes_per_kv_token) * eff_kv_sum +
      static_cast<double>(op.cost.state_bytes_per_seq) * seqs;

  const bool is_fp8 =
      (op.cost.compute_dtype == DType::FP8E4M3 || op.cost.compute_dtype == DType::FP8E5M2);
  const double peak_tflops = is_fp8 ? sp.peak_fp8_tflops : sp.peak_bf16_tflops;
  const double moe_eff = (op.cost.is_moe_routed && op.kind == OpKind::GroupedGemm && sp.fp8_moe_eff > 0.0)
                             ? sp.fp8_moe_eff
                             : 1.0;

  const uint64_t host_bytes =
      op.cost.host_bytes_per_token * static_cast<uint64_t>(op.cost.tokens_from_seqs ? ctx.seqs : ctx.tokens);
  const double host_bytes_d = static_cast<double>(host_bytes);
  const double io_us =
      (host_bytes > 0 && sp.host_io_bw_gbps > 0.0)
          ? sp.host_io_base_us + host_bytes_d / (sp.host_io_bw_gbps * 1e3)
          : 0.0;

  OpTimeEstimate est;
  est.compute_us = (flops > 0.0 && peak_tflops > 0.0)
                       ? flops / (sp.compute_eff * moe_eff * peak_tflops * 1e6)
                       : 0.0;
  est.mem_us = (bytes > 0.0 && sp.hbm_bw_gbps > 0.0)
                   ? bytes / (sp.bw_eff * moe_eff * sp.hbm_bw_gbps * 1e3)
                   : 0.0;
  est.io_us = io_us;
  est.flops = flops;
  est.bytes = bytes;
  est.host_bytes = host_bytes;
  est.l1_compute_us = (flops > 0.0 && peak_tflops > 0.0) ? flops / (peak_tflops * 1e6) : 0.0;
  est.l1_mem_us = (bytes > 0.0 && sp.hbm_bw_gbps > 0.0) ? bytes / (sp.hbm_bw_gbps * 1e3) : 0.0;

  if (op.cost.comm_group_size > 1 && op.cost.comm_bytes_per_token > 0) {
    const double g = static_cast<double>(op.cost.comm_group_size);
    const double factor = (op.kind == OpKind::CollectiveAllReduce) ? (2.0 * (g - 1.0) / g) : ((g - 1.0) / g);
    const double comm_scale = (op.cost.moe_num_experts > 0) ? 1.0 : (op.cost.is_moe_routed ? moe_gamma_ : 1.0);
    const double comm_bytes = static_cast<double>(op.cost.comm_bytes_per_token) * tokens * comm_scale;
    const double alpha_us = (graph_mode && sp.graph_comm_alpha_us > 0.0) ? sp.graph_comm_alpha_us : sp.link_alpha_us;
    est.comm_us = alpha_us + (comm_bytes * factor) / (sp.link_bw_gbps * 1e3);
  }

  double x_key = tokens;
  if (op.kind == OpKind::Attention) x_key = std::max(1.0, eff_kv_sum);
  if (op.kind == OpKind::MoEAllToAll || op.kind == OpKind::CollectiveAllReduce ||
      op.kind == OpKind::CollectiveAllGather || op.kind == OpKind::CollectiveReduceScatter) {
    x_key = std::max(1.0, static_cast<double>(op.cost.comm_bytes_per_token) * tokens);
  }

  double calib_us = 0.0;
  const std::string specific_key =
      std::string(op_kind_name(op.kind)) + ":" + std::string(dtype_name(op.cost.compute_dtype));
  const std::string graph_key = graph_mode ? (std::string(op_kind_name(op.kind)) + ":graph") : "";
  if (try_interpolate(op.name, x_key, calib_us) ||
      (!graph_key.empty() && try_interpolate(graph_key, x_key, calib_us)) ||
      try_interpolate(specific_key, x_key, calib_us) ||
      try_interpolate(op_kind_name(op.kind), x_key, calib_us)) {
    est.used_calibration = true;
    const bool is_comm_op = (op.kind == OpKind::MoEAllToAll || op.kind == OpKind::CollectiveAllReduce ||
                             op.kind == OpKind::CollectiveAllGather || op.kind == OpKind::CollectiveReduceScatter);
    const double per_op_tax = graph_mode ? sp.graph_op_launch_us : sp.eager_launch_us;
    const double repeat = static_cast<double>(op.cost.repeat);
    est.io_us *= repeat;
    est.flops *= repeat;
    est.bytes *= repeat;
    est.host_bytes *= op.cost.repeat;
    est.l1_compute_us *= repeat;
    est.l1_mem_us *= repeat;
    est.total_us = (calib_us + per_op_tax) * repeat + est.io_us;
    if (is_comm_op) est.comm_us = est.total_us;
    return est;
  }

  const double launch_us = graph_mode ? sp.graph_op_launch_us : sp.eager_launch_us;
  const double single_us = std::max(est.compute_us, est.mem_us) + est.comm_us + est.io_us + launch_us;
  est.compute_us *= static_cast<double>(op.cost.repeat);
  est.mem_us *= static_cast<double>(op.cost.repeat);
  est.comm_us *= static_cast<double>(op.cost.repeat);
  est.io_us *= static_cast<double>(op.cost.repeat);
  est.flops *= static_cast<double>(op.cost.repeat);
  est.bytes *= static_cast<double>(op.cost.repeat);
  est.host_bytes *= op.cost.repeat;
  est.l1_compute_us *= static_cast<double>(op.cost.repeat);
  est.l1_mem_us *= static_cast<double>(op.cost.repeat);
  est.total_us = single_us * static_cast<double>(op.cost.repeat);
  return est;
}

ProgramTimeEstimate CostModel::estimate_program_us(const ProgramSpec& prog, const ShapeCtx& ctx) const {
  ProgramTimeEstimate out;
  if (prog.graph_enabled) out.total_us += profile_.spec.graph_launch_us;

  std::vector<OpTimeEstimate> ests;
  ests.reserve(prog.ops.size());
  double total_non_comm_us = 0.0;
  for (const auto& op : prog.ops) {
    auto est = estimate_op_us(op, ctx, prog.graph_enabled);
    out.total_us += est.total_us;
    out.op_us[op.name] += est.total_us;
    out.l1_compute_us += est.l1_compute_us;
    out.l1_mem_us += est.l1_mem_us;
    out.l2_us += std::max(est.compute_us, est.mem_us);
    const bool is_comm =
        (est.comm_us > 0.0 && est.compute_us == 0.0 && est.mem_us == 0.0 && est.io_us == 0.0);
    if (is_comm) {
      out.comm_us += est.comm_us;
    } else {
      const double non_io_us = std::max(0.0, est.total_us - est.io_us);
      out.compute_us += non_io_us;
      total_non_comm_us += non_io_us;
      out.io_us += est.io_us;
    }
    ests.push_back(est);
  }

  // Account for multi-stream comm-compute overlap (SE-overlap or DBO).
  const double ov_eff = std::clamp(profile_.spec.comm_overlap_eff, 0.0, 1.0);
  if (ov_eff > 0.0) {
    std::map<std::string, double> partner_remaining;
    for (const auto& [name, us] : out.op_us) partner_remaining[name] = us;
    double dbo_remaining = 0.5 * total_non_comm_us;
    double io_remaining = total_non_comm_us;

    for (size_t i = 0; i < prog.ops.size(); ++i) {
      const auto& op = prog.ops[i];
      if (op.cost.overlap_fraction <= 0.0) continue;
      const double frac = std::clamp(op.cost.overlap_fraction, 0.0, 1.0);

      // Pinned-host lookup (PLE n-gram) is issued on a side stream before the owning layer and
      // overlaps the preceding layer's compute. Its own HBM write does not count as hideable time.
      if (ests[i].io_us > 0.0) {
        const double candidate_io = ests[i].io_us * frac;
        const double self_compute = std::max(0.0, ests[i].total_us - ests[i].io_us - ests[i].comm_us);
        const double budget = std::max(0.0, io_remaining - self_compute);
        const double hidden = std::min(candidate_io, budget) * ov_eff;
        io_remaining = std::max(0.0, io_remaining - self_compute - hidden);
        out.overlapped_us += hidden;
        out.total_us = std::max(0.0, out.total_us - hidden);
        continue;
      }

      if (ests[i].comm_us <= 0.0) continue;
      const double candidate_comm = ests[i].comm_us * frac;
      double hidden = 0.0;
      if (op.cost.overlap_partner == "*") {
        // DBO requires >= 2 tokens to split into 2 microbatches; small-batch split penalty absorbed via eff.
        if (ctx.tokens >= 2) {
          hidden = std::min(candidate_comm, dbo_remaining) * ov_eff;
          dbo_remaining = std::max(0.0, dbo_remaining - hidden);
        }
      } else if (!op.cost.overlap_partner.empty()) {
        auto it = partner_remaining.find(op.cost.overlap_partner);
        if (it != partner_remaining.end() && it->second > 0.0) {
          hidden = std::min(candidate_comm, it->second) * ov_eff;
          it->second = std::max(0.0, it->second - hidden);
        }
      }
      out.overlapped_us += hidden;
      out.total_us = std::max(0.0, out.total_us - hidden);
    }
  }
  return out;
}

double CostModel::estimate_pool_act_us(const PoolAct& act) const {
  if (act.bytes == 0 || profile_.spec.hbm_bw_gbps <= 0.0) return 0.0;
  // Copy reads + writes HBM (2x bytes); ZeroSlot writes HBM (1x bytes).
  const double mult = (act.kind == PoolActKind::ZeroSlot) ? 1.0 : 2.0;
  return (static_cast<double>(act.bytes) * mult) /
         (profile_.spec.bw_eff * profile_.spec.hbm_bw_gbps * 1e3);
}

}  // namespace finfer
