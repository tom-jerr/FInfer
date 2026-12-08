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
  const double scale = op.cost.is_moe_routed ? moe_gamma_ : 1.0;

  const double attn_pairs =
      (ctx.tokens > ctx.seqs)
          ? (0.5 * tokens * kv_sum / std::max(1.0, seqs))
          : kv_sum;
  const double flops = (op.cost.flops_per_token * tokens + op.cost.flops_per_kv_token * attn_pairs) * scale;
  const double bytes =
      (static_cast<double>(op.cost.weight_bytes) +
       static_cast<double>(op.cost.act_bytes_per_token) * tokens +
       static_cast<double>(op.cost.kv_bytes_per_kv_token) * kv_sum +
       static_cast<double>(op.cost.state_bytes_per_seq) * seqs) *
      scale;

  const bool is_8bit_tc =
      (op.cost.compute_dtype == DType::FP8E4M3 || op.cost.compute_dtype == DType::FP8E5M2 ||
       op.cost.compute_dtype == DType::I8);
  const double peak_tflops = is_8bit_tc ? sp.peak_fp8_tflops : sp.peak_bf16_tflops;

  OpTimeEstimate est;
  est.compute_us = (flops > 0.0 && peak_tflops > 0.0) ? flops / (sp.compute_eff * peak_tflops * 1e6) : 0.0;
  est.mem_us = (bytes > 0.0 && sp.hbm_bw_gbps > 0.0) ? bytes / (sp.bw_eff * sp.hbm_bw_gbps * 1e3) : 0.0;

  if (op.cost.comm_group_size > 1 && op.cost.comm_bytes_per_token > 0) {
    const double g = static_cast<double>(op.cost.comm_group_size);
    const double factor = (op.kind == OpKind::CollectiveAllReduce) ? (2.0 * (g - 1.0) / g) : ((g - 1.0) / g);
    const double comm_bytes = static_cast<double>(op.cost.comm_bytes_per_token) * tokens * scale;
    est.comm_us = sp.link_alpha_us + (comm_bytes * factor) / (sp.link_bw_gbps * 1e3);
  }

  double x_key = tokens;
  if (op.kind == OpKind::Attention) x_key = std::max(1.0, kv_sum);
  if (op.kind == OpKind::MoEAllToAll || op.kind == OpKind::CollectiveAllReduce ||
      op.kind == OpKind::CollectiveAllGather || op.kind == OpKind::CollectiveReduceScatter) {
    x_key = std::max(1.0, static_cast<double>(op.cost.comm_bytes_per_token) * tokens);
  }

  double calib_us = 0.0;
  const std::string specific_key =
      std::string(op_kind_name(op.kind)) + ":" + std::string(dtype_name(op.cost.compute_dtype));
  if (try_interpolate(op.name, x_key, calib_us) ||
      try_interpolate(specific_key, x_key, calib_us) ||
      try_interpolate(op_kind_name(op.kind), x_key, calib_us)) {
    est.used_calibration = true;
    const double per_op_tax = graph_mode ? sp.graph_op_launch_us : sp.eager_launch_us;
    est.total_us = (calib_us + per_op_tax) * static_cast<double>(op.cost.repeat);
    return est;
  }

  const double launch_us = graph_mode ? sp.graph_op_launch_us : sp.eager_launch_us;
  const double single_us = std::max(est.compute_us, est.mem_us) + est.comm_us + launch_us;
  est.compute_us *= static_cast<double>(op.cost.repeat);
  est.mem_us *= static_cast<double>(op.cost.repeat);
  est.comm_us *= static_cast<double>(op.cost.repeat);
  est.total_us = single_us * static_cast<double>(op.cost.repeat);
  return est;
}

ProgramTimeEstimate CostModel::estimate_program_us(const ProgramSpec& prog, const ShapeCtx& ctx) const {
  ProgramTimeEstimate out;
  if (prog.graph_enabled) out.total_us += profile_.spec.graph_launch_us;
  for (const auto& op : prog.ops) {
    auto est = estimate_op_us(op, ctx, prog.graph_enabled);
    out.total_us += est.total_us;
    out.op_us[op.name] += est.total_us;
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
