#include "finfer/sim/parallel_advisor.hpp"

#include <algorithm>

namespace finfer {
namespace {

std::vector<ParallelConfig> enumerate_single_node_configs(uint32_t max_world) {
  std::vector<ParallelConfig> out;
  for (uint32_t w : {1u, 2u, 4u, 8u}) {
    if (w > max_world) continue;
    for (uint32_t pp : {1u, 2u}) {
      if (pp > w || (w % pp) != 0) continue;
      if (pp > 1 && w != 2) continue;  // keep search compact; PP=2 on 2-card node
      uint32_t sw = w / pp;
      for (uint32_t attn_tp : {1u, 2u, 4u, 8u}) {
        if (attn_tp > sw || (sw % attn_tp) != 0) continue;
        uint32_t attn_dp = sw / attn_tp;
        for (uint32_t moe_ep : {1u, 2u, 4u, 8u}) {
          if (moe_ep > sw || (sw % moe_ep) != 0) continue;
          uint32_t moe_tp = sw / moe_ep;
          ParallelConfig cfg{w, attn_tp, attn_dp, 1u, moe_ep, moe_tp, pp, OverlapMode::None};
          if (SingleNodeTopology(cfg).validate().ok()) out.push_back(cfg);
        }
      }
    }
  }
  return out;
}

ModelGraph scale_template_graph(const ModelGraph& base, const ParallelConfig& cfg) {
  ModelGraph g = base;
  g.topology = cfg;
  SingleNodeTopology topo(cfg);
  for (auto& buf : g.buffers) {
    if (buf.kind == BufferKind::Weight) {
      uint32_t shard = topo.weight_shard_factor(buf.weight_role);
      buf.max_elements = std::max<uint64_t>(1, (buf.max_elements + shard - 1) / shard);
    }
  }
  for (auto& [_, prog] : g.programs) {
    for (auto& op : prog.ops) {
      if (op.cost.is_moe_routed) {
        op.cost.weight_bytes = std::max<uint64_t>(1, op.cost.weight_bytes / cfg.world_size);
      } else {
        op.cost.weight_bytes = std::max<uint64_t>(1, op.cost.weight_bytes / cfg.attn_tp);
        op.cost.flops_per_token /= static_cast<double>(cfg.attn_tp);
        op.cost.flops_per_kv_token /= static_cast<double>(cfg.attn_tp);
      }
      if (op.kind == OpKind::MoEAllToAll) op.cost.comm_group_size = cfg.moe_ep;
      if (op.kind == OpKind::CollectiveAllReduce) op.cost.comm_group_size = cfg.attn_tp;
    }
  }
  return g;
}

}  // namespace

std::vector<ParallelCandidate> ParallelAdvisor::recommend(const ModelGraphFactory& factory,
                                                          const HwProfile& profile,
                                                          const AdvisorQuery& query) {
  CostModel cost_model(profile, query.moe_imbalance_gamma);
  const auto& sp = profile.spec;
  std::vector<ParallelCandidate> results;

  for (const auto& cfg : enumerate_single_node_configs(query.max_world_size)) {
    ModelGraph g = factory(cfg);
    auto verified = GraphVerifier::verify(g);
    ParallelCandidate cand;
    cand.config = cfg;
    if (!verified.ok()) {
      cand.feasible = false;
      cand.reject_reason = verified.status().message;
      results.push_back(std::move(cand));
      continue;
    }
    const auto& vp = verified.value();
    cand.weight_bytes_per_rank = vp.total_weight_bytes;
    cand.host_bytes_per_rank = g.host_resident_bytes / std::max<uint32_t>(1, cfg.attn_tp);
    if (sp.host_ram_gb > 0.0 &&
        static_cast<double>(g.host_resident_bytes) > sp.host_ram_gb * static_cast<double>(1ull << 30)) {
      cand.feasible = false;
      cand.reject_reason = "OOM: pinned host n-gram table exceeds RAM";
      results.push_back(std::move(cand));
      continue;
    }
    const uint64_t fixed_hbm = vp.total_weight_bytes + vp.peak_workspace_bytes + sp.comm_reserve_bytes;
    if (fixed_hbm >= sp.vram_bytes) {
      cand.feasible = false;
      cand.reject_reason = "OOM: weights+workspace+comm exceed VRAM";
      results.push_back(std::move(cand));
      continue;
    }
    cand.free_kv_bytes_per_rank = sp.vram_bytes - fixed_hbm;

    uint64_t bytes_per_tok = 0;
    uint64_t bytes_per_seq = 0;
    for (const auto& st : g.states) {
      if (st.kind == StateKind::Paged) bytes_per_tok += st.bytes_per_unit;
      if (st.kind == StateKind::PerSeqSlot) bytes_per_seq += st.bytes_per_unit;
    }
    const uint64_t per_seq_mem = bytes_per_tok * query.target_ctx + bytes_per_seq;
    auto dec_it = g.programs.find("decode");
    if (dec_it == g.programs.end()) {
      cand.feasible = false;
      cand.reject_reason = "missing decode program";
      results.push_back(std::move(cand));
      continue;
    }

    // Evaluate B=1 latency and search max SLO-compliant batch size.
    const auto& dec = dec_it->second;
    ShapeCtx b1{.tokens = 1, .seqs = 1, .max_ctx = query.target_ctx, .kv_tokens_sum = query.target_ctx};
    // For PP > 1, a single B=1 request traverses all PP stages serially.
    cand.decode_step_ms_b1 =
        (cost_model.estimate_program_us(dec, b1).total_us / 1000.0) * static_cast<double>(cfg.pp);

    for (uint32_t b : {1u, 2u, 4u, 8u, 16u, 24u, 32u, 48u, 64u, 96u, 128u}) {
      if (b > dec.max_seqs) break;
      if (per_seq_mem > 0 && static_cast<uint64_t>(b) * per_seq_mem > cand.free_kv_bytes_per_rank) break;
      ShapeCtx ctx{.tokens = b,
                   .seqs = b,
                   .max_ctx = query.target_ctx,
                   .kv_tokens_sum = static_cast<uint64_t>(b) * query.target_ctx};
      double stage_ms = cost_model.estimate_program_us(dec, ctx).total_us / 1000.0;
      // Under PP > 1, per-request TPOT still traverses all PP stages (serial latency = stage_ms * pp),
      // while aggregate pipelined throughput approaches b / stage_ms when b >= 2 * pp.
      double tpot_ms = stage_ms * static_cast<double>(cfg.pp);
      double tput_step_ms = (cfg.pp > 1 && b >= 2 * cfg.pp) ? stage_ms : tpot_ms;
      if (tpot_ms <= query.max_tpot_ms) {
        double tok_s = (static_cast<double>(b) * cfg.attn_dp) / (tput_step_ms / 1000.0);
        if (tok_s > cand.max_slo_output_tok_s) {
          cand.max_slo_output_tok_s = tok_s;
          cand.max_slo_batch_per_dp = b;
          cand.feasible = true;
        }
      }
    }
    if (!cand.feasible && cand.reject_reason.empty()) {
      cand.reject_reason = "violates TPOT SLO or insufficient KV memory for B=1";
    }
    results.push_back(std::move(cand));
  }

  std::sort(results.begin(), results.end(), [](const ParallelCandidate& a, const ParallelCandidate& b) {
    if (a.feasible != b.feasible) return a.feasible > b.feasible;
    if (a.max_slo_output_tok_s != b.max_slo_output_tok_s) {
      return a.max_slo_output_tok_s > b.max_slo_output_tok_s;
    }
    if (a.decode_step_ms_b1 != b.decode_step_ms_b1) return a.decode_step_ms_b1 < b.decode_step_ms_b1;
    return a.config.world_size < b.config.world_size;
  });
  return results;
}

std::vector<ParallelCandidate> ParallelAdvisor::recommend(const ModelGraph& template_graph,
                                                          const HwProfile& profile,
                                                          const AdvisorQuery& query) {
  return recommend(
      [&](const ParallelConfig& cfg) { return scale_template_graph(template_graph, cfg); },
      profile, query);
}

}  // namespace finfer
