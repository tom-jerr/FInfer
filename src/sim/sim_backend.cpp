#include "finfer/sim/sim_backend.hpp"

#include <algorithm>

namespace finfer {
namespace {

uint32_t next_pow2(uint32_t v) {
  if (v <= 1) return 1;
  uint32_t p = 1;
  while (p < v && p < (1u << 30)) p <<= 1;
  return p;
}

}  // namespace

SimBackend::SimBackend(VerifiedPlan plan, CostModel cost_model)
    : plan_(std::move(plan)), cost_model_(std::move(cost_model)) {}

Result<std::vector<RankAnswer>> SimBackend::execute_step(const StepPlan& step) {
  auto pit = plan_.graph.programs.find(step.program_id);
  if (pit == plan_.graph.programs.end()) {
    return Status::Error(ErrorCode::InvalidArg, "unknown program_id: " + step.program_id);
  }
  const auto& prog = pit->second;

  last_rank_us_.assign(step.rank_orders.size(), 0.0);
  double max_rank_us = 0.0;
  size_t slowest_idx = 0;
  std::vector<ProgramTimeEstimate> rank_ests(step.rank_orders.size());

  for (size_t i = 0; i < step.rank_orders.size(); ++i) {
    const auto& ord = step.rank_orders[i];
    double acts_us = 0.0;
    for (const auto& act : ord.acts) acts_us += cost_model_.estimate_pool_act_us(act);

    ShapeCtx ctx;
    ctx.tokens = std::max<uint32_t>(1, ord.padded_rows);
    ctx.seqs = std::max<uint32_t>(1, ord.active_seqs);
    ctx.max_ctx = std::max<uint32_t>(1, ord.max_ctx_len);
    ctx.kv_tokens_sum = std::max<uint64_t>(1, ord.kv_tokens_sum);

    rank_ests[i] = cost_model_.estimate_program_us(prog, ctx);
    double total_us = acts_us + rank_ests[i].total_us;
    last_rank_us_[i] = total_us;
    if (total_us >= max_rank_us) {
      max_rank_us = total_us;
      slowest_idx = i;
    }
  }

  last_step_us_ = max_rank_us;

  // Attribute op GPU seconds from the bottleneck rank and bucket step shape for workload.toml.
  if (!step.rank_orders.empty()) {
    for (const auto& [op_name, us] : rank_ests[slowest_idx].op_us) {
      op_gpu_seconds_[op_name] += us * 1e-6;
    }
    const auto& ref = step.rank_orders[slowest_idx];
    uint32_t groups = (ref.mode == BatchMode::ChunkedPrefill) ? 1u : std::max<uint32_t>(1, ref.padded_rows);
    uint32_t rows = (ref.mode == BatchMode::ChunkedPrefill) ? std::max<uint32_t>(1, ref.padded_rows) : 1u;
    uint32_t mean_ctx = static_cast<uint32_t>(ref.kv_tokens_sum / std::max<uint32_t>(1, ref.active_seqs));
    BucketKey key{ref.program_id, static_cast<int>(ref.mode), groups, rows, next_pow2(mean_ctx)};
    auto& acc = buckets_[key];
    acc.count += 1;
    acc.context_sum += mean_ctx;
  }

  std::vector<RankAnswer> answers;
  answers.reserve(step.rank_orders.size());
  for (const auto& ord : step.rank_orders) {
    RankAnswer ans;
    ans.rank = ord.rank;
    ans.step_id = step.step_id;
    ans.elapsed_us = max_rank_us;
    if (ord.mode == BatchMode::DecodeStep) {
      for (const auto& s : ord.seqs) {
        if (s.valid) ans.emitted.push_back({s.request_id, ord.spec_rows, false});
      }
    }
    answers.push_back(std::move(ans));
  }
  return answers;
}

std::vector<WorkloadBucket> SimBackend::workload_buckets() const {
  std::vector<WorkloadBucket> out;
  out.reserve(buckets_.size());
  for (const auto& [k, acc] : buckets_) {
    WorkloadBucket b;
    b.program_id = std::get<0>(k);
    b.mode = static_cast<BatchMode>(std::get<1>(k));
    b.groups = std::get<2>(k);
    b.rows = std::get<3>(k);
    b.weight = acc.count;
    b.mean_context = acc.count > 0 ? static_cast<uint32_t>(acc.context_sum / acc.count) : 0;
    out.push_back(std::move(b));
  }
  std::sort(out.begin(), out.end(), [](const WorkloadBucket& a, const WorkloadBucket& b) {
    if (a.weight != b.weight) return a.weight > b.weight;
    return a.program_id < b.program_id;
  });
  return out;
}

}  // namespace finfer
