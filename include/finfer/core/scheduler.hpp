#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <vector>

#include "finfer/core/parallel_topology.hpp"
#include "finfer/core/prefix_cache.hpp"
#include "finfer/core/state_pool.hpp"
#include "finfer/core/types.hpp"

namespace finfer {

struct SchedulerPolicy {
  uint32_t max_seqs_per_dp_rank = 64;
  uint32_t prefill_chunk_tokens = 2048;
  std::vector<uint32_t> decode_buckets = {1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128};
  bool has_recurrent_state = false;
  uint32_t page_tokens = 16;
  uint32_t max_prefilling_per_dp = 1;
  double wait_aging_per_sec = 0.25;
  bool interleave_prefill_decode = true;
};

struct SchedulerMetrics {
  uint64_t submitted = 0;
  uint64_t completed = 0;
  uint64_t aborted = 0;
  uint64_t rejected = 0;
  uint64_t evictions = 0;
  uint64_t prefix_query_tokens = 0;
  uint64_t prefix_hit_tokens = 0;
  uint64_t total_steps = 0;
};

class IScheduler {
 public:
  virtual ~IScheduler() = default;
  virtual Status submit(Request req, uint64_t now_us) = 0;
  virtual void abort(uint64_t request_id, uint64_t now_us) = 0;
  virtual std::optional<StepPlan> schedule_step(uint64_t now_us) = 0;
  virtual void on_step_complete(const std::vector<RankAnswer>& answers, uint64_t now_us) = 0;
  virtual bool has_pending_work() const = 0;
  virtual SchedulerMetrics metrics() const = 0;
};

class LockstepScheduler final : public IScheduler {
 public:
  LockstepScheduler(ParallelConfig topo, SchedulerPolicy policy,
                    std::vector<std::unique_ptr<IStatePool>> rank_pools,
                    std::vector<std::unique_ptr<IPrefixCache>> dp_caches);

  Status submit(Request req, uint64_t now_us) override;
  void abort(uint64_t request_id, uint64_t now_us) override;
  std::optional<StepPlan> schedule_step(uint64_t now_us) override;
  void on_step_complete(const std::vector<RankAnswer>& answers, uint64_t now_us) override;
  bool has_pending_work() const override;
  SchedulerMetrics metrics() const override { return metrics_; }

  const IStatePool& rank_pool(uint32_t rank) const { return *rank_pools_.at(rank); }

 private:
  struct WaitingReq {
    Request req;
    uint64_t submit_us = 0;
  };

  struct ActiveSeq {
    Request req;
    uint32_t dp_group = 0;
    uint32_t pos = 0;
    uint32_t generated = 0;
    uint32_t prefix_hit = 0;
    uint32_t last_chunk_len = 0;
    bool history_checkpointed = false;
    std::optional<uint64_t> parent_cache_entry;
    std::vector<LeaseHandle> rank_leases;  // aligned with ranks_in_dp_group(dp_group)
  };

  uint32_t bucket_for(uint32_t n) const;
  uint32_t active_count_in_group(uint32_t g) const;
  uint32_t reserved_worst_pages_in_group(uint32_t g) const;
  bool ensure_decode_pages(ActiveSeq& seq, uint32_t target_tokens);
  bool try_admit_one(const Request& req, uint64_t now_us, std::vector<std::vector<PoolAct>>& rank_acts);
  bool evict_from_group(uint32_t g);
  void release_seq_leases(ActiveSeq& seq);
  void checkpoint_seq(ActiveSeq& seq, uint32_t token_len, uint64_t now_us,
                      std::vector<std::vector<PoolAct>>& rank_acts);

  SingleNodeTopology topo_;
  SchedulerPolicy policy_;
  std::vector<std::unique_ptr<IStatePool>> rank_pools_;
  std::vector<std::unique_ptr<IPrefixCache>> dp_caches_;
  std::deque<WaitingReq> waiting_;
  std::vector<std::deque<ActiveSeq>> prefilling_;  // per DP group
  std::vector<std::vector<ActiveSeq>> running_;    // per DP group
  std::vector<std::vector<PoolAct>> pending_acts_; // per rank acts queued for next step
  std::optional<StepPlan> in_flight_;
  bool last_step_was_prefill_ = false;
  uint64_t next_step_id_ = 1;
  SchedulerMetrics metrics_;
};

}  // namespace finfer
