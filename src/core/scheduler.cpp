#include "finfer/core/scheduler.hpp"

#include <algorithm>
#include <limits>

namespace finfer {

LockstepScheduler::LockstepScheduler(ParallelConfig topo, SchedulerPolicy policy,
                                     std::vector<std::unique_ptr<IStatePool>> rank_pools,
                                     std::vector<std::unique_ptr<IPrefixCache>> dp_caches)
    : topo_(topo),
      policy_(std::move(policy)),
      rank_pools_(std::move(rank_pools)),
      dp_caches_(std::move(dp_caches)),
      prefilling_(topo.attn_dp),
      running_(topo.attn_dp),
      pending_acts_(topo.world_size) {}

uint32_t LockstepScheduler::bucket_for(uint32_t n) const {
  if (n == 0) return 1;
  for (uint32_t b : policy_.decode_buckets) {
    if (b >= n) return b;
  }
  return n;
}

uint32_t LockstepScheduler::active_count_in_group(uint32_t g) const {
  return static_cast<uint32_t>(prefilling_[g].size() + running_[g].size());
}

Status LockstepScheduler::submit(Request req, uint64_t /*now_us*/) {
  if (req.prompt_tokens == 0) {
    ++metrics_.rejected;
    return Status::Error(ErrorCode::InvalidArg, "prompt_tokens must be > 0");
  }
  const uint32_t worst = req.prompt_tokens + req.max_new_tokens;
  const auto& b = rank_pools_[0]->budget();
  const uint32_t need_pages = (worst + b.page_tokens - 1) / b.page_tokens;
  if (need_pages > b.total_pages) {
    ++metrics_.rejected;
    return Status::Error(ErrorCode::ExceedsPool, "request exceeds rank pool capacity");
  }
  ++metrics_.submitted;
  waiting_.push_back(std::move(req));
  return Status::Ok();
}

void LockstepScheduler::release_seq_leases(ActiveSeq& seq) {
  auto ranks = topo_.ranks_in_dp_group(seq.dp_group);
  for (size_t i = 0; i < seq.rank_leases.size() && i < ranks.size(); ++i) {
    rank_pools_[ranks[i]]->release_lease(seq.rank_leases[i]);
  }
  seq.rank_leases.clear();
}

void LockstepScheduler::abort(uint64_t request_id, uint64_t /*now_us*/) {
  for (auto it = waiting_.begin(); it != waiting_.end(); ++it) {
    if (it->id == request_id) {
      waiting_.erase(it);
      ++metrics_.aborted;
      return;
    }
  }
  for (auto& q : prefilling_) {
    for (auto it = q.begin(); it != q.end(); ++it) {
      if (it->req.id == request_id) {
        release_seq_leases(*it);
        q.erase(it);
        ++metrics_.aborted;
        return;
      }
    }
  }
  for (auto& r : running_) {
    for (auto it = r.begin(); it != r.end(); ++it) {
      if (it->req.id == request_id) {
        release_seq_leases(*it);
        r.erase(it);
        ++metrics_.aborted;
        return;
      }
    }
  }
}

bool LockstepScheduler::evict_from_group(uint32_t g) {
  auto victim = dp_caches_[g]->evict_one();
  if (!victim.has_value()) return false;
  for (uint32_t r : topo_.ranks_in_dp_group(g)) {
    rank_pools_[r]->drop_checkpoint(*victim);
  }
  ++metrics_.evictions;
  return true;
}

bool LockstepScheduler::try_admit_one(const Request& req, uint64_t now_us,
                                      std::vector<std::vector<PoolAct>>& rank_acts) {
  // Choose DP group: longest prefix hit, then fewest active seqs, then fewest used pages.
  uint32_t best_g = std::numeric_limits<uint32_t>::max();
  PrefixHit best_hit;
  uint32_t best_active = std::numeric_limits<uint32_t>::max();
  uint32_t best_pages = std::numeric_limits<uint32_t>::max();

  for (uint32_t g = 0; g < topo_.config().attn_dp; ++g) {
    if (active_count_in_group(g) >= policy_.max_seqs_per_dp_rank) continue;
    auto hit = dp_caches_[g]->lookup(req.block_hashes, req.prompt_tokens, now_us);
    uint32_t act = active_count_in_group(g);
    uint32_t pages = rank_pools_[topo_.ranks_in_dp_group(g)[0]]->stats().pages_used;
    bool better = (best_g == std::numeric_limits<uint32_t>::max()) ||
                  (hit.matched_tokens > best_hit.matched_tokens) ||
                  (hit.matched_tokens == best_hit.matched_tokens && act < best_active) ||
                  (hit.matched_tokens == best_hit.matched_tokens && act == best_active && pages < best_pages);
    if (better) {
      best_g = g;
      best_hit = hit;
      best_active = act;
      best_pages = pages;
    }
  }
  if (best_g == std::numeric_limits<uint32_t>::max()) return false;

  const auto ranks = topo_.ranks_in_dp_group(best_g);
  const uint32_t worst = req.prompt_tokens + req.max_new_tokens;

  while (true) {
    std::vector<LeaseHandle> acquired;
    std::vector<std::vector<PoolAct>> local_acts(ranks.size());
    bool busy = false;

    for (size_t i = 0; i < ranks.size(); ++i) {
      auto res = best_hit.checkpoint.has_value()
                     ? rank_pools_[ranks[i]]->lease_from(*best_hit.checkpoint, worst)
                     : rank_pools_[ranks[i]]->lease(worst);
      if (!res.ok()) {
        // Roll back any leases acquired on earlier TP ranks.
        for (size_t j = 0; j < acquired.size(); ++j) {
          rank_pools_[ranks[j]]->release_lease(acquired[j]);
        }
        if (res.status().code == ErrorCode::Busy) {
          busy = true;
          break;
        }
        return false;
      }
      acquired.push_back(res.value().lease);
      local_acts[i] = std::move(res.value().acts);
    }

    if (!busy) {
      for (size_t i = 0; i < ranks.size(); ++i) {
        for (auto& act : local_acts[i]) rank_acts[ranks[i]].push_back(act);
      }
      metrics_.prefix_query_tokens += req.prompt_tokens;
      metrics_.prefix_hit_tokens += best_hit.matched_tokens;

      ActiveSeq seq;
      seq.req = req;
      seq.dp_group = best_g;
      seq.pos = best_hit.matched_tokens;
      seq.prefix_hit = best_hit.matched_tokens;
      if (best_hit.entry_id != 0) seq.parent_cache_entry = best_hit.entry_id;
      seq.rank_leases = std::move(acquired);
      prefilling_[best_g].push_back(std::move(seq));
      return true;
    }

    if (!evict_from_group(best_g)) return false;
    // Re-lookup in case the evicted entry was best_hit itself.
    best_hit = dp_caches_[best_g]->lookup(req.block_hashes, req.prompt_tokens, now_us);
  }
}

void LockstepScheduler::checkpoint_seq(ActiveSeq& seq, uint32_t token_len, uint64_t now_us,
                                       std::vector<std::vector<PoolAct>>& rank_acts) {
  const auto ranks = topo_.ranks_in_dp_group(seq.dp_group);
  while (true) {
    std::vector<CheckpointHandle> cks;
    std::vector<std::vector<PoolAct>> local_acts(ranks.size());
    bool busy = false;
    for (size_t i = 0; i < ranks.size(); ++i) {
      auto res = rank_pools_[ranks[i]]->checkpoint(seq.rank_leases[i], token_len);
      if (!res.ok()) {
        for (size_t j = 0; j < cks.size(); ++j) rank_pools_[ranks[j]]->drop_checkpoint(cks[j]);
        if (res.status().code == ErrorCode::Busy) {
          busy = true;
          break;
        }
        return;
      }
      cks.push_back(res.value().checkpoint);
      local_acts[i] = std::move(res.value().acts);
    }
    if (!busy) {
      for (size_t i = 0; i < ranks.size(); ++i) {
        for (auto& act : local_acts[i]) rank_acts[ranks[i]].push_back(act);
      }
      CacheInsertMeta meta;
      meta.session_id = seq.req.session_id;
      meta.now_us = now_us;
      meta.stateful = policy_.has_recurrent_state;
      meta.parent_entry_id = seq.parent_cache_entry;
      seq.parent_cache_entry = dp_caches_[seq.dp_group]->insert(seq.req.block_hashes, token_len, cks[0], meta);
      return;
    }
    if (!evict_from_group(seq.dp_group)) return;  // checkpoint is optional optimization, never fails request
  }
}

std::optional<StepPlan> LockstepScheduler::schedule_step(uint64_t now_us) {
  while (!waiting_.empty()) {
    if (!try_admit_one(waiting_.front(), now_us, pending_acts_)) break;
    waiting_.pop_front();
  }

  bool any_prefill = false;
  bool any_decode = false;
  for (uint32_t g = 0; g < topo_.config().attn_dp; ++g) {
    if (!prefilling_[g].empty()) any_prefill = true;
    if (!running_[g].empty()) any_decode = true;
  }
  if (!any_prefill && !any_decode) return std::nullopt;

  StepPlan plan;
  plan.step_id = next_step_id_++;
  plan.rank_orders.resize(topo_.config().world_size);

  if (any_prefill) {
    plan.mode = BatchMode::ChunkedPrefill;
    plan.program_id = "prefill";
    for (uint32_t g = 0; g < topo_.config().attn_dp; ++g) {
      const auto ranks = topo_.ranks_in_dp_group(g);
      uint32_t active_seqs = 0;
      uint32_t active_rows = 0;
      uint32_t max_ctx = 0;
      uint64_t kv_sum = 0;
      std::vector<ScheduledSeq> seqs;
      if (!prefilling_[g].empty()) {
        auto& s = prefilling_[g].front();
        uint32_t rem = s.req.prompt_tokens - s.pos;
        uint32_t chunk = std::min(rem, policy_.prefill_chunk_tokens);
        if (policy_.has_recurrent_state && s.req.history_boundary_tokens > s.pos &&
            s.pos + chunk > s.req.history_boundary_tokens) {
          chunk = s.req.history_boundary_tokens - s.pos;
        }
        s.last_chunk_len = chunk;
        active_seqs = 1;
        active_rows = chunk;
        max_ctx = s.pos + chunk;
        kv_sum = max_ctx;
        seqs.push_back({s.req.id, chunk, max_ctx, true});
      } else {
        // Idle DP rank gets a 1-token dummy pad row for lockstep EP collectives (Review Focus #3).
        seqs.push_back({0, 1, 1, false});
      }
      for (uint32_t r : ranks) {
        RankOrder ord;
        ord.rank = r;
        ord.program_id = "prefill";
        ord.mode = BatchMode::ChunkedPrefill;
        ord.active_seqs = active_seqs;
        ord.active_rows = active_rows;
        ord.padded_rows = std::max<uint32_t>(1, active_rows);
        ord.max_ctx_len = std::max<uint32_t>(1, max_ctx);
        ord.kv_tokens_sum = std::max<uint64_t>(1, kv_sum);
        ord.spec_rows = 1;
        ord.acts = std::move(pending_acts_[r]);
        pending_acts_[r].clear();
        ord.seqs = seqs;
        plan.rank_orders[r] = std::move(ord);
      }
    }
  } else {
    plan.mode = BatchMode::DecodeStep;
    plan.program_id = "decode";
    uint32_t max_running = 0;
    for (uint32_t g = 0; g < topo_.config().attn_dp; ++g) {
      max_running = std::max<uint32_t>(max_running, static_cast<uint32_t>(running_[g].size()));
    }
    const uint32_t padded = bucket_for(max_running);
    for (uint32_t g = 0; g < topo_.config().attn_dp; ++g) {
      const auto ranks = topo_.ranks_in_dp_group(g);
      uint32_t max_ctx = 0;
      uint64_t kv_sum = 0;
      std::vector<ScheduledSeq> seqs;
      for (const auto& s : running_[g]) {
        uint32_t ctx = s.pos + 1;
        max_ctx = std::max(max_ctx, ctx);
        kv_sum += ctx;
        seqs.push_back({s.req.id, 1, ctx, true});
      }
      if (seqs.empty()) seqs.push_back({0, 1, 1, false});
      for (uint32_t r : ranks) {
        RankOrder ord;
        ord.rank = r;
        ord.program_id = "decode";
        ord.mode = BatchMode::DecodeStep;
        ord.active_seqs = static_cast<uint32_t>(running_[g].size());
        ord.active_rows = static_cast<uint32_t>(running_[g].size());
        ord.padded_rows = padded;
        ord.max_ctx_len = std::max<uint32_t>(1, max_ctx);
        ord.kv_tokens_sum = std::max<uint64_t>(1, kv_sum);
        ord.spec_rows = 1;
        ord.acts = std::move(pending_acts_[r]);
        pending_acts_[r].clear();
        ord.seqs = seqs;
        plan.rank_orders[r] = std::move(ord);
      }
    }
  }

  ++metrics_.total_steps;
  in_flight_ = plan;
  return plan;
}

void LockstepScheduler::on_step_complete(const std::vector<RankAnswer>& answers, uint64_t now_us) {
  if (!in_flight_.has_value()) return;
  const BatchMode mode = in_flight_->mode;
  in_flight_.reset();

  if (mode == BatchMode::ChunkedPrefill) {
    for (uint32_t g = 0; g < topo_.config().attn_dp; ++g) {
      if (prefilling_[g].empty()) continue;
      auto& s = prefilling_[g].front();
      if (s.last_chunk_len == 0) continue;
      s.pos += s.last_chunk_len;
      s.last_chunk_len = 0;

      if (policy_.has_recurrent_state && s.req.history_boundary_tokens > 0 &&
          s.pos == s.req.history_boundary_tokens && !s.history_checkpointed) {
        checkpoint_seq(s, s.pos, now_us, pending_acts_);
        s.history_checkpointed = true;
      } else if (!policy_.has_recurrent_state) {
        const uint32_t aligned = (s.pos / policy_.page_tokens) * policy_.page_tokens;
        if (aligned > s.prefix_hit && aligned < s.req.prompt_tokens) {
          checkpoint_seq(s, aligned, now_us, pending_acts_);
        }
      }

      if (s.pos >= s.req.prompt_tokens) {
        ActiveSeq ready = std::move(s);
        prefilling_[g].pop_front();
        if (ready.req.max_new_tokens == 0) {
          release_seq_leases(ready);
          ++metrics_.completed;
        } else {
          running_[g].push_back(std::move(ready));
        }
      }
    }
    return;
  }

  // DecodeStep completion: collect emitted tokens from each DP group's lead rank.
  std::map<uint64_t, EmittedToken> emitted_map;
  for (uint32_t g = 0; g < topo_.config().attn_dp; ++g) {
    const uint32_t lead = topo_.ranks_in_dp_group(g)[0];
    for (const auto& ans : answers) {
      if (ans.rank != lead) continue;
      for (const auto& tok : ans.emitted) emitted_map[tok.request_id] = tok;
    }
  }

  for (uint32_t g = 0; g < topo_.config().attn_dp; ++g) {
    auto& run = running_[g];
    const auto ranks = topo_.ranks_in_dp_group(g);
    for (auto it = run.begin(); it != run.end();) {
      auto eit = emitted_map.find(it->req.id);
      uint32_t inc = eit != emitted_map.end() ? eit->second.accepted_rows : 1u;
      bool done = (eit != emitted_map.end() && eit->second.finished);
      it->generated += inc;
      it->pos += inc;
      if (done || it->generated >= it->req.max_new_tokens) {
        // Pure-paged always retires; recurrent-state retires only if no history_boundary checkpoint was saved.
        bool should_retire = !policy_.has_recurrent_state || !it->history_checkpointed;
        if (should_retire) {
          std::vector<CheckpointHandle> cks;
          for (size_t i = 0; i < ranks.size(); ++i) {
            auto rck = rank_pools_[ranks[i]]->retire(it->rank_leases[i], it->pos);
            if (rck.ok()) cks.push_back(rck.value());
          }
          if (!cks.empty()) {
            CacheInsertMeta meta;
            meta.session_id = it->req.session_id;
            meta.now_us = now_us;
            meta.stateful = policy_.has_recurrent_state;
            meta.parent_entry_id = it->parent_cache_entry;
            dp_caches_[g]->insert(it->req.block_hashes, it->pos, cks[0], meta);
          }
          it->rank_leases.clear();
        } else {
          release_seq_leases(*it);
        }
        ++metrics_.completed;
        it = run.erase(it);
      } else {
        ++it;
      }
    }
  }
}

bool LockstepScheduler::has_pending_work() const {
  if (!waiting_.empty()) return true;
  for (const auto& q : prefilling_) {
    if (!q.empty()) return true;
  }
  for (const auto& r : running_) {
    if (!r.empty()) return true;
  }
  return false;
}

}  // namespace finfer
