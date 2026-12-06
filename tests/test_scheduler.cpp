#include <memory>
#include <vector>

#include "test_util.hpp"
#include "finfer/core/scheduler.hpp"

namespace {

finfer::Request make_req(uint64_t id, uint64_t session, uint32_t prompt, uint32_t max_new,
                         std::vector<uint64_t> hashes, uint32_t hist_boundary = 0) {
  finfer::Request r;
  r.id = id;
  r.session_id = session;
  r.prompt_tokens = prompt;
  r.max_new_tokens = max_new;
  r.history_boundary_tokens = hist_boundary;
  r.block_hashes = std::move(hashes);
  return r;
}

}  // namespace

FINFER_TEST(scheduler_dp_attn_ep_dummy_pad_on_idle_rank) {
  // Pinning Review Focus #3: 2 DP ranks with EP=2 -> rank 0 active, rank 1 receives dummy valid=0 pad
  finfer::ParallelConfig topo{.world_size = 2, .attn_tp = 1, .attn_dp = 2, .dcp = 1, .moe_ep = 2, .moe_tp = 1};
  FINFER_CHECK(finfer::SingleNodeTopology(topo).validate().ok());

  std::vector<std::unique_ptr<finfer::IStatePool>> pools;
  std::vector<std::unique_ptr<finfer::IPrefixCache>> caches;
  for (uint32_t i = 0; i < 2; ++i) {
    pools.push_back(std::make_unique<finfer::FixedArenaStatePool>(
        finfer::PoolBudget{.total_pages = 32, .total_slots = 8, .page_tokens = 16, .has_slots = true}));
    caches.push_back(std::make_unique<finfer::RadixPrefixCache>(16));
  }
  finfer::SchedulerPolicy pol{.max_seqs_per_dp_rank = 4, .prefill_chunk_tokens = 64, .has_recurrent_state = true};
  finfer::LockstepScheduler sched(topo, pol, std::move(pools), std::move(caches));

  FINFER_CHECK(sched.submit(make_req(1, 1, 32, 4, {11, 12}), 0).ok());
  auto plan = sched.schedule_step(0);
  FINFER_CHECK(plan.has_value());
  FINFER_CHECK_EQ(plan->rank_orders.size(), 2u);
  FINFER_CHECK_EQ(plan->rank_orders[0].active_rows, 32u);
  FINFER_CHECK_EQ(plan->rank_orders[1].active_rows, 0u);
  FINFER_CHECK_EQ(plan->rank_orders[1].padded_rows, 1u);
  FINFER_CHECK_EQ(plan->rank_orders[1].seqs[0].valid, false);
  FINFER_CHECK_EQ(plan->rank_orders[0].program_id, plan->rank_orders[1].program_id);
}

FINFER_TEST(scheduler_abort_and_exceeds_pool_zero_leaks) {
  // Pinning Review Focus #2: abort mid-flight frees every page & slot; oversized prompt cleanly rejected
  finfer::ParallelConfig topo{};
  std::vector<std::unique_ptr<finfer::IStatePool>> pools;
  std::vector<std::unique_ptr<finfer::IPrefixCache>> caches;
  pools.push_back(std::make_unique<finfer::FixedArenaStatePool>(
      finfer::PoolBudget{.total_pages = 16, .total_slots = 4, .page_tokens = 16, .has_slots = true}));
  caches.push_back(std::make_unique<finfer::RadixPrefixCache>(16));
  finfer::SchedulerPolicy pol{.max_seqs_per_dp_rank = 4, .prefill_chunk_tokens = 32, .has_recurrent_state = true};
  finfer::LockstepScheduler sched(topo, pol, std::move(pools), std::move(caches));

  FINFER_CHECK_EQ(sched.submit(make_req(99, 9, 1000, 10, {}), 0).code, finfer::ErrorCode::ExceedsPool);
  FINFER_CHECK(sched.submit(make_req(1, 1, 32, 8, {11, 12}), 0).ok());
  auto step = sched.schedule_step(0);
  FINFER_CHECK(step.has_value());
  FINFER_CHECK(sched.rank_pool(0).stats().pages_used > 0u);

  sched.abort(1, 100);
  FINFER_CHECK_EQ(sched.rank_pool(0).stats().pages_used, 0u);
  FINFER_CHECK_EQ(sched.rank_pool(0).stats().slots_used, 0u);
  FINFER_CHECK(!sched.has_pending_work());
}

FINFER_TEST(scheduler_recurrent_history_boundary_checkpoint) {
  finfer::ParallelConfig topo{};
  std::vector<std::unique_ptr<finfer::IStatePool>> pools;
  std::vector<std::unique_ptr<finfer::IPrefixCache>> caches;
  pools.push_back(std::make_unique<finfer::FixedArenaStatePool>(
      finfer::PoolBudget{.total_pages = 64, .total_slots = 8, .page_tokens = 16, .has_slots = true}));
  caches.push_back(std::make_unique<finfer::RadixPrefixCache>(16));
  finfer::SchedulerPolicy pol{.max_seqs_per_dp_rank = 4, .prefill_chunk_tokens = 64, .has_recurrent_state = true};
  finfer::LockstepScheduler sched(topo, pol, std::move(pools), std::move(caches));

  // Turn 1: prompt=64, history_boundary=48 (3 full pages) -> prefill splits at 48, saves GDN checkpoint, then 16
  FINFER_CHECK(sched.submit(make_req(1, 10, 64, 1, {1, 2, 3, 4}, /*hist_boundary=*/48), 10).ok());
  auto p1 = sched.schedule_step(10);
  FINFER_CHECK(p1.has_value() && p1->rank_orders[0].active_rows == 48u);
  sched.on_step_complete({{0, p1->step_id, 10.0, {}}}, 20);
  auto p2 = sched.schedule_step(20);
  FINFER_CHECK(p2.has_value() && p2->rank_orders[0].active_rows == 16u);
  sched.on_step_complete({{0, p2->step_id, 10.0, {}}}, 30);
  auto d1 = sched.schedule_step(30);
  FINFER_CHECK(d1.has_value() && d1->mode == finfer::BatchMode::DecodeStep);
  sched.on_step_complete({{0, d1->step_id, 5.0, {{1, 1, true}}}}, 35);

  // Turn 2: prompt=80 sharing blocks {1,2,3} (48 tokens) -> hits 48-token GDN checkpoint!
  FINFER_CHECK(sched.submit(make_req(2, 10, 80, 1, {1, 2, 3, 9, 10}, /*hist_boundary=*/64), 40).ok());
  auto p3 = sched.schedule_step(40);
  FINFER_CHECK(p3.has_value());
  FINFER_CHECK_EQ(sched.metrics().prefix_hit_tokens, 48u);
  FINFER_CHECK_EQ(p3->rank_orders[0].active_rows, 16u);  // 48 -> 64 (history boundary)
}
