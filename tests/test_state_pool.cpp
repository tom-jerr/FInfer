#include <random>
#include <vector>

#include "test_util.hpp"
#include "finfer/core/state_pool.hpp"

FINFER_TEST(fixed_pool_lease_checkpoint_restore_and_refcounts) {
  finfer::FixedArenaStatePool pool({.total_pages = 8,
                                    .total_slots = 3,
                                    .page_tokens = 16,
                                    .bytes_per_page = 16384,
                                    .bytes_per_slot = 65536,
                                    .has_slots = true});
  auto r1 = pool.lease(40);  // ceil(40/16)=3 pages + 1 slot
  FINFER_CHECK(r1.ok());
  FINFER_CHECK_EQ(pool.stats().pages_used, 3u);
  FINFER_CHECK_EQ(pool.stats().slots_used, 1u);
  FINFER_CHECK_EQ(r1.value().acts.size(), 1u);

  auto ck = pool.checkpoint(r1.value().lease, 37);  // 2 full + 5 partial -> CopyPartialPage + CopySlot
  FINFER_CHECK(ck.ok());
  FINFER_CHECK_EQ(pool.stats().slots_used, 2u);
  FINFER_CHECK_EQ(pool.stats().slots_held_by_checkpoints, 1u);
  FINFER_CHECK_EQ(ck.value().acts.size(), 2u);

  auto r2 = pool.lease_from(ck.value().checkpoint, 48);  // shares 2 full pages + 1 new page + 1 slot
  FINFER_CHECK(r2.ok());
  FINFER_CHECK_EQ(pool.lease_pages(r2.value().lease)[0], pool.lease_pages(r1.value().lease)[0]);
  FINFER_CHECK_EQ(pool.lease_pages(r2.value().lease)[1], pool.lease_pages(r1.value().lease)[1]);
  FINFER_CHECK(pool.lease_pages(r2.value().lease)[2] != pool.lease_pages(r1.value().lease)[2]);

  pool.release_lease(r1.value().lease);
  pool.release_lease(r2.value().lease);
  pool.drop_checkpoint(ck.value().checkpoint);
  FINFER_CHECK_EQ(pool.stats().pages_used, 0u);
  FINFER_CHECK_EQ(pool.stats().pages_held_by_checkpoints, 0u);
  FINFER_CHECK_EQ(pool.stats().slots_used, 0u);
  FINFER_CHECK_EQ(pool.stats().slots_held_by_checkpoints, 0u);
}

FINFER_TEST(fixed_pool_exceeds_vs_busy_and_conservation_fuzz) {
  finfer::FixedArenaStatePool pool(
      {.total_pages = 4, .total_slots = 2, .page_tokens = 16, .has_slots = true});
  FINFER_CHECK_EQ(pool.lease(80).status().code, finfer::ErrorCode::ExceedsPool);
  auto a = pool.lease(32);
  auto b = pool.lease(32);
  FINFER_CHECK(a.ok() && b.ok());
  FINFER_CHECK_EQ(pool.lease(16).status().code, finfer::ErrorCode::Busy);
  pool.release_lease(a.value().lease);
  pool.release_lease(b.value().lease);

  // Pinning Review Focus #2: 500-op deterministic fuzz verifying zero leaks & conservation
  finfer::FixedArenaStatePool fpool(
      {.total_pages = 32, .total_slots = 8, .page_tokens = 16, .has_slots = true});
  std::mt19937 rng(42);
  std::vector<finfer::LeaseHandle> leases;
  std::vector<finfer::CheckpointHandle> ckpts;
  for (int i = 0; i < 500; ++i) {
    int op = static_cast<int>(rng() % 5);
    if (op == 0) {
      auto r = fpool.lease(16 + (rng() % 96));
      if (r.ok()) leases.push_back(r.value().lease);
    } else if (op == 1 && !leases.empty()) {
      size_t idx = rng() % leases.size();
      uint32_t max_tok = static_cast<uint32_t>(fpool.lease_pages(leases[idx]).size()) * 16;
      auto ck = fpool.checkpoint(leases[idx], 1 + (rng() % max_tok));
      if (ck.ok()) ckpts.push_back(ck.value().checkpoint);
    } else if (op == 2 && !ckpts.empty()) {
      size_t idx = rng() % ckpts.size();
      auto r = fpool.lease_from(ckpts[idx], 32 + (rng() % 64));
      if (r.ok()) leases.push_back(r.value().lease);
    } else if (op == 3 && !leases.empty()) {
      size_t idx = rng() % leases.size();
      if (rng() % 2 == 0) {
        auto ck = fpool.retire(leases[idx], 16);
        FINFER_CHECK(ck.ok());
        ckpts.push_back(ck.value());
      } else {
        fpool.release_lease(leases[idx]);
      }
      leases.erase(leases.begin() + static_cast<ptrdiff_t>(idx));
    } else if (op == 4 && !ckpts.empty()) {
      size_t idx = rng() % ckpts.size();
      fpool.drop_checkpoint(ckpts[idx]);
      ckpts.erase(ckpts.begin() + static_cast<ptrdiff_t>(idx));
    }
    FINFER_CHECK(fpool.stats().pages_used <= 32u);
    FINFER_CHECK(fpool.stats().slots_used <= 8u);
  }
  for (auto l : leases) fpool.release_lease(l);
  for (auto c : ckpts) fpool.drop_checkpoint(c);
  FINFER_CHECK_EQ(fpool.stats().pages_used, 0u);
  FINFER_CHECK_EQ(fpool.stats().slots_used, 0u);
  FINFER_CHECK_EQ(fpool.stats().pages_held_by_checkpoints, 0u);
  FINFER_CHECK_EQ(fpool.stats().slots_held_by_checkpoints, 0u);
}
