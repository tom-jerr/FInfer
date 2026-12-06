#include "test_util.hpp"
#include "finfer/core/prefix_cache.hpp"

FINFER_TEST(radix_cache_zero_miss_does_not_refresh_lru) {
  // Pinning Review Focus #1: 0-page miss must leave eviction order untouched
  finfer::RadixPrefixCache cache(/*page_tokens=*/16);
  cache.insert({101, 102}, 32, finfer::CheckpointHandle{1}, {.session_id = 1, .now_us = 10, .stateful = true});
  cache.insert({201, 202}, 32, finfer::CheckpointHandle{2}, {.session_id = 2, .now_us = 20, .stateful = true});
  auto miss = cache.lookup({999, 998}, 32, /*now_us=*/100);
  FINFER_CHECK_EQ(miss.matched_tokens, 0u);
  FINFER_CHECK(!miss.checkpoint.has_value());

  auto evicted = cache.evict_one();
  FINFER_CHECK(evicted.has_value());
  FINFER_CHECK_EQ(evicted->id, 1u);
}

FINFER_TEST(radix_cache_tiered_eviction_superseded_before_idle_session) {
  finfer::RadixPrefixCache cache(/*page_tokens=*/16);
  auto n1 = cache.insert({10, 20}, 32, finfer::CheckpointHandle{1},
                         {.session_id = 1, .now_us = 100, .stateful = true});
  cache.insert({30, 40}, 32, finfer::CheckpointHandle{2},
               {.session_id = 2, .now_us = 50, .stateful = true});
  cache.insert({10, 20, 25}, 48, finfer::CheckpointHandle{3},
               {.session_id = 1, .now_us = 200, .stateful = true, .parent_entry_id = n1});

  auto e1 = cache.evict_one();
  FINFER_CHECK(e1.has_value());
  FINFER_CHECK_EQ(e1->id, 1u);  // superseded turn evicted before idle session 2

  auto e2 = cache.evict_one();
  FINFER_CHECK(e2.has_value());
  FINFER_CHECK_EQ(e2->id, 2u);  // idle session 2 next

  // Edited history still hits remaining deepest checkpoint if prefix matches
  auto hit = cache.lookup({10, 20, 25, 99}, 64, 300);
  FINFER_CHECK_EQ(hit.matched_tokens, 48u);
  FINFER_CHECK(hit.checkpoint.has_value());
  FINFER_CHECK_EQ(hit.checkpoint->id, 3u);
}
