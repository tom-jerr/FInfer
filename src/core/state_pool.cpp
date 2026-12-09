#include "finfer/core/state_pool.hpp"

#include <algorithm>

namespace finfer {

FixedArenaStatePool::FixedArenaStatePool(PoolBudget budget)
    : budget_(budget),
      page_refs_(budget.total_pages, 0),
      page_ckpt_refs_(budget.total_pages, 0) {
  free_pages_.reserve(budget_.total_pages);
  for (uint32_t i = budget_.total_pages; i > 0; --i) free_pages_.push_back(i - 1);
  if (budget_.has_slots) {
    free_slots_.reserve(budget_.total_slots);
    for (uint32_t i = budget_.total_slots; i > 0; --i) free_slots_.push_back(i - 1);
  }
}

uint32_t FixedArenaStatePool::pages_for(uint32_t tokens) const {
  if (tokens == 0) return 0;
  return (tokens + budget_.page_tokens - 1) / budget_.page_tokens;
}

uint32_t FixedArenaStatePool::alloc_page() {
  uint32_t p = free_pages_.back();
  free_pages_.pop_back();
  page_refs_[p] = 1;
  ++pages_used_;
  return p;
}

uint32_t FixedArenaStatePool::alloc_slot() {
  uint32_t s = free_slots_.back();
  free_slots_.pop_back();
  ++slots_used_;
  return s;
}

void FixedArenaStatePool::inc_page(uint32_t p, bool by_checkpoint) {
  if (page_refs_[p]++ == 0) ++pages_used_;
  if (by_checkpoint && page_ckpt_refs_[p]++ == 0) ++pages_ckpt_held_;
}

void FixedArenaStatePool::dec_page(uint32_t p, bool by_checkpoint) {
  if (by_checkpoint && --page_ckpt_refs_[p] == 0) --pages_ckpt_held_;
  if (--page_refs_[p] == 0) {
    --pages_used_;
    free_pages_.push_back(p);
  }
}

void FixedArenaStatePool::free_slot(uint32_t s, bool by_checkpoint) {
  if (by_checkpoint) --slots_ckpt_held_;
  --slots_used_;
  free_slots_.push_back(s);
}

Result<LeaseResult> FixedArenaStatePool::lease(uint32_t worst_case_tokens) {
  if (budget_.page_tokens == 0) {
    return Status::Error(ErrorCode::InvalidArg, "page_tokens == 0");
  }
  const uint32_t needed_pages = std::max<uint32_t>(1, pages_for(worst_case_tokens));
  if (needed_pages > budget_.total_pages || (budget_.has_slots && budget_.total_slots == 0)) {
    return Status::Error(ErrorCode::ExceedsPool, "request exceeds pool capacity");
  }
  if (free_pages_.size() < needed_pages || (budget_.has_slots && free_slots_.empty())) {
    return Status::Error(ErrorCode::Busy, "insufficient free pages or slots");
  }

  LeaseRecord rec;
  rec.pages.reserve(needed_pages);
  for (uint32_t i = 0; i < needed_pages; ++i) rec.pages.push_back(alloc_page());

  std::vector<PoolAct> acts;
  if (budget_.has_slots) {
    uint32_t s = alloc_slot();
    rec.slot = s;
    acts.push_back({PoolActKind::ZeroSlot, 0, s, 0, budget_.bytes_per_slot});
  }

  const uint64_t id = next_lease_id_++;
  leases_.emplace(id, std::move(rec));
  return LeaseResult{LeaseHandle{id}, std::move(acts)};
}

Result<LeaseResult> FixedArenaStatePool::lease_from(CheckpointHandle ckpt, uint32_t worst_case_tokens) {
  auto it = checkpoints_.find(ckpt.id);
  if (it == checkpoints_.end()) {
    return Status::Error(ErrorCode::InvalidArg, "unknown checkpoint handle");
  }
  const auto& ck = it->second;
  const uint32_t whole_pages = ck.token_len / budget_.page_tokens;
  const uint32_t rem_tokens = ck.token_len % budget_.page_tokens;
  const uint32_t total_pages_needed =
      std::max<uint32_t>(1, pages_for(std::max(worst_case_tokens, ck.token_len)));
  if (total_pages_needed > budget_.total_pages || (budget_.has_slots && budget_.total_slots == 0)) {
    return Status::Error(ErrorCode::ExceedsPool, "request exceeds pool capacity");
  }
  const uint32_t new_pages_needed = total_pages_needed > whole_pages ? (total_pages_needed - whole_pages) : 0;
  if (free_pages_.size() < new_pages_needed || (budget_.has_slots && free_slots_.empty())) {
    return Status::Error(ErrorCode::Busy, "insufficient free pages or slots for lease_from");
  }

  LeaseRecord rec;
  rec.pages.reserve(total_pages_needed);
  for (uint32_t i = 0; i < whole_pages; ++i) {
    inc_page(ck.pages[i], /*by_checkpoint=*/false);
    rec.pages.push_back(ck.pages[i]);
  }
  std::vector<PoolAct> acts;
  for (uint32_t i = 0; i < new_pages_needed; ++i) {
    uint32_t p = alloc_page();
    rec.pages.push_back(p);
    if (i == 0 && rem_tokens > 0 && whole_pages < ck.pages.size()) {
      uint64_t copy_bytes =
          budget_.bytes_per_page > 0 ? (budget_.bytes_per_page * rem_tokens) / budget_.page_tokens : 0;
      acts.push_back({PoolActKind::CopyPartialPage, ck.pages[whole_pages], p, rem_tokens, copy_bytes});
    }
  }
  if (budget_.has_slots) {
    uint32_t s = alloc_slot();
    rec.slot = s;
    if (ck.slot.has_value()) {
      acts.push_back({PoolActKind::CopySlot, *ck.slot, s, 0, budget_.bytes_per_slot});
    } else {
      acts.push_back({PoolActKind::ZeroSlot, 0, s, 0, budget_.bytes_per_slot});
    }
  }

  const uint64_t id = next_lease_id_++;
  leases_.emplace(id, std::move(rec));
  return LeaseResult{LeaseHandle{id}, std::move(acts)};
}

Status FixedArenaStatePool::grow_lease(LeaseHandle lease, uint32_t target_tokens) {
  auto it = leases_.find(lease.id);
  if (it == leases_.end()) {
    return Status::Error(ErrorCode::InvalidArg, "unknown lease handle");
  }
  auto& rec = it->second;
  const uint32_t needed_pages = std::max<uint32_t>(1, pages_for(target_tokens));
  if (needed_pages <= rec.pages.size()) return Status::Ok();
  if (needed_pages > budget_.total_pages) {
    return Status::Error(ErrorCode::ExceedsPool, "target_tokens exceeds pool capacity");
  }
  const uint32_t add = needed_pages - static_cast<uint32_t>(rec.pages.size());
  if (free_pages_.size() < add) {
    return Status::Error(ErrorCode::Busy, "insufficient free pages to grow lease");
  }
  rec.pages.reserve(needed_pages);
  for (uint32_t i = 0; i < add; ++i) rec.pages.push_back(alloc_page());
  return Status::Ok();
}

Result<CheckpointResult> FixedArenaStatePool::checkpoint(LeaseHandle lease, uint32_t token_len) {
  auto it = leases_.find(lease.id);
  if (it == leases_.end()) {
    return Status::Error(ErrorCode::InvalidArg, "unknown lease handle");
  }
  const auto& rec = it->second;
  const uint32_t whole_pages = token_len / budget_.page_tokens;
  const uint32_t rem_tokens = token_len % budget_.page_tokens;
  const uint32_t req_pages = whole_pages + (rem_tokens > 0 ? 1u : 0u);
  if (req_pages > rec.pages.size()) {
    return Status::Error(ErrorCode::InvalidArg, "checkpoint token_len exceeds leased pages");
  }
  const uint32_t extra_pages = rem_tokens > 0 ? 1u : 0u;
  if (free_pages_.size() < extra_pages || (budget_.has_slots && free_slots_.empty())) {
    return Status::Error(ErrorCode::Busy, "insufficient free pages or slots for checkpoint");
  }

  CheckpointRecord ck;
  ck.token_len = token_len;
  ck.pages.reserve(req_pages);
  for (uint32_t i = 0; i < whole_pages; ++i) {
    inc_page(rec.pages[i], /*by_checkpoint=*/true);
    ck.pages.push_back(rec.pages[i]);
  }
  std::vector<PoolAct> acts;
  if (rem_tokens > 0) {
    uint32_t frozen = alloc_page();
    if (page_ckpt_refs_[frozen]++ == 0) ++pages_ckpt_held_;
    ck.pages.push_back(frozen);
    uint64_t copy_bytes =
        budget_.bytes_per_page > 0 ? (budget_.bytes_per_page * rem_tokens) / budget_.page_tokens : 0;
    acts.push_back({PoolActKind::CopyPartialPage, rec.pages[whole_pages], frozen, rem_tokens, copy_bytes});
  }
  if (budget_.has_slots && rec.slot.has_value()) {
    uint32_t s = alloc_slot();
    ++slots_ckpt_held_;
    ck.slot = s;
    acts.push_back({PoolActKind::CopySlot, *rec.slot, s, 0, budget_.bytes_per_slot});
  }

  const uint64_t id = next_ckpt_id_++;
  checkpoints_.emplace(id, std::move(ck));
  return CheckpointResult{CheckpointHandle{id}, std::move(acts)};
}

Result<CheckpointHandle> FixedArenaStatePool::retire(LeaseHandle lease, uint32_t final_token_len) {
  auto it = leases_.find(lease.id);
  if (it == leases_.end()) {
    return Status::Error(ErrorCode::InvalidArg, "unknown lease handle");
  }
  LeaseRecord rec = std::move(it->second);
  leases_.erase(it);

  const uint32_t keep_pages = std::min<uint32_t>(pages_for(final_token_len), static_cast<uint32_t>(rec.pages.size()));
  CheckpointRecord ck;
  ck.token_len = final_token_len;
  ck.pages.reserve(keep_pages);
  for (uint32_t i = 0; i < keep_pages; ++i) {
    uint32_t p = rec.pages[i];
    if (page_ckpt_refs_[p]++ == 0) ++pages_ckpt_held_;
    ck.pages.push_back(p);
  }
  for (uint32_t i = keep_pages; i < rec.pages.size(); ++i) {
    dec_page(rec.pages[i], /*by_checkpoint=*/false);
  }
  if (rec.slot.has_value()) {
    ck.slot = rec.slot;
    ++slots_ckpt_held_;
  }

  const uint64_t id = next_ckpt_id_++;
  checkpoints_.emplace(id, std::move(ck));
  return CheckpointHandle{id};
}

void FixedArenaStatePool::release_lease(LeaseHandle lease) {
  auto it = leases_.find(lease.id);
  if (it == leases_.end()) return;
  for (uint32_t p : it->second.pages) dec_page(p, /*by_checkpoint=*/false);
  if (it->second.slot.has_value()) free_slot(*it->second.slot, /*by_checkpoint=*/false);
  leases_.erase(it);
}

void FixedArenaStatePool::drop_checkpoint(CheckpointHandle ckpt) {
  auto it = checkpoints_.find(ckpt.id);
  if (it == checkpoints_.end()) return;
  for (uint32_t p : it->second.pages) dec_page(p, /*by_checkpoint=*/true);
  if (it->second.slot.has_value()) free_slot(*it->second.slot, /*by_checkpoint=*/true);
  checkpoints_.erase(it);
}

const std::vector<uint32_t>& FixedArenaStatePool::lease_pages(LeaseHandle lease) const {
  static const std::vector<uint32_t> empty;
  auto it = leases_.find(lease.id);
  return it == leases_.end() ? empty : it->second.pages;
}

std::optional<uint32_t> FixedArenaStatePool::lease_slot(LeaseHandle lease) const {
  auto it = leases_.find(lease.id);
  return it == leases_.end() ? std::nullopt : it->second.slot;
}

PoolStats FixedArenaStatePool::stats() const {
  return PoolStats{
      budget_.total_pages,
      pages_used_,
      pages_ckpt_held_,
      budget_.has_slots ? budget_.total_slots : 0u,
      slots_used_,
      slots_ckpt_held_,
  };
}

}  // namespace finfer
