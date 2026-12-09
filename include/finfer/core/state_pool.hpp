#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include "finfer/core/types.hpp"

namespace finfer {

struct PoolBudget {
  uint32_t total_pages = 0;
  uint32_t total_slots = 0;
  uint32_t page_tokens = 16;
  uint64_t bytes_per_page = 0;  // optional byte size for SimBackend copy cost
  uint64_t bytes_per_slot = 0;  // optional byte size for SimBackend copy/zero cost
  bool has_slots = false;
};

struct LeaseHandle {
  uint64_t id = 0;
  bool operator==(const LeaseHandle&) const = default;
};

struct CheckpointHandle {
  uint64_t id = 0;
  bool operator==(const CheckpointHandle&) const = default;
};

struct LeaseResult {
  LeaseHandle lease;
  std::vector<PoolAct> acts;
};

struct CheckpointResult {
  CheckpointHandle checkpoint;
  std::vector<PoolAct> acts;
};

struct PoolStats {
  uint32_t pages_total = 0;
  uint32_t pages_used = 0;
  uint32_t pages_held_by_checkpoints = 0;
  uint32_t slots_total = 0;
  uint32_t slots_used = 0;
  uint32_t slots_held_by_checkpoints = 0;
};

class IStatePool {
 public:
  virtual ~IStatePool() = default;
  virtual const PoolBudget& budget() const = 0;
  virtual Result<LeaseResult> lease(uint32_t worst_case_tokens) = 0;
  virtual Result<LeaseResult> lease_from(CheckpointHandle ckpt, uint32_t worst_case_tokens) = 0;
  virtual Status grow_lease(LeaseHandle lease, uint32_t target_tokens) = 0;
  virtual Result<CheckpointResult> checkpoint(LeaseHandle lease, uint32_t token_len) = 0;
  virtual Result<CheckpointHandle> retire(LeaseHandle lease, uint32_t final_token_len) = 0;
  virtual void release_lease(LeaseHandle lease) = 0;
  virtual void drop_checkpoint(CheckpointHandle ckpt) = 0;
  virtual const std::vector<uint32_t>& lease_pages(LeaseHandle lease) const = 0;
  virtual std::optional<uint32_t> lease_slot(LeaseHandle lease) const = 0;
  virtual PoolStats stats() const = 0;
};

class FixedArenaStatePool final : public IStatePool {
 public:
  explicit FixedArenaStatePool(PoolBudget budget);

  const PoolBudget& budget() const override { return budget_; }
  Result<LeaseResult> lease(uint32_t worst_case_tokens) override;
  Result<LeaseResult> lease_from(CheckpointHandle ckpt, uint32_t worst_case_tokens) override;
  Status grow_lease(LeaseHandle lease, uint32_t target_tokens) override;
  Result<CheckpointResult> checkpoint(LeaseHandle lease, uint32_t token_len) override;
  Result<CheckpointHandle> retire(LeaseHandle lease, uint32_t final_token_len) override;
  void release_lease(LeaseHandle lease) override;
  void drop_checkpoint(CheckpointHandle ckpt) override;
  const std::vector<uint32_t>& lease_pages(LeaseHandle lease) const override;
  std::optional<uint32_t> lease_slot(LeaseHandle lease) const override;
  PoolStats stats() const override;

 private:
  struct LeaseRecord {
    std::vector<uint32_t> pages;
    std::optional<uint32_t> slot;
  };
  struct CheckpointRecord {
    uint32_t token_len = 0;
    std::vector<uint32_t> pages;
    std::optional<uint32_t> slot;
  };

  uint32_t pages_for(uint32_t tokens) const;
  uint32_t alloc_page();
  uint32_t alloc_slot();
  void inc_page(uint32_t p, bool by_checkpoint);
  void dec_page(uint32_t p, bool by_checkpoint);
  void free_slot(uint32_t s, bool by_checkpoint);

  PoolBudget budget_;
  std::vector<uint32_t> free_pages_;
  std::vector<uint32_t> free_slots_;
  std::vector<uint32_t> page_refs_;
  std::vector<uint32_t> page_ckpt_refs_;
  uint32_t pages_used_ = 0;
  uint32_t pages_ckpt_held_ = 0;
  uint32_t slots_used_ = 0;
  uint32_t slots_ckpt_held_ = 0;
  uint64_t next_lease_id_ = 1;
  uint64_t next_ckpt_id_ = 1;
  std::map<uint64_t, LeaseRecord> leases_;
  std::map<uint64_t, CheckpointRecord> checkpoints_;
};

}  // namespace finfer
