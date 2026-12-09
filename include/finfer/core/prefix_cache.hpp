#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "finfer/core/state_pool.hpp"

namespace finfer {

struct PrefixHit {
  std::optional<CheckpointHandle> checkpoint;
  uint32_t matched_tokens = 0;
  uint64_t entry_id = 0;
};

struct CacheInsertMeta {
  uint64_t session_id = 0;
  uint64_t now_us = 0;
  bool stateful = false;
  std::optional<uint64_t> parent_entry_id = std::nullopt;
};

class IPrefixCache {
 public:
  virtual ~IPrefixCache() = default;
  virtual PrefixHit peek(const std::vector<uint64_t>& block_hashes, uint32_t prompt_tokens) const = 0;
  virtual PrefixHit lookup(const std::vector<uint64_t>& block_hashes, uint32_t prompt_tokens, uint64_t now_us) = 0;
  virtual uint64_t insert(const std::vector<uint64_t>& block_hashes, uint32_t token_len, CheckpointHandle ckpt,
                          const CacheInsertMeta& meta) = 0;
  virtual std::optional<CheckpointHandle> evict_one() = 0;
  virtual size_t size() const = 0;
};

class RadixPrefixCache final : public IPrefixCache {
 public:
  explicit RadixPrefixCache(uint32_t page_tokens);

  PrefixHit peek(const std::vector<uint64_t>& block_hashes, uint32_t prompt_tokens) const override;
  PrefixHit lookup(const std::vector<uint64_t>& block_hashes, uint32_t prompt_tokens, uint64_t now_us) override;
  uint64_t insert(const std::vector<uint64_t>& block_hashes, uint32_t token_len, CheckpointHandle ckpt,
                  const CacheInsertMeta& meta) override;
  std::optional<CheckpointHandle> evict_one() override;
  size_t size() const override { return entries_.size(); }

 private:
  struct Node {
    uint64_t id = 0;
    uint64_t parent_id = 0;
    uint64_t edge_hash = 0;
    std::map<uint64_t, uint64_t> children;   // edge_hash -> child node_id
    std::map<uint32_t, uint64_t> ckpt_by_len;  // token_len -> entry_id
  };

  struct Entry {
    uint64_t id = 0;
    uint64_t node_id = 0;
    uint32_t token_len = 0;
    CheckpointHandle ckpt;
    uint64_t session_id = 0;
    uint64_t last_hit_us = 0;
    uint32_t hit_count = 0;
    bool stateful = false;
    bool superseded = false;
    std::set<uint64_t> sessions;
  };

  bool has_descendant_ckpt(uint64_t node_id) const;
  void prune_empty_nodes(uint64_t node_id);

  uint32_t page_tokens_ = 16;
  uint64_t next_node_id_ = 1;
  uint64_t next_entry_id_ = 1;
  std::map<uint64_t, Node> nodes_;
  std::map<uint64_t, Entry> entries_;
};

}  // namespace finfer
