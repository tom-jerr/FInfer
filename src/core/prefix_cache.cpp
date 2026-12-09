#include "finfer/core/prefix_cache.hpp"

#include <limits>

namespace finfer {

RadixPrefixCache::RadixPrefixCache(uint32_t page_tokens) : page_tokens_(page_tokens) {
  Node root;
  root.id = 0;
  nodes_.emplace(0, std::move(root));
}

PrefixHit RadixPrefixCache::peek(const std::vector<uint64_t>& block_hashes, uint32_t prompt_tokens) const {
  PrefixHit best;
  uint64_t cur = 0;
  auto inspect_node = [&](uint64_t nid) {
    const auto& node = nodes_.at(nid);
    for (const auto& [len, eid] : node.ckpt_by_len) {
      if (len > 0 && len < prompt_tokens && len > best.matched_tokens) {
        const auto& e = entries_.at(eid);
        best.checkpoint = e.ckpt;
        best.matched_tokens = len;
        best.entry_id = eid;
      }
    }
  };
  inspect_node(0);
  for (uint64_t h : block_hashes) {
    const auto& node = nodes_.at(cur);
    auto it = node.children.find(h);
    if (it == node.children.end()) break;
    cur = it->second;
    inspect_node(cur);
  }
  return best;
}

PrefixHit RadixPrefixCache::lookup(const std::vector<uint64_t>& block_hashes, uint32_t prompt_tokens,
                                   uint64_t now_us) {
  PrefixHit best;
  uint64_t cur = 0;
  std::vector<uint64_t> matched_entries;

  auto inspect_node = [&](uint64_t nid) {
    const auto& node = nodes_.at(nid);
    for (const auto& [len, eid] : node.ckpt_by_len) {
      if (len > 0 && len < prompt_tokens) {
        matched_entries.push_back(eid);
        if (len > best.matched_tokens) {
          const auto& e = entries_.at(eid);
          best.checkpoint = e.ckpt;
          best.matched_tokens = len;
          best.entry_id = eid;
        }
      }
    }
  };

  inspect_node(0);
  for (uint64_t h : block_hashes) {
    const auto& node = nodes_.at(cur);
    auto it = node.children.find(h);
    if (it == node.children.end()) break;
    cur = it->second;
    inspect_node(cur);
  }

  // Only refresh recency & hit_count when at least one token actually matched (Review Focus #1).
  if (best.matched_tokens > 0 && best.entry_id != 0) {
    for (uint64_t eid : matched_entries) {
      auto it = entries_.find(eid);
      if (it != entries_.end()) {
        it->second.last_hit_us = now_us;
        ++it->second.hit_count;
      }
    }
  }
  return best;
}

uint64_t RadixPrefixCache::insert(const std::vector<uint64_t>& block_hashes, uint32_t token_len,
                                  CheckpointHandle ckpt, const CacheInsertMeta& meta) {
  const uint32_t full_blocks = page_tokens_ > 0 ? (token_len / page_tokens_) : 0;
  const size_t depth = std::min<size_t>(block_hashes.size(), full_blocks);

  uint64_t cur = 0;
  for (size_t i = 0; i < depth; ++i) {
    uint64_t h = block_hashes[i];
    auto& node = nodes_.at(cur);
    auto it = node.children.find(h);
    if (it == node.children.end()) {
      uint64_t nid = next_node_id_++;
      Node child;
      child.id = nid;
      child.parent_id = cur;
      child.edge_hash = h;
      nodes_.emplace(nid, std::move(child));
      nodes_.at(cur).children.emplace(h, nid);
      cur = nid;
    } else {
      cur = it->second;
    }
  }

  if (meta.parent_entry_id.has_value()) {
    auto pit = entries_.find(*meta.parent_entry_id);
    if (pit != entries_.end()) {
      if (pit->second.session_id == meta.session_id && pit->second.hit_count <= 1 &&
          pit->second.sessions.size() <= 1) {
        pit->second.superseded = true;
      } else {
        pit->second.sessions.insert(meta.session_id);
      }
    }
  }

  auto& target_node = nodes_.at(cur);
  auto existing = target_node.ckpt_by_len.find(token_len);
  if (existing != target_node.ckpt_by_len.end()) {
    auto& e = entries_.at(existing->second);
    e.last_hit_us = meta.now_us;
    e.sessions.insert(meta.session_id);
    return e.id;
  }

  Entry e;
  e.id = next_entry_id_++;
  e.node_id = cur;
  e.token_len = token_len;
  e.ckpt = ckpt;
  e.session_id = meta.session_id;
  e.last_hit_us = meta.now_us;
  e.stateful = meta.stateful;
  e.sessions.insert(meta.session_id);
  const uint64_t eid = e.id;
  target_node.ckpt_by_len.emplace(token_len, eid);
  entries_.emplace(eid, std::move(e));
  return eid;
}

bool RadixPrefixCache::has_descendant_ckpt(uint64_t node_id) const {
  const auto& node = nodes_.at(node_id);
  for (const auto& [_, cid] : node.children) {
    const auto& child = nodes_.at(cid);
    if (!child.ckpt_by_len.empty() || has_descendant_ckpt(cid)) return true;
  }
  return false;
}

void RadixPrefixCache::prune_empty_nodes(uint64_t node_id) {
  while (node_id != 0) {
    auto it = nodes_.find(node_id);
    if (it == nodes_.end()) break;
    if (!it->second.children.empty() || !it->second.ckpt_by_len.empty()) break;
    uint64_t parent = it->second.parent_id;
    uint64_t edge = it->second.edge_hash;
    nodes_.erase(it);
    nodes_.at(parent).children.erase(edge);
    node_id = parent;
  }
}

std::optional<CheckpointHandle> RadixPrefixCache::evict_one() {
  if (entries_.empty()) return std::nullopt;

  // Sharing- and frequency-aware tiered eviction:
  //   Tier 0: superseded single-session stateful checkpoints (oldest LRU first)
  //   Tier 1: single-session, never-reused (hit_count == 0) leaves (oldest LRU first)
  //   Tier 2: remaining leaves by lowest (reuse_score, last_hit_us)
  //   Tier 3: internal nodes by lowest (reuse_score, last_hit_us)
  auto pick_best = [&](int tier_filter) -> std::optional<uint64_t> {
    std::optional<uint64_t> victim;
    uint64_t best_reuse = std::numeric_limits<uint64_t>::max();
    uint64_t best_ts = std::numeric_limits<uint64_t>::max();
    for (const auto& [eid, e] : entries_) {
      const bool is_superseded_single = e.stateful && e.superseded && e.sessions.size() <= 1;
      const bool is_leaf = !has_descendant_ckpt(e.node_id);
      const bool is_cold_leaf = is_leaf && e.sessions.size() <= 1 && e.hit_count == 0;
      if (tier_filter == 0 && !is_superseded_single) continue;
      if (tier_filter == 1 && !is_cold_leaf) continue;
      if (tier_filter == 2 && !is_leaf) continue;

      const uint64_t reuse = (tier_filter <= 1)
                                 ? 0u
                                 : (static_cast<uint64_t>(1u + e.hit_count) *
                                    std::max<uint64_t>(1u, e.sessions.size()));
      if (!victim.has_value() || reuse < best_reuse || (reuse == best_reuse && e.last_hit_us < best_ts)) {
        best_reuse = reuse;
        best_ts = e.last_hit_us;
        victim = eid;
      }
    }
    return victim;
  };

  auto victim = pick_best(0);
  if (!victim.has_value()) victim = pick_best(1);
  if (!victim.has_value()) victim = pick_best(2);
  if (!victim.has_value()) victim = pick_best(3);
  if (!victim.has_value()) return std::nullopt;

  Entry e = entries_.at(*victim);
  entries_.erase(*victim);
  auto& node = nodes_.at(e.node_id);
  node.ckpt_by_len.erase(e.token_len);
  prune_empty_nodes(e.node_id);
  return e.ckpt;
}

}  // namespace finfer
