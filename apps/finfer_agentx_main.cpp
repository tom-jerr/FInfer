#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "finfer/core/json.hpp"
#include "finfer/models/qwen35_08b_cuda.hpp"

namespace {

using Clock = std::chrono::steady_clock;

constexpr int kPageSize = finfer::cuda::Qwen35CudaEngine::kPageSize;  // 64

uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

uint64_t extend_hash(uint64_t prev, uint64_t session_idx, uint64_t block_hash_id) {
  return splitmix64(prev ^ splitmix64((session_idx << 32) ^ block_hash_id));
}

struct AgentXReq {
  int req_idx = 0;
  int session_idx = 0;
  int in_tokens = 0;
  int out_tokens = 0;
  std::vector<int32_t> hash_ids;
  std::vector<uint64_t> prefix_hashes;  // rolling hash at each 64-tok block
  std::vector<int32_t> prompt_ids;
};

std::vector<int32_t> expand_prompt(int session_idx, const std::vector<int32_t>& hash_ids, int in_tokens) {
  std::vector<int32_t> toks;
  toks.reserve(static_cast<size_t>(in_tokens));
  for (int32_t h : hash_ids) {
    for (int k = 0; k < 64; ++k) {
      uint32_t seed = (static_cast<uint32_t>(session_idx) * 1000003u) ^
                      (static_cast<uint32_t>(h) * 2654435761u) ^
                      (static_cast<uint32_t>(k) * 40503u);
      toks.push_back(1000 + static_cast<int32_t>(seed % 50000u));
      if (static_cast<int>(toks.size()) == in_tokens) return toks;
    }
  }
  return toks;
}

std::vector<AgentXReq> load_workload(const std::string& path, int limit) {
  std::ifstream ifs(path);
  std::vector<AgentXReq> out;
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty()) continue;
    auto parsed = finfer::parse_json(line);
    if (!parsed.ok()) continue;
    const auto& obj = parsed.value();
    AgentXReq r;
    r.req_idx = static_cast<int>(obj["req_idx"].as_int());
    r.session_idx = static_cast<int>(obj["session_idx"].as_int());
    r.in_tokens = static_cast<int>(obj["in_tokens"].as_int());
    r.out_tokens = static_cast<int>(obj["out_tokens"].as_int());
    for (const auto& h : obj["hash_ids"].as_array()) {
      r.hash_ids.push_back(static_cast<int32_t>(h.as_int()));
    }
    uint64_t h = splitmix64(static_cast<uint64_t>(r.session_idx) + 17ull);
    r.prefix_hashes.reserve(r.hash_ids.size());
    for (int32_t bh : r.hash_ids) {
      h = extend_hash(h, static_cast<uint64_t>(r.session_idx), static_cast<uint64_t>(static_cast<uint32_t>(bh)));
      r.prefix_hashes.push_back(h);
    }
    r.prompt_ids = expand_prompt(r.session_idx, r.hash_ids, r.in_tokens);
    out.push_back(std::move(r));
    if (limit > 0 && static_cast<int>(out.size()) >= limit) break;
  }
  return out;
}

// ============================================================================
// Unified Hybrid Prefix Pool: Refcounted Paged KV (page_size=64) + GPU GDN Checkpoint Pool
// ============================================================================
class HybridPrefixPool {
 public:
  struct PageMeta {
    int refcount = 0;
    bool cached = false;
    uint64_t key = 0;
    uint64_t lru_tick = 0;
  };
  struct CkptMeta {
    bool valid = false;
    uint64_t key = 0;
    int prefix_pages = 0;
    uint64_t lru_tick = 0;
  };

  HybridPrefixPool(int num_pages, int num_ckpts)
      : pages_(static_cast<size_t>(num_pages)), ckpts_(static_cast<size_t>(num_ckpts)) {
    free_pages_.reserve(static_cast<size_t>(num_pages));
    for (int i = num_pages - 1; i >= 0; --i) free_pages_.push_back(i);
    free_ckpts_.reserve(static_cast<size_t>(num_ckpts));
    for (int i = num_ckpts - 1; i >= 0; --i) free_ckpts_.push_back(i);
  }

  int free_or_evictable_pages() const {
    int cnt = static_cast<int>(free_pages_.size());
    for (const auto& p : pages_) {
      if (p.cached && p.refcount == 0) ++cnt;
    }
    return cnt;
  }

  // Finds longest prefix where BOTH all KV pages [0..p-1] AND a GPU GDN checkpoint at p-1 exist!
  std::pair<int, int> match_prefix(const std::vector<uint64_t>& phashes, int max_blocks) {
    int best_pages = 0;
    int best_ckpt = -1;
    const int n = std::min<int>(static_cast<int>(phashes.size()), max_blocks);
    for (int i = 0; i < n; ++i) {
      auto kv_it = kv_map_.find(phashes[i]);
      if (kv_it == kv_map_.end()) break;  // KV chain broken -> cannot match further
      auto ck_it = ckpt_map_.find(phashes[i]);
      if (ck_it != ckpt_map_.end()) {
        best_pages = i + 1;
        best_ckpt = ck_it->second;
      }
    }
    return {best_pages, best_ckpt};
  }

  // Pins prefix pages [0..num_pages-1] and touches LRU on pages + checkpoint.
  std::vector<int32_t> pin_prefix(const std::vector<uint64_t>& phashes, int num_pages, int ckpt_id) {
    ++tick_;
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(num_pages));
    for (int i = 0; i < num_pages; ++i) {
      int pid = kv_map_.at(phashes[i]);
      pages_[pid].refcount++;
      pages_[pid].lru_tick = tick_;
      out.push_back(pid);
    }
    if (ckpt_id >= 0) ckpts_[ckpt_id].lru_tick = tick_;
    return out;
  }

  // Allocates a fresh private physical page (pinned with refcount=1), evicting LRU cached page if needed.
  int32_t alloc_page() {
    ++tick_;
    if (!free_pages_.empty()) {
      int p = free_pages_.back();
      free_pages_.pop_back();
      pages_[p] = PageMeta{.refcount = 1, .cached = false, .key = 0, .lru_tick = tick_};
      return p;
    }
    // Evict LRU cached page with refcount == 0
    int victim = -1;
    uint64_t best_tick = std::numeric_limits<uint64_t>::max();
    for (int i = 0; i < static_cast<int>(pages_.size()); ++i) {
      if (pages_[i].cached && pages_[i].refcount == 0 && pages_[i].lru_tick < best_tick) {
        best_tick = pages_[i].lru_tick;
        victim = i;
      }
    }
    if (victim < 0) return -1;
    kv_map_.erase(pages_[victim].key);
    // Also drop any GDN checkpoint keyed directly on this evicted block
    auto ck_it = ckpt_map_.find(pages_[victim].key);
    if (ck_it != ckpt_map_.end()) {
      int cid = ck_it->second;
      ckpts_[cid].valid = false;
      ckpt_map_.erase(ck_it);
      free_ckpts_.push_back(cid);
    }
    pages_[victim] = PageMeta{.refcount = 1, .cached = false, .key = 0, .lru_tick = tick_};
    return victim;
  }

  // Registers a completed full 64-token page in the KV radix cache (deduplicating if already cached).
  void register_kv_page(int32_t& phys_page, uint64_t key) {
    ++tick_;
    auto it = kv_map_.find(key);
    if (it != kv_map_.end()) {
      if (it->second == phys_page) {
        pages_[phys_page].lru_tick = tick_;
        return;
      }
      // Duplicate block computed concurrently -> release ours and point to canonical cached page!
      release_page(phys_page);
      phys_page = it->second;
      pages_[phys_page].refcount++;
      pages_[phys_page].lru_tick = tick_;
      return;
    }
    pages_[phys_page].cached = true;
    pages_[phys_page].key = key;
    pages_[phys_page].lru_tick = tick_;
    kv_map_[key] = phys_page;
  }

  // Allocates or reuses a GPU GDN checkpoint slot for `key` (returns -1 if already cached and no copy needed).
  int alloc_ckpt_slot(uint64_t key, int prefix_pages) {
    if (ckpts_.empty()) return -1;
    ++tick_;
    auto it = ckpt_map_.find(key);
    if (it != ckpt_map_.end()) {
      ckpts_[it->second].lru_tick = tick_;
      return -1;  // already cached!
    }
    int cid = -1;
    if (!free_ckpts_.empty()) {
      cid = free_ckpts_.back();
      free_ckpts_.pop_back();
    } else {
      uint64_t best_tick = std::numeric_limits<uint64_t>::max();
      for (int i = 0; i < static_cast<int>(ckpts_.size()); ++i) {
        if (ckpts_[i].valid && ckpts_[i].lru_tick < best_tick) {
          best_tick = ckpts_[i].lru_tick;
          cid = i;
        }
      }
      if (cid >= 0) ckpt_map_.erase(ckpts_[cid].key);
    }
    if (cid >= 0) {
      ckpts_[cid] = CkptMeta{.valid = true, .key = key, .prefix_pages = prefix_pages, .lru_tick = tick_};
      ckpt_map_[key] = cid;
    }
    return cid;
  }

  void release_page(int32_t pid) {
    if (pid < 0) return;
    auto& m = pages_[pid];
    if (m.refcount > 0) --m.refcount;
    if (m.refcount == 0 && !m.cached) {
      free_pages_.push_back(pid);
    }
  }

 private:
  uint64_t tick_ = 0;
  std::vector<PageMeta> pages_;
  std::vector<int32_t> free_pages_;
  std::unordered_map<uint64_t, int32_t> kv_map_;
  std::vector<CkptMeta> ckpts_;
  std::vector<int> free_ckpts_;
  std::unordered_map<uint64_t, int> ckpt_map_;
};

double top20_kl(const std::vector<int32_t>& r_ids, const std::vector<float>& r_lp,
                const std::vector<int32_t>& c_ids, const std::vector<float>& c_lp) {
  double kl = 0.0, p_sum = 0.0, q_sum = 0.0;
  float q_floor = c_lp.empty() ? -20.0f : c_lp.back();
  for (size_t i = 0; i < r_ids.size(); ++i) {
    double p = std::exp(static_cast<double>(r_lp[i]));
    p_sum += p;
    float q_lp = q_floor;
    for (size_t j = 0; j < c_ids.size(); ++j) {
      if (c_ids[j] == r_ids[i]) { q_lp = c_lp[j]; break; }
    }
    q_sum += std::exp(static_cast<double>(q_lp));
    kl += p * (static_cast<double>(r_lp[i]) - static_cast<double>(q_lp));
  }
  double p_rem = std::max(1e-12, 1.0 - p_sum);
  double q_rem = std::max(1e-12, 1.0 - q_sum);
  kl += p_rem * std::log(p_rem / q_rem);
  return std::max(0.0, kl);
}

int run_verify_prefix(finfer::cuda::Qwen35CudaEngine& eng) {
  std::cout << "=== VERIFY PAGED KV + HYBRID GDN PREFIX CHECKPOINT EXACTNESS (L=1024 -> 512+512) ===\n";
  std::vector<int32_t> hids(16);
  std::iota(hids.begin(), hids.end(), 100);
  auto prompt = expand_prompt(0, hids, 1024);

  // Path A: Full 2-chunk prefill on slot 0 (pages 0..16) + 16 decode steps
  std::vector<int32_t> pages_a(17);
  std::iota(pages_a.begin(), pages_a.end(), 0);
  eng.reset_slot(0);
  eng.set_page_table(0, pages_a);
  std::vector<int32_t> c0(prompt.begin(), prompt.begin() + 512);
  std::vector<int32_t> c1(prompt.begin() + 512, prompt.end());
  if (auto s = eng.prefill(0, c0, 0, false); !s.ok()) { std::cerr << s.message << "\n"; return 1; }
  eng.save_gdn_checkpoint(0, 0);
  if (auto s = eng.prefill(0, c1, 512, true); !s.ok()) { std::cerr << s.message << "\n"; return 1; }

  std::vector<finfer::cuda::TopLogprobs> ref_tops;
  std::vector<int32_t> ref_toks;
  int pos = 1024;
  for (int s = 0; s < 16; ++s) {
    auto top = eng.read_top_logprobs(0).value();
    ref_tops.push_back(top);
    ref_toks.push_back(top.next_token);
    if (s + 1 < 16) {
      eng.decode_batch({0}, {top.next_token}, {pos++});
    }
  }

  // Path B: Slot 1 shares KV pages [0..7] (512 tokens) + restores GDN checkpoint 0 + prefills ONLY c1 [512..1024)!
  std::vector<int32_t> pages_b(17);
  for (int i = 0; i < 8; ++i) pages_b[i] = i;
  for (int i = 8; i < 17; ++i) pages_b[i] = 40 + i;
  eng.reset_slot(1);
  eng.restore_gdn_checkpoint(1, 0);
  eng.set_page_table(1, pages_b);
  if (auto s = eng.prefill(1, c1, 512, true); !s.ok()) { std::cerr << s.message << "\n"; return 1; }

  double sum_kl = 0.0;
  int matches = 0;
  pos = 1024;
  for (int s = 0; s < 16; ++s) {
    auto top = eng.read_top_logprobs(0).value();
    double kl = top20_kl(ref_tops[s].top_ids, ref_tops[s].top_logprobs, top.top_ids, top.top_logprobs);
    sum_kl += kl;
    if (top.next_token == ref_toks[s]) ++matches;
    if (s + 1 < 16) {
      eng.decode_batch({1}, {ref_toks[s]}, {pos++});
    }
  }
  double mean_kl = sum_kl / 16.0;
  bool ok = (matches == 16 && mean_kl < 1e-4);
  std::cout << std::scientific << std::setprecision(2)
            << "prefix_verify  exact_tokens=" << matches << "/16 · mean_KL=" << mean_kl
            << " -> " << (ok ? "PASS" : "FAIL") << "\n";
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::string weights = "/home/lzy/models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors";
  std::string workload_path = "/home/lzy/FInfer/workloads/agentx_128_ctx32k.jsonl";
  std::string sched = "prefix_locality";  // "fcfs" or "prefix_locality"
  int max_seqs = 24;
  int max_ctx = 32768;
  int num_kv_pages = 2600;   // 166,400 unique tokens = 1.95 GiB
  int num_gdn_ckpts = 64;    // 64 GPU GDN+conv checkpoints = 1.16 GiB
  int chunk_size = 1024;
  int ckpt_stride = 512;     // 0 = req_end only; 512 = every 512-tok chunk + req_end
  int decode_burst = 3;      // run K decode steps per prefill chunk once batch is warm (low TPOT)
  int limit = 128;
  bool enable_prefix_cache = true;
  bool verify_prefix = false;
  bool bench_long = false;
  int gpu = 0;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--weights" && i + 1 < argc) weights = argv[++i];
    else if (a == "--workload" && i + 1 < argc) workload_path = argv[++i];
    else if (a == "--sched" && i + 1 < argc) sched = argv[++i];
    else if (a == "--max-seqs" && i + 1 < argc) max_seqs = std::stoi(argv[++i]);
    else if (a == "--max-ctx" && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
    else if (a == "--kv-pages" && i + 1 < argc) num_kv_pages = std::stoi(argv[++i]);
    else if (a == "--gdn-ckpts" && i + 1 < argc) num_gdn_ckpts = std::stoi(argv[++i]);
    else if (a == "--chunk" && i + 1 < argc) chunk_size = std::stoi(argv[++i]);
    else if (a == "--ckpt-stride" && i + 1 < argc) ckpt_stride = std::stoi(argv[++i]);
    else if (a == "--decode-burst" && i + 1 < argc) decode_burst = std::stoi(argv[++i]);
    else if (a == "--limit" && i + 1 < argc) limit = std::stoi(argv[++i]);
    else if (a == "--no-prefix-cache") enable_prefix_cache = false;
    else if (a == "--verify-prefix") verify_prefix = true;
    else if (a == "--bench-long") bench_long = true;
    else if (a == "--gpu" && i + 1 < argc) gpu = std::stoi(argv[++i]);
  }

  auto t_load0 = Clock::now();
  finfer::cuda::PagedKvConfig pcfg{
      .num_kv_pages = num_kv_pages,
      .num_gdn_ckpts = enable_prefix_cache ? num_gdn_ckpts : 0,
      .max_chunk = chunk_size,
  };
  auto eng_res = finfer::cuda::Qwen35CudaEngine::load(
      weights, gpu, max_seqs, max_ctx, finfer::cuda::Qwen35KernelConfig::optimized(), pcfg);
  if (!eng_res.ok()) {
    std::cerr << "Engine load failed: " << eng_res.status().message << "\n";
    return 1;
  }
  auto& eng = *eng_res.value();
  double load_s = std::chrono::duration<double>(Clock::now() - t_load0).count();
  std::cout << std::fixed << std::setprecision(2)
            << "FInfer loaded in " << load_s << "s (paged_kv=" << num_kv_pages
            << " pages, gdn_ckpts=" << pcfg.num_gdn_ckpts << ", max_seqs=" << max_seqs
            << ", chunk=" << chunk_size << ", sched=" << sched << ")\n";

  if (verify_prefix) {
    return run_verify_prefix(eng);
  }
  if (bench_long) {
    // Quick micro-bench of paged long-context decode (ctx=20480, shared vs private pages) & suffix prefill!
    std::vector<int32_t> shared_pt(330);
    std::iota(shared_pt.begin(), shared_pt.end(), 0);
    for (int s = 0; s < max_seqs; ++s) {
      eng.reset_slot(s);
      eng.set_page_table(s, shared_pt);
    }
    std::vector<int32_t> chunk512(512, 1234);
    auto t0 = Clock::now();
    eng.prefill(0, chunk512, 20000, true);
    double pf_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    t0 = Clock::now();
    for (int r = 0; r < 5; ++r) eng.prefill(0, chunk512, 20000, true);
    double pf_avg = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / 5.0;
    std::cout << "paged_prefill(T=512 @ start_pos=20000): " << pf_avg << " ms (first=" << pf_ms << " ms)\n";
    if (chunk_size >= 1024) {
      std::vector<int32_t> chunk1024(1024, 1234);
      eng.prefill(0, chunk1024, 20000, true);
      t0 = Clock::now();
      for (int r = 0; r < 5; ++r) eng.prefill(0, chunk1024, 20000, true);
      double pf1k = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / 5.0;
      std::cout << "paged_prefill(T=1024 @ start_pos=20000): " << pf1k << " ms (" << (1024000.0 / pf1k) << " tok/s)\n";
    }
    for (int B : {1, 4, 8, 16, 24}) {
      if (B > max_seqs) continue;
      std::vector<int> sl(B), ps(B, 20480);
      std::vector<int32_t> tk(B, 1234);
      std::iota(sl.begin(), sl.end(), 0);
      eng.decode_batch(sl, tk, ps);  // warmup/capture
      t0 = Clock::now();
      for (int r = 0; r < 20; ++r) eng.decode_batch(sl, tk, ps);
      double dec_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / 20.0;
      std::cout << "paged_decode(B=" << B << ", ctx=20480, shared_prefix): " << dec_ms
                << " ms/step (" << (1000.0 * B / dec_ms) << " tok/s)\n";
    }
    return 0;
  }

  auto reqs = load_workload(workload_path, limit);
  if (reqs.empty()) {
    std::cerr << "No requests loaded from " << workload_path << "\n";
    return 1;
  }

  // Warmup CUDA runtime (1 tiny dummy prefill+decode on slot 0, reset afterward)
  eng.reset_slot(0);
  eng.set_page_table(0, {0});
  eng.prefill(0, {11, 22, 33, 44, 55}, 0, true);
  eng.decode_batch({0}, {66}, {5});
  eng.reset_slot(0);

  HybridPrefixPool pool(num_kv_pages, enable_prefix_cache ? num_gdn_ckpts : 0);

  struct ActiveSlot {
    bool active = false;
    int req_i = -1;
    int prefill_pos = 0;
    int cached_tokens = 0;
    int generated = 0;
    int32_t last_token = 0;
    std::vector<int32_t> pages;
    Clock::time_point first_tok_t;
    std::vector<int32_t> sample_out;
  };
  std::vector<ActiveSlot> slots(static_cast<size_t>(max_seqs));
  std::vector<bool> admitted(reqs.size(), false);
  int remaining_wait = static_cast<int>(reqs.size());

  std::vector<double> ttfts_ms(reqs.size(), 0.0);
  std::vector<double> tpots_ms;
  uint64_t total_in = 0, total_out = 0, total_cached = 0;
  for (const auto& r : reqs) total_in += static_cast<uint64_t>(r.in_tokens);

  auto t_start = Clock::now();
  int steps = 0;
  int finished = 0;
  int admissions = 0;

  // Helper: pick next waiting request to admit (100% online: blind to out_tokens!)
  auto pick_next_waiting = [&]() -> int {
    int first_waiting = -1;
    int best_idx = -1;
    int best_hit = -1;
    for (int i = 0; i < static_cast<int>(reqs.size()); ++i) {
      if (admitted[i]) continue;
      if (first_waiting < 0) first_waiting = i;
      if (sched == "fcfs" || !enable_prefix_cache) return i;
      // Starvation guard: if earliest waiting request is lagging > 24 admissions behind, admit it
      if (i == first_waiting && admissions - i > 24) return i;
      int max_b = static_cast<int>(reqs[i].hash_ids.size());
      auto [hit_p, ck] = pool.match_prefix(reqs[i].prefix_hashes, max_b);
      if (hit_p > best_hit) {
        best_hit = hit_p;
        best_idx = i;
      }
    }
    return (best_idx >= 0) ? best_idx : first_waiting;
  };

  while (finished < static_cast<int>(reqs.size())) {
    // Check if any slot is currently still prefilling!
    // CRITICAL ENGINE OPTIMIZATION: Only admit a new request when NO slot is in-flight prefilling!
    // On a single GPU, admitting 8 turns of the same session simultaneously BEFORE turn 0 caches its 20k prefix
    // causes 8x redundant prefill; serializing admission lets turn 1..N immediately hit 95%+ of turn 0's prefix!
    bool has_prefilling = false;
    for (int s = 0; s < max_seqs; ++s) {
      if (slots[s].active && slots[s].prefill_pos < reqs[slots[s].req_i].in_tokens) {
        has_prefilling = true;
        break;
      }
    }

    // 1. Admit 1 waiting request into a free slot when no prefill is in-flight
    if (!has_prefilling && remaining_wait > 0) {
      for (int s = 0; s < max_seqs; ++s) {
        if (slots[s].active) continue;
        int ri = pick_next_waiting();
        if (ri < 0) break;
        const auto& r = reqs[ri];
        int total_prompt_pages = (r.in_tokens + kPageSize - 1) / kPageSize;
        int hit_pages = 0, ckpt_id = -1;
        if (enable_prefix_cache) {
          int max_match = std::max(0, total_prompt_pages - 1);
          auto [hp, ck] = pool.match_prefix(r.prefix_hashes, max_match);
          hit_pages = hp;
          ckpt_id = ck;
        }
        int needed_new_pages = (total_prompt_pages - hit_pages) + 16;
        if (pool.free_or_evictable_pages() < needed_new_pages) {
          break;  // wait until running requests free pages
        }

        admitted[ri] = true;
        --remaining_wait;
        ++admissions;
        auto& st = slots[s];
        st = ActiveSlot{};
        st.active = true;
        st.req_i = ri;
        st.cached_tokens = hit_pages * kPageSize;
        st.prefill_pos = st.cached_tokens;
        total_cached += static_cast<uint64_t>(st.cached_tokens);

        if (hit_pages > 0 && ckpt_id >= 0) {
          st.pages = pool.pin_prefix(r.prefix_hashes, hit_pages, ckpt_id);
          eng.restore_gdn_checkpoint(s, ckpt_id);
        } else {
          eng.reset_slot_async(s);
        }
        st.pages.reserve(static_cast<size_t>(total_prompt_pages + 32));
        for (int p = hit_pages; p < total_prompt_pages; ++p) {
          st.pages.push_back(pool.alloc_page());
        }
        eng.set_page_table(s, st.pages);
        break;  // 1 in-flight prefill at a time so next admission hits this request's cached prefix!
      }
    }

    // 2. Run 1 prefill chunk (pick slot with smallest remaining uncached prompt for lowest TTFT)
    int pf_slot = -1;
    int pf_rem_min = std::numeric_limits<int>::max();
    for (int s = 0; s < max_seqs; ++s) {
      if (!slots[s].active) continue;
      int rem = reqs[slots[s].req_i].in_tokens - slots[s].prefill_pos;
      if (rem > 0 && rem < pf_rem_min) {
        pf_rem_min = rem;
        pf_slot = s;
      }
    }
    if (pf_slot >= 0) {
      auto& st = slots[pf_slot];
      const auto& r = reqs[st.req_i];
      int rem = r.in_tokens - st.prefill_pos;
      // Adaptive chunk size: 512 when many decoding requests are active (protects TPOT), 1024 when filling batch!
      int active_dec_now = 0;
      for (int s = 0; s < max_seqs; ++s) {
        if (slots[s].active && slots[s].prefill_pos >= reqs[slots[s].req_i].in_tokens) ++active_dec_now;
      }
      int eff_chunk = (active_dec_now >= 8 && chunk_size > 512) ? 512 : chunk_size;
      int take = std::min(eff_chunk, rem);
      // Align chunk end to 64-token page boundary if not the final chunk
      if (take < rem && ((st.prefill_pos + take) % kPageSize) != 0) {
        take -= ((st.prefill_pos + take) % kPageSize);
        if (take <= 0) take = std::min(chunk_size, rem);
      }
      bool is_last = (st.prefill_pos + take == r.in_tokens);
      std::vector<int32_t> chunk_toks(r.prompt_ids.begin() + st.prefill_pos,
                                      r.prompt_ids.begin() + st.prefill_pos + take);
      auto pst = eng.prefill(pf_slot, chunk_toks, st.prefill_pos, /*compute_logits=*/is_last);
      if (!pst.ok()) {
        std::cerr << "Prefill error: " << pst.message << "\n";
        return 1;
      }
      int prev_pages = st.prefill_pos / kPageSize;
      st.prefill_pos += take;
      int now_pages = st.prefill_pos / kPageSize;

      // Register newly completed 64-token KV pages in Radix Cache & save GDN checkpoint!
      if (enable_prefix_cache) {
        bool page_changed = false;
        for (int p = prev_pages; p < now_pages && p < static_cast<int>(r.prefix_hashes.size()); ++p) {
          int32_t before = st.pages[p];
          pool.register_kv_page(st.pages[p], r.prefix_hashes[p]);
          if (st.pages[p] != before) page_changed = true;
        }
        if (page_changed) eng.set_page_table(pf_slot, st.pages);

        bool should_ckpt = is_last || (ckpt_stride > 0 && (st.prefill_pos % ckpt_stride == 0));
        if (should_ckpt && now_pages > 0 && now_pages <= static_cast<int>(r.prefix_hashes.size())) {
          int cid = pool.alloc_ckpt_slot(r.prefix_hashes[now_pages - 1], now_pages);
          if (cid >= 0) eng.save_gdn_checkpoint(pf_slot, cid);
        }
      }

      if (is_last) {
        auto ids = eng.read_argmax_batch(1).value();
        st.last_token = ids[0];
        st.generated = 1;
        st.first_tok_t = Clock::now();
        if (st.req_i < 5) st.sample_out.push_back(st.last_token);
        ttfts_ms[st.req_i] = std::chrono::duration<double, std::milli>(st.first_tok_t - t_start).count();
        if (st.generated >= r.out_tokens) {
          total_out += static_cast<uint64_t>(st.generated);
          for (int32_t p : st.pages) pool.release_page(p);
          st.active = false;
          ++finished;
        }
      }
      ++steps;
    }

    // 3. Batched CUDA-Graphed Decode:
    // Engine optimization: While active_decoding < max_seqs/2 and a prefill is filling the batch, run 1 decode step
    // (or skip decode when active_decoding==0); once batch is warm, run `decode_burst` steps per prefill chunk!
    int active_decoding = 0;
    for (int s = 0; s < max_seqs; ++s) {
      if (slots[s].active && slots[s].prefill_pos >= reqs[slots[s].req_i].in_tokens) ++active_decoding;
    }
    int n_dec_iters = (pf_slot >= 0 && active_decoding >= max_seqs / 2) ? std::max(1, decode_burst) : 1;
    // If we have free slots AND active_decoding < max_seqs/2 AND pf_slot is a warm suffix (small rem), finish prefill first!
    if (pf_slot >= 0 && active_decoding < 4 && remaining_wait > 0) n_dec_iters = 0;
    for (int d_iter = 0; d_iter < n_dec_iters; ++d_iter) {
      std::vector<int> dec_slots;
      std::vector<int32_t> dec_toks;
      std::vector<int> dec_pos;
      dec_slots.reserve(static_cast<size_t>(max_seqs));
      dec_toks.reserve(static_cast<size_t>(max_seqs));
      dec_pos.reserve(static_cast<size_t>(max_seqs));

      for (int s = 0; s < max_seqs; ++s) {
        auto& st = slots[s];
        if (!st.active) continue;
        const auto& r = reqs[st.req_i];
        if (st.prefill_pos < r.in_tokens) continue;  // still prefilling
        int cur_pos = r.in_tokens + st.generated - 1;
        int need_page = cur_pos / kPageSize;
        while (static_cast<int>(st.pages.size()) <= need_page) {
          int32_t np = pool.alloc_page();
          if (np < 0) {
            std::cerr << "OOM: KV page pool exhausted during decode!\n";
            return 1;
          }
          st.pages.push_back(np);
          eng.set_page_entry(s, static_cast<int>(st.pages.size()) - 1, np);
        }
        dec_slots.push_back(s);
        dec_toks.push_back(st.last_token);
        dec_pos.push_back(cur_pos);
      }

      if (dec_slots.empty()) break;
      auto dst = eng.decode_batch(dec_slots, dec_toks, dec_pos);
      if (!dst.ok()) {
        std::cerr << "Decode error: " << dst.message << "\n";
        return 1;
      }
      auto next_ids = eng.read_argmax_batch(static_cast<int>(dec_slots.size())).value();
      auto now = Clock::now();
      for (size_t i = 0; i < dec_slots.size(); ++i) {
        auto& st = slots[dec_slots[i]];
        const auto& r = reqs[st.req_i];
        st.last_token = next_ids[i];
        st.generated++;
        if (st.req_i < 5 && st.sample_out.size() < 16) st.sample_out.push_back(st.last_token);
        if (st.generated >= r.out_tokens) {
          total_out += static_cast<uint64_t>(st.generated);
          if (st.generated > 1) {
            double gen_ms = std::chrono::duration<double, std::milli>(now - st.first_tok_t).count();
            tpots_ms.push_back(gen_ms / static_cast<double>(st.generated - 1));
          }
          for (int32_t p : st.pages) pool.release_page(p);
          st.active = false;
          ++finished;
          if (finished % 32 == 0 || finished == static_cast<int>(reqs.size())) {
            double el = std::chrono::duration<double>(now - t_start).count();
            std::cout << "  progress: " << finished << "/" << reqs.size() << " finished ("
                      << std::fixed << std::setprecision(2) << el << "s, steps=" << steps << ")\n";
          }
        }
      }
      ++steps;
    }
  }

  eng.cuda().synchronize();
  double wall_s = std::chrono::duration<double>(Clock::now() - t_start).count();

  std::sort(ttfts_ms.begin(), ttfts_ms.end());
  std::sort(tpots_ms.begin(), tpots_ms.end());
  auto mean_of = [](const std::vector<double>& v) {
    return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
  };

  finfer::JsonValue::Object root;
  root["engine"] = "finfer-agentx-cpp-cuda";
  root["sched"] = sched;
  root["prefix_cache"] = enable_prefix_cache;
  root["ckpt_stride"] = ckpt_stride;
  root["num_requests"] = static_cast<int64_t>(reqs.size());
  root["steps"] = static_cast<int64_t>(steps);
  root["load_s"] = load_s;
  root["wall_s"] = wall_s;
  root["total_in_tokens"] = static_cast<int64_t>(total_in);
  root["total_out_tokens"] = static_cast<int64_t>(total_out);
  root["cached_tokens"] = static_cast<int64_t>(total_cached);
  root["prefix_hit_pct"] = static_cast<double>(total_cached) / std::max<double>(1.0, static_cast<double>(total_in)) * 100.0;
  root["output_tok_per_s"] = static_cast<double>(total_out) / wall_s;
  root["total_tok_per_s"] = static_cast<double>(total_in + total_out) / wall_s;
  root["ttft_ms_p50"] = ttfts_ms[ttfts_ms.size() / 2];
  root["ttft_ms_p90"] = ttfts_ms[static_cast<size_t>(ttfts_ms.size() * 0.9)];
  root["ttft_ms_mean"] = mean_of(ttfts_ms);
  root["tpot_ms_p50"] = tpots_ms.empty() ? 0.0 : tpots_ms[tpots_ms.size() / 2];
  root["tpot_ms_p90"] = tpots_ms.empty() ? 0.0 : tpots_ms[static_cast<size_t>(tpots_ms.size() * 0.9)];
  root["tpot_ms_mean"] = mean_of(tpots_ms);
  std::cout << finfer::dump_json(finfer::JsonValue(std::move(root)), 2) << "\n";
  return 0;
}
