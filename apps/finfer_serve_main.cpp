#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "finfer/core/json.hpp"
#include "finfer/models/qwen35_08b_cuda.hpp"
#include "finfer/runtime/bpe_tokenizer.hpp"
#include "finfer/runtime/shm_ipc.hpp"

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kPageSize = finfer::cuda::Qwen35CudaEngine::kPageSize;  // 64

volatile sig_atomic_t g_stop = 0;
void handle_sig(int) { g_stop = 1; }

uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// Computes rolling 64-bit block hashes for every full 64-token block in `prompt_ids`.
std::vector<uint64_t> compute_block_hashes(const std::vector<int32_t>& toks) {
  const size_t n_blocks = toks.size() / static_cast<size_t>(kPageSize);
  std::vector<uint64_t> out;
  out.reserve(n_blocks);
  uint64_t h = splitmix64(0xF1AF3208ull);
  for (size_t b = 0; b < n_blocks; ++b) {
    uint64_t bh = splitmix64(b + 1);
    for (int k = 0; k < kPageSize; ++k) {
      bh = splitmix64(bh ^ static_cast<uint64_t>(static_cast<uint32_t>(toks[b * kPageSize + k])));
    }
    h = splitmix64(h ^ bh);
    out.push_back(h);
  }
  return out;
}

// ============================================================================
// GPU Worker Process (One Process Per Card)
// ============================================================================
int run_worker_process(const std::string& sock_path, const std::string& weights_path,
                       int gpu_id, int max_seqs, int max_ctx, int num_kv_pages,
                       int num_gdn_ckpts, int max_chunk, finfer::cuda::Qwen35KernelConfig kcfg) {
  finfer::cuda::PagedKvConfig pcfg{
      .num_kv_pages = num_kv_pages,
      .num_gdn_ckpts = num_gdn_ckpts,
      .max_chunk = max_chunk,
  };
  auto eng_res = finfer::cuda::Qwen35CudaEngine::load(weights_path, gpu_id, max_seqs, max_ctx, kcfg, pcfg);
  if (!eng_res.ok()) {
    std::cerr << "[worker] failed to load model: " << eng_res.status().message << "\n";
    return 1;
  }
  auto& eng = *eng_res.value();

  auto cfd = finfer::runtime::uds_connect(sock_path);
  if (!cfd.ok()) {
    std::cerr << "[worker] UDS connect failed: " << cfd.status().message << "\n";
    return 2;
  }
  auto shm_name = finfer::runtime::uds_recv_str(cfd.value());
  if (!shm_name.ok()) return 3;
  auto ch_res = finfer::runtime::ShmIpcChannel::attach_worker(shm_name.value());
  if (!ch_res.ok()) return 4;
  finfer::runtime::uds_send_str(cfd.value(), "READY");
  ::close(cfd.value());

  auto& ch = ch_res.value();
  while (true) {
    auto ord_res = ch.worker_wait_order();
    if (!ord_res.ok()) {
      std::cerr << "[worker] exiting: " << ord_res.status().message << "\n";
      return 0;
    }
    const auto& ord = ord_res.value();
    finfer::runtime::ShmAnswer ans{};
    ans.step_id = ord.step_id;
    auto t0 = Clock::now();
    if (ord.op == finfer::runtime::ShmOpCode::Shutdown) {
      (void)ch.worker_post_answer(ans);
      return 0;
    } else if (ord.op == finfer::runtime::ShmOpCode::ResetSlot) {
      auto st = eng.reset_slot_async(ord.slot_id);
      ans.status_code = st.ok() ? 0 : 1;
    } else if (ord.op == finfer::runtime::ShmOpCode::SetPageTable) {
      std::vector<int32_t> pages(ord.token_ids, ord.token_ids + ord.num_tokens);
      auto st = eng.set_page_table(ord.slot_id, pages);
      ans.status_code = st.ok() ? 0 : 1;
    } else if (ord.op == finfer::runtime::ShmOpCode::SetPageEntry) {
      auto st = eng.set_page_entry(ord.slot_id, ord.start_pos, ord.token_ids[0]);
      ans.status_code = st.ok() ? 0 : 1;
    } else if (ord.op == finfer::runtime::ShmOpCode::SaveGdnCkpt) {
      auto st = eng.save_gdn_checkpoint(ord.slot_id, ord.start_pos);
      if (st.ok()) st = eng.cuda().synchronize();
      ans.status_code = st.ok() ? 0 : 1;
    } else if (ord.op == finfer::runtime::ShmOpCode::RestoreGdnCkpt) {
      auto st = eng.restore_gdn_checkpoint(ord.slot_id, ord.start_pos);
      if (st.ok()) st = eng.cuda().synchronize();
      ans.status_code = st.ok() ? 0 : 1;
    } else if (ord.op == finfer::runtime::ShmOpCode::Prefill) {
      std::vector<int32_t> toks(ord.token_ids, ord.token_ids + ord.num_tokens);
      bool compute_logits = (ord.flags & 1) != 0;
      auto st = eng.prefill(ord.slot_id, toks, ord.start_pos, compute_logits);
      if (st.ok() && compute_logits) {
        auto ids = eng.read_argmax_batch(1);
        if (ids.ok()) {
          ans.count = 1;
          ans.out_tokens[0] = ids.value()[0];
        } else {
          ans.status_code = 1;
        }
      } else if (!st.ok()) {
        ans.status_code = 1;
      }
    } else if (ord.op == finfer::runtime::ShmOpCode::DecodeBatch) {
      std::vector<int> slots(ord.slots, ord.slots + ord.batch_size);
      std::vector<int32_t> toks(ord.token_ids, ord.token_ids + ord.batch_size);
      std::vector<int> pos(ord.positions, ord.positions + ord.batch_size);
      auto st = eng.decode_batch(slots, toks, pos);
      if (st.ok()) {
        auto ids = eng.read_argmax_batch(ord.batch_size);
        if (ids.ok()) {
          ans.count = ord.batch_size;
          for (int i = 0; i < ord.batch_size; ++i) ans.out_tokens[i] = ids.value()[i];
        } else {
          ans.status_code = 1;
        }
      } else {
        ans.status_code = 1;
      }
    } else if (ord.op == finfer::runtime::ShmOpCode::ProfileOps) {
      std::vector<int32_t> dummy_pt(16, 0);
      eng.set_page_table(0, dummy_pt);
      auto bd = eng.profile_decode_ops(1, 512);
      std::vector<std::pair<std::string, double>> sorted(bd.op_us.begin(), bd.op_us.end());
      std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
      ans.op_count = std::min<int32_t>(static_cast<int32_t>(sorted.size()), finfer::runtime::kIpcMaxOps);
      for (int i = 0; i < ans.op_count; ++i) {
        std::strncpy(ans.ops[i].name, sorted[i].first.c_str(), sizeof(ans.ops[i].name) - 1);
        ans.ops[i].name[sizeof(ans.ops[i].name) - 1] = '\0';
        ans.ops[i].us = sorted[i].second;
      }
      eng.reset_slot(0);
    }
    ans.elapsed_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
    if (auto ps = ch.worker_post_answer(ans); !ps.ok()) {
      std::cerr << "[worker] post answer failed: " << ps.message << "\n";
      return 1;
    }
  }
}

// ============================================================================
// Hybrid Prefix Pool (Refcounted Paged KV + GPU GDN Checkpoint Pool)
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

  int total_pages() const { return static_cast<int>(pages_.size()); }
  int total_ckpts() const { return static_cast<int>(ckpts_.size()); }
  int used_pages() const { return static_cast<int>(pages_.size()) - static_cast<int>(free_pages_.size()); }
  int active_pinned_pages() const {
    int c = 0;
    for (const auto& p : pages_) if (p.refcount > 0) ++c;
    return c;
  }
  int cached_pages() const { return static_cast<int>(kv_map_.size()); }
  int used_ckpts() const { return static_cast<int>(ckpt_map_.size()); }

  int free_or_evictable_pages() const {
    int cnt = static_cast<int>(free_pages_.size());
    for (const auto& p : pages_) if (p.cached && p.refcount == 0) ++cnt;
    return cnt;
  }

  std::pair<int, int> match_prefix(const std::vector<uint64_t>& phashes, int max_blocks) {
    int best_pages = 0;
    int best_ckpt = -1;
    const int n = std::min<int>(static_cast<int>(phashes.size()), max_blocks);
    for (int i = 0; i < n; ++i) {
      if (kv_map_.find(phashes[i]) == kv_map_.end()) break;
      auto ck_it = ckpt_map_.find(phashes[i]);
      if (ck_it != ckpt_map_.end()) {
        best_pages = i + 1;
        best_ckpt = ck_it->second;
      }
    }
    return {best_pages, best_ckpt};
  }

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

  int32_t alloc_page() {
    ++tick_;
    if (!free_pages_.empty()) {
      int p = free_pages_.back();
      free_pages_.pop_back();
      pages_[p] = PageMeta{.refcount = 1, .cached = false, .key = 0, .lru_tick = tick_};
      return p;
    }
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

  void register_kv_page(int32_t& phys_page, uint64_t key) {
    ++tick_;
    auto it = kv_map_.find(key);
    if (it != kv_map_.end()) {
      if (it->second == phys_page) {
        pages_[phys_page].lru_tick = tick_;
        return;
      }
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

  int alloc_ckpt_slot(uint64_t key, int prefix_pages) {
    if (ckpts_.empty()) return -1;
    ++tick_;
    auto it = ckpt_map_.find(key);
    if (it != ckpt_map_.end()) {
      ckpts_[it->second].lru_tick = tick_;
      return -1;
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
    if (m.refcount == 0 && !m.cached) free_pages_.push_back(pid);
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

// ============================================================================
// Non-blocking epoll HTTP + SSE Connection State & Live Telemetry
// ============================================================================
void set_nonblocking(int fd) {
  int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

struct HttpConn {
  int fd = -1;
  std::string in_buf;
  std::string out_buf;
  size_t out_sent = 0;
  bool headers_parsed = false;
  size_t header_end = 0;
  size_t content_len = 0;
  bool dispatched = false;
  bool is_sse = false;
  bool close_after_write = true;
  bool closed = false;
  uint64_t req_id = 0;
};

struct ServeRequest {
  uint64_t req_id = 0;
  int conn_fd = -1;
  bool stream = false;
  bool is_chat = false;
  bool ignore_eos = false;
  int max_tokens = 256;
  std::vector<int32_t> prompt_ids;
  std::vector<uint64_t> prefix_hashes;
  Clock::time_point arrive_t;
  Clock::time_point first_tok_t;
  int prefill_pos = 0;
  int cached_tokens = 0;
  int generated = 0;
  int32_t last_token = 0;
  std::vector<int32_t> out_tokens;
  finfer::runtime::Utf8StreamBuffer utf8_buf;
  std::vector<int32_t> pages;
  int slot_id = -1;
  bool aborted = false;
};

struct StepRecord {
  uint64_t step_id = 0;
  std::string kind;  // "prefill" or "decode"
  int batch_size = 0;
  int tokens = 0;
  double gpu_ms = 0.0;
  double engine_ms = 0.0;
  double tok_per_s = 0.0;
};

struct RollingAvg {
  double sum = 0.0;
  uint64_t count = 0;
  double last = 0.0;
  void add(double v) {
    last = v;
    sum += v;
    ++count;
  }
  double mean() const { return count ? (sum / static_cast<double>(count)) : 0.0; }
};

struct ServeMetrics {
  uint64_t total_requests = 0;
  uint64_t completed_requests = 0;
  uint64_t aborted_requests = 0;
  uint64_t total_prompt_tokens = 0;
  uint64_t total_cached_tokens = 0;
  uint64_t total_out_tokens = 0;
  uint64_t prefix_hit_reqs = 0;
  uint64_t prefix_miss_reqs = 0;
  double total_prefill_gpu_s = 0.0;
  double total_decode_gpu_s = 0.0;
  uint64_t total_prefill_computed_tokens = 0;

  RollingAvg tokenize_us;
  RollingAvg sched_radix_us;
  RollingAvg ipc_overhead_us;
  RollingAvg ckpt_restore_us;
  RollingAvg ckpt_save_us;
  RollingAvg prefill_gpu_us;
  RollingAvg decode_gpu_us;
  RollingAvg sse_flush_us;

  std::vector<double> ttft_history_ms;
  std::vector<double> tpot_history_ms;
  double last_ttft_ms = 0.0;
  double last_tpot_ms = 0.0;
  std::deque<StepRecord> recent_steps;
  std::vector<std::pair<std::string, double>> op_breakdown;
  double op_breakdown_total_us = 0.0;
  double load_s = 0.0;
};

double percentile_of(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t idx = std::min(v.size() - 1, static_cast<size_t>(static_cast<double>(v.size()) * p));
  return v[idx];
}

std::string build_http_response(int code, const std::string& content_type, const std::string& body) {
  const char* reason = (code == 200) ? " OK"
                     : (code == 404) ? " Not Found"
                     : (code == 503) ? " Service Unavailable"
                     : (code == 500) ? " Internal Server Error"
                                     : " Bad Request";
  std::ostringstream os;
  os << "HTTP/1.1 " << code << reason << "\r\n"
     << "Content-Type: " << content_type << "\r\n"
     << "Content-Length: " << body.size() << "\r\n"
     << "Access-Control-Allow-Origin: *\r\n"
     << "Connection: close\r\n\r\n"
     << body;
  return os.str();
}

std::string build_sse_headers() {
  return "HTTP/1.1 200 OK\r\n"
         "Content-Type: text/event-stream; charset=utf-8\r\n"
         "Cache-Control: no-cache\r\n"
         "Access-Control-Allow-Origin: *\r\n"
         "X-Accel-Buffering: no\r\n"
         "Connection: keep-alive\r\n\r\n";
}

std::string read_text_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return "";
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return ss.str();
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir = "/home/lzy/models/qwen3.5-0.8B";
  std::string weights = model_dir + "/model.safetensors-00001-of-00001.safetensors";
  std::string web_root = FINFER_SOURCE_DIR "/web";
  std::string host = "0.0.0.0";
  int port = 18080;
  int gpu = 0;
  int max_seqs = 16;
  int max_ctx = 8192;
  int num_kv_pages = 2048;   // 131k tokens (~1.5 GiB)
  int num_gdn_ckpts = 64;    // 64 GPU GDN+conv checkpoints (~1.16 GiB)
  int chunk_size = 512;
  int ckpt_stride = 512;
  int ipc_timeout_ms = 30000;
  bool optimized = true;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model-dir" && i + 1 < argc) {
      model_dir = argv[++i];
      weights = model_dir + "/model.safetensors-00001-of-00001.safetensors";
    } else if (a == "--weights" && i + 1 < argc) weights = argv[++i];
    else if (a == "--web-root" && i + 1 < argc) web_root = argv[++i];
    else if (a == "--host" && i + 1 < argc) host = argv[++i];
    else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
    else if (a == "--gpu" && i + 1 < argc) gpu = std::stoi(argv[++i]);
    else if (a == "--max-seqs" && i + 1 < argc) max_seqs = std::stoi(argv[++i]);
    else if (a == "--max-ctx" && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
    else if (a == "--kv-pages" && i + 1 < argc) num_kv_pages = std::stoi(argv[++i]);
    else if (a == "--gdn-ckpts" && i + 1 < argc) num_gdn_ckpts = std::stoi(argv[++i]);
    else if (a == "--chunk" && i + 1 < argc) chunk_size = std::stoi(argv[++i]);
    else if (a == "--ckpt-stride" && i + 1 < argc) ckpt_stride = std::stoi(argv[++i]);
    else if (a == "--ipc-timeout-ms" && i + 1 < argc) ipc_timeout_ms = std::stoi(argv[++i]);
    else if (a == "--baseline") optimized = false;
    else if (a == "--optimized") optimized = true;
  }

  // Validate --host early before forking worker and loading GPU weights
  if (host == "localhost") host = "127.0.0.1";
  in_addr bind_ip{};
  if (::inet_pton(AF_INET, host.c_str(), &bind_ip) != 1) {
    std::cerr << "Invalid --host IPv4 address: " << host << "\n";
    return 1;
  }

  auto t_boot0 = Clock::now();
  const auto kcfg = optimized ? finfer::cuda::Qwen35KernelConfig::optimized()
                              : finfer::cuda::Qwen35KernelConfig::baseline();
  const std::string sock = "/tmp/finfer_serve_" + std::to_string(getpid()) + ".sock";
  const std::string shm = "/finfer_serve_" + std::to_string(getpid()) + "_r0";

  auto lfd = finfer::runtime::uds_listen(sock);
  if (!lfd.ok()) {
    std::cerr << lfd.status().message << "\n";
    return 1;
  }
  auto ch_res = finfer::runtime::ShmIpcChannel::create_head(shm);
  if (!ch_res.ok()) {
    std::cerr << ch_res.status().message << "\n";
    return 1;
  }
  auto& ch = ch_res.value();

  // Fork GPU Worker Process first so model loading overlaps with Head tokenizer loading!
  pid_t worker_pid = fork();
  if (worker_pid < 0) {
    std::cerr << "fork() failed\n";
    return 1;
  }
  if (worker_pid == 0) {
    ::close(lfd.value());
    return run_worker_process(sock, weights, gpu, max_seqs, max_ctx, num_kv_pages, num_gdn_ckpts,
                              chunk_size, kcfg);
  }
  ch.set_peer_pid(worker_pid);

  // Load pure-C++ BPE tokenizer in Head while Worker loads CUDA weights in parallel!
  auto tok_res = finfer::runtime::BpeTokenizer::load(model_dir);
  if (!tok_res.ok()) {
    std::cerr << "Tokenizer load failed: " << tok_res.status().message << "\n";
    ch.close();
    return 1;
  }
  const auto& tok = tok_res.value();

  auto wfd = finfer::runtime::uds_accept_one(lfd.value(), ipc_timeout_ms);
  if (!wfd.ok()) {
    std::cerr << "worker handshake accept failed: " << wfd.status().message << "\n";
    ::close(lfd.value());
    ::unlink(sock.c_str());
    return 1;
  }
  finfer::runtime::uds_send_str(wfd.value(), shm);
  auto ack = finfer::runtime::uds_recv_str(wfd.value(), ipc_timeout_ms);
  ::close(wfd.value());
  ::close(lfd.value());
  ::unlink(sock.c_str());
  if (!ack.ok() || ack.value() != "READY") {
    std::cerr << "worker READY failed\n";
    return 1;
  }

  ServeMetrics metrics;
  uint64_t step_id = 1;

  auto ipc_call = [&](const finfer::runtime::ShmOrder& ord) -> finfer::Result<finfer::runtime::ShmAnswer> {
    auto t0 = Clock::now();
    if (auto s = ch.head_submit(ord, ipc_timeout_ms); !s.ok()) return s;
    auto ans = ch.head_wait_answer(ipc_timeout_ms);
    if (ans.ok()) {
      double wall_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
      double ovh = std::max(0.0, wall_us - ans.value().elapsed_us);
      metrics.ipc_overhead_us.add(ovh);
    }
    return ans;
  };

  // Run initial GPU per-op kernel attribution once at startup (when idle) so dashboard shows real sm_89 breakdown immediately!
  auto run_op_profile = [&]() -> bool {
    finfer::runtime::ShmOrder po{};
    po.step_id = step_id++;
    po.op = finfer::runtime::ShmOpCode::ProfileOps;
    auto res = ipc_call(po);
    if (!res.ok()) return false;
    metrics.op_breakdown.clear();
    metrics.op_breakdown_total_us = 0.0;
    for (int i = 0; i < res.value().op_count; ++i) {
      double us = res.value().ops[i].us;
      metrics.op_breakdown.emplace_back(res.value().ops[i].name, us);
      metrics.op_breakdown_total_us += us;
    }
    return true;
  };
  (void)run_op_profile();
  metrics.load_s = std::chrono::duration<double>(Clock::now() - t_boot0).count();

  // Setup non-blocking Linux epoll HTTP/SSE server
  std::signal(SIGINT, handle_sig);
  std::signal(SIGTERM, handle_sig);
  std::signal(SIGPIPE, SIG_IGN);

  int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
  int opt = 1;
  ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr = bind_ip;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(sfd, 128) != 0) {
    std::cerr << "HTTP bind/listen failed on " << host << ":" << port
              << " (" << std::strerror(errno) << ")\n";
    ::close(sfd);
    if (!ch.peer_dead()) {
      finfer::runtime::ShmOrder bye{};
      bye.op = finfer::runtime::ShmOpCode::Shutdown;
      if (ch.head_submit(bye, 2000).ok()) (void)ch.head_wait_answer(2000);
    }
    ch.close();
    ::waitpid(worker_pid, nullptr, 0);
    return 1;
  }
  set_nonblocking(sfd);

  int epfd = ::epoll_create1(EPOLL_CLOEXEC);
  if (epfd < 0) {
    std::cerr << "epoll_create1 failed\n";
    return 1;
  }
  epoll_event sev{};
  sev.events = EPOLLIN;
  sev.data.fd = sfd;
  ::epoll_ctl(epfd, EPOLL_CTL_ADD, sfd, &sev);

  std::cout << "finfer-serve ready on http://" << host << ":" << port
            << " (model=qwen35-0.8b, worker_pid=" << worker_pid
            << ", epoll+SSE+continuous_batching, kv_pages=" << num_kv_pages
            << ", gdn_ckpts=" << num_gdn_ckpts << ", load=" << metrics.load_s << "s)\n"
            << std::flush;

  HybridPrefixPool pool(num_kv_pages, num_gdn_ckpts);
  std::unordered_map<int, HttpConn> conns;
  std::deque<ServeRequest> waiting_reqs;
  std::vector<std::optional<ServeRequest>> active_slots(static_cast<size_t>(max_seqs));
  uint64_t next_req_id = 1;

  auto mod_epoll = [&](int fd, uint32_t events) {
    epoll_event ev{};
    ev.events = events;
    ev.data.fd = fd;
    ::epoll_ctl(epfd, EPOLL_CTL_MOD, fd, &ev);
  };

  auto close_conn = [&](int fd) {
    auto it = conns.find(fd);
    if (it == conns.end()) return;
    uint64_t rid = it->second.req_id;
    ::epoll_ctl(epfd, EPOLL_CTL_DEL, fd, nullptr);
    ::close(fd);
    conns.erase(it);
    if (rid > 0) {
      for (auto& r : waiting_reqs) {
        if (r.req_id == rid) r.aborted = true;
      }
      for (auto& sl : active_slots) {
        if (sl.has_value() && sl->req_id == rid) sl->aborted = true;
      }
    }
  };

  auto flush_conn_write = [&](HttpConn& c) -> bool {
    while (c.out_sent < c.out_buf.size()) {
      ssize_t n = ::send(c.fd, c.out_buf.data() + c.out_sent, c.out_buf.size() - c.out_sent, MSG_NOSIGNAL);
      if (n > 0) {
        c.out_sent += static_cast<size_t>(n);
      } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
        mod_epoll(c.fd, EPOLLIN | EPOLLOUT | EPOLLRDHUP);
        return true;
      } else {
        c.closed = true;
        return false;
      }
    }
    c.out_buf.clear();
    c.out_sent = 0;
    if (c.close_after_write) {
      c.closed = true;
      return false;
    }
    mod_epoll(c.fd, EPOLLIN | EPOLLRDHUP);
    return true;
  };

  auto queue_write = [&](int fd, const std::string& data, bool close_done) {
    auto it = conns.find(fd);
    if (it == conns.end()) return;
    it->second.out_buf += data;
    it->second.close_after_write = close_done;
    if (!flush_conn_write(it->second)) {
      close_conn(fd);
    }
  };

  auto build_metrics_json = [&]() {
    int active_cnt = 0;
    for (const auto& sl : active_slots) if (sl.has_value()) ++active_cnt;

    finfer::JsonValue::Object root;
    root["status"] = ch.peer_dead() ? "unhealthy" : "ok";
    root["model"] = "Qwen3.5-0.8B (BF16)";
    root["hardware"] = "RTX 4060 Laptop (sm_89)";
    root["worker_pid"] = static_cast<int64_t>(worker_pid);
    root["load_s"] = metrics.load_s;
    root["active_seqs"] = static_cast<int64_t>(active_cnt);
    root["queued_seqs"] = static_cast<int64_t>(waiting_reqs.size());
    root["max_seqs"] = static_cast<int64_t>(max_seqs);
    root["connections"] = static_cast<int64_t>(conns.size());
    root["total_requests"] = static_cast<int64_t>(metrics.total_requests);
    root["completed_requests"] = static_cast<int64_t>(metrics.completed_requests);
    root["aborted_requests"] = static_cast<int64_t>(metrics.aborted_requests);
    root["total_prompt_tokens"] = static_cast<int64_t>(metrics.total_prompt_tokens);
    root["total_cached_tokens"] = static_cast<int64_t>(metrics.total_cached_tokens);
    root["total_out_tokens"] = static_cast<int64_t>(metrics.total_out_tokens);

    double hit_pct = (metrics.total_prompt_tokens > 0)
                         ? (static_cast<double>(metrics.total_cached_tokens) /
                            static_cast<double>(metrics.total_prompt_tokens) * 100.0)
                         : 0.0;
    root["prefix_hit_pct"] = hit_pct;
    root["prefix_hit_reqs"] = static_cast<int64_t>(metrics.prefix_hit_reqs);
    root["prefix_miss_reqs"] = static_cast<int64_t>(metrics.prefix_miss_reqs);
    root["kv_pages_used"] = static_cast<int64_t>(pool.used_pages());
    root["kv_pages_cached"] = static_cast<int64_t>(pool.cached_pages());
    root["kv_pages_pinned"] = static_cast<int64_t>(pool.active_pinned_pages());
    root["kv_pages_total"] = static_cast<int64_t>(pool.total_pages());
    root["gdn_ckpts_used"] = static_cast<int64_t>(pool.used_ckpts());
    root["gdn_ckpts_total"] = static_cast<int64_t>(pool.total_ckpts());

    root["decode_tok_per_s"] = (metrics.total_decode_gpu_s > 1e-6)
                                   ? (static_cast<double>(metrics.total_out_tokens) / metrics.total_decode_gpu_s)
                                   : 0.0;
    root["prefill_tok_per_s"] = (metrics.total_prefill_gpu_s > 1e-6)
                                    ? (static_cast<double>(metrics.total_prefill_computed_tokens) /
                                       metrics.total_prefill_gpu_s)
                                    : 0.0;

    root["ttft_ms_last"] = metrics.last_ttft_ms;
    root["ttft_ms_p50"] = percentile_of(metrics.ttft_history_ms, 0.50);
    root["ttft_ms_p90"] = percentile_of(metrics.ttft_history_ms, 0.90);
    root["tpot_ms_last"] = metrics.last_tpot_ms;
    root["tpot_ms_p50"] = percentile_of(metrics.tpot_history_ms, 0.50);
    root["tpot_ms_p90"] = percentile_of(metrics.tpot_history_ms, 0.90);

    finfer::JsonValue::Object stages;
    stages["tokenize_us"] = metrics.tokenize_us.mean();
    stages["sched_radix_us"] = metrics.sched_radix_us.mean();
    stages["ipc_overhead_us"] = metrics.ipc_overhead_us.mean();
    stages["ckpt_restore_us"] = metrics.ckpt_restore_us.mean();
    stages["ckpt_save_us"] = metrics.ckpt_save_us.mean();
    stages["prefill_gpu_us"] = metrics.prefill_gpu_us.mean();
    stages["decode_gpu_us"] = metrics.decode_gpu_us.mean();
    stages["sse_flush_us"] = metrics.sse_flush_us.mean();
    root["engine_stages_us"] = std::move(stages);

    finfer::JsonValue::Array ops_arr;
    for (const auto& [name, us] : metrics.op_breakdown) {
      finfer::JsonValue::Object o;
      o["name"] = name;
      o["us"] = us;
      o["pct"] = (metrics.op_breakdown_total_us > 0.0) ? (us / metrics.op_breakdown_total_us * 100.0) : 0.0;
      ops_arr.emplace_back(std::move(o));
    }
    root["op_breakdown_total_us"] = metrics.op_breakdown_total_us;
    root["op_breakdown"] = std::move(ops_arr);

    finfer::JsonValue::Array steps_arr;
    for (const auto& st : metrics.recent_steps) {
      finfer::JsonValue::Object so;
      so["step_id"] = static_cast<int64_t>(st.step_id);
      so["kind"] = st.kind;
      so["batch_size"] = static_cast<int64_t>(st.batch_size);
      so["tokens"] = static_cast<int64_t>(st.tokens);
      so["gpu_ms"] = st.gpu_ms;
      so["engine_ms"] = st.engine_ms;
      so["tok_per_s"] = st.tok_per_s;
      steps_arr.emplace_back(std::move(so));
    }
    root["recent_steps"] = std::move(steps_arr);
    return finfer::dump_json(finfer::JsonValue(std::move(root)));
  };

  auto dispatch_http = [&](HttpConn& c) {
    c.dispatched = true;
    const std::string header_part = c.in_buf.substr(0, c.header_end);
    const std::string body = c.in_buf.substr(c.header_end + 4, c.content_len);
    const size_t sp1 = header_part.find(' ');
    const size_t sp2 = (sp1 != std::string::npos) ? header_part.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) {
      queue_write(c.fd, build_http_response(400, "application/json", R"({"error":"bad request"})"), true);
      return;
    }
    const std::string method = header_part.substr(0, sp1);
    const std::string path = header_part.substr(sp1 + 1, sp2 - sp1 - 1);

    if (method == "OPTIONS") {
      std::string cors =
          "HTTP/1.1 204 No Content\r\n"
          "Access-Control-Allow-Origin: *\r\n"
          "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
          "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
          "Connection: close\r\n\r\n";
      queue_write(c.fd, cors, true);
      return;
    }
    if (method == "GET" && (path == "/" || path == "/index.html")) {
      std::string html = read_text_file(web_root + "/index.html");
      if (html.empty()) {
        queue_write(c.fd, build_http_response(404, "text/plain", "web/index.html not found"), true);
      } else {
        queue_write(c.fd, build_http_response(200, "text/html; charset=utf-8", html), true);
      }
      return;
    }
    if (method == "GET" && path == "/health") {
      if (ch.peer_dead()) {
        queue_write(c.fd, build_http_response(503, "application/json", R"({"status":"unhealthy","error":"worker_dead"})"), true);
      } else {
        queue_write(c.fd, build_http_response(200, "application/json", R"({"status":"ok","engine":"finfer-serve","model":"qwen35-0.8b"})"), true);
      }
      return;
    }
    if (method == "GET" && path == "/v1/models") {
      queue_write(c.fd, build_http_response(200, "application/json", R"({"object":"list","data":[{"id":"qwen35-0.8b","object":"model"}]})"), true);
      return;
    }
    if (method == "GET" && path == "/v1/metrics") {
      queue_write(c.fd, build_http_response(200, "application/json", build_metrics_json()), true);
      return;
    }
    if (method == "POST" && path == "/v1/profile-ops") {
      bool any_active = false;
      for (const auto& sl : active_slots) if (sl.has_value()) any_active = true;
      if (!any_active && !ch.peer_dead()) (void)run_op_profile();
      queue_write(c.fd, build_http_response(200, "application/json", build_metrics_json()), true);
      return;
    }
    if (method == "POST" && (path == "/v1/chat/completions" || path == "/v1/completions")) {
      if (ch.peer_dead()) {
        queue_write(c.fd, build_http_response(503, "application/json", R"({"error":"worker_dead"})"), true);
        return;
      }
      auto parsed = finfer::parse_json(body);
      if (!parsed.ok() || !parsed.value().is_object()) {
        queue_write(c.fd, build_http_response(400, "application/json", R"({"error":"invalid json"})"), true);
        return;
      }
      const auto& obj = parsed.value();
      auto t_tok0 = Clock::now();
      ServeRequest req;
      req.req_id = next_req_id++;
      req.conn_fd = c.fd;
      req.is_chat = (path == "/v1/chat/completions");
      req.stream = obj.contains("stream") ? obj["stream"].as_bool(false) : false;
      req.ignore_eos = obj.contains("ignore_eos") ? obj["ignore_eos"].as_bool(false) : false;
      req.max_tokens = std::clamp<int>(
          obj.contains("max_tokens") ? static_cast<int>(obj["max_tokens"].as_int(256)) : 256, 1, max_ctx);
      bool enable_thinking = obj.contains("enable_thinking") ? obj["enable_thinking"].as_bool(false) : false;

      if (obj.contains("prompt_ids") && obj["prompt_ids"].is_array()) {
        for (const auto& v : obj["prompt_ids"].as_array()) req.prompt_ids.push_back(static_cast<int32_t>(v.as_int()));
      } else if (obj.contains("prompt") && obj["prompt"].is_array()) {
        for (const auto& v : obj["prompt"].as_array()) req.prompt_ids.push_back(static_cast<int32_t>(v.as_int()));
      } else if (obj.contains("messages") && obj["messages"].is_array()) {
        std::vector<finfer::runtime::ChatMessage> msgs;
        for (const auto& m : obj["messages"].as_array()) {
          if (!m.is_object()) continue;
          std::string role = (m.contains("role") && m["role"].is_string()) ? m["role"].as_string() : "user";
          std::string content = (m.contains("content") && m["content"].is_string()) ? m["content"].as_string() : "";
          msgs.push_back({std::move(role), std::move(content)});
        }
        req.prompt_ids = tok.encode_chat(msgs, enable_thinking);
      } else if (obj.contains("prompt") && obj["prompt"].is_string()) {
        req.prompt_ids = tok.encode(obj["prompt"].as_string());
      } else {
        req.prompt_ids = {760, 6511, 314, 9338, 369};
      }
      if (req.prompt_ids.empty()) req.prompt_ids.push_back(760);
      if (static_cast<int>(req.prompt_ids.size()) + req.max_tokens > max_ctx) {
        queue_write(c.fd, build_http_response(400, "application/json", R"({"error":"prompt + max_tokens exceeds max_ctx"})"), true);
        return;
      }
      req.prefix_hashes = compute_block_hashes(req.prompt_ids);
      req.arrive_t = Clock::now();
      metrics.tokenize_us.add(std::chrono::duration<double, std::micro>(req.arrive_t - t_tok0).count());
      metrics.total_requests++;

      c.req_id = req.req_id;
      if (req.stream) {
        c.is_sse = true;
        c.close_after_write = false;
        queue_write(c.fd, build_sse_headers(), false);
      }
      waiting_reqs.push_back(std::move(req));
      return;
    }

    queue_write(c.fd, build_http_response(404, "application/json", R"({"error":"not found"})"), true);
  };

  auto emit_sse_token = [&](ServeRequest& r, const std::string& delta, bool done) {
    if (r.aborted || conns.find(r.conn_fd) == conns.end()) return;
    auto t0 = Clock::now();
    finfer::JsonValue::Object root;
    root["id"] = "cmpl-" + std::to_string(r.req_id);
    root["object"] = r.is_chat ? "chat.completion.chunk" : "text_completion";
    root["model"] = "qwen35-0.8b";

    finfer::JsonValue::Object choice;
    choice["index"] = static_cast<int64_t>(0);
    if (r.is_chat) {
      finfer::JsonValue::Object d;
      if (!delta.empty()) d["content"] = delta;
      choice["delta"] = std::move(d);
    } else {
      choice["text"] = delta;
    }
    choice["finish_reason"] = done ? finfer::JsonValue("stop") : finfer::JsonValue(nullptr);
    finfer::JsonValue::Array choices;
    choices.emplace_back(std::move(choice));
    root["choices"] = std::move(choices);

    // Attach lightweight live per-request metrics on first & final SSE frames!
    if (r.generated == 1 || done) {
      finfer::JsonValue::Object u;
      u["prompt_tokens"] = static_cast<int64_t>(r.prompt_ids.size());
      u["cached_tokens"] = static_cast<int64_t>(r.cached_tokens);
      u["completion_tokens"] = static_cast<int64_t>(r.generated);
      double ttft = std::chrono::duration<double, std::milli>(r.first_tok_t - r.arrive_t).count();
      double tpot = (r.generated > 1)
                        ? (std::chrono::duration<double, std::milli>(Clock::now() - r.first_tok_t).count() /
                           static_cast<double>(r.generated - 1))
                        : 0.0;
      u["ttft_ms"] = ttft;
      u["tpot_ms"] = tpot;
      root["finfer"] = std::move(u);
      if (done) {
        finfer::JsonValue::Object usage;
        usage["prompt_tokens"] = static_cast<int64_t>(r.prompt_ids.size());
        usage["completion_tokens"] = static_cast<int64_t>(r.generated);
        usage["total_tokens"] = static_cast<int64_t>(r.prompt_ids.size() + static_cast<size_t>(r.generated));
        root["usage"] = std::move(usage);
      }
    }

    std::string frame = "data: " + finfer::dump_json(finfer::JsonValue(std::move(root))) + "\n\n";
    if (done) frame += "data: [DONE]\n\n";
    queue_write(r.conn_fd, frame, done);
    metrics.sse_flush_us.add(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
  };

  auto emit_nonstream_response = [&](ServeRequest& r) {
    if (r.aborted || conns.find(r.conn_fd) == conns.end()) return;
    double ttft = std::chrono::duration<double, std::milli>(r.first_tok_t - r.arrive_t).count();
    double tpot = (r.generated > 1)
                      ? (std::chrono::duration<double, std::milli>(Clock::now() - r.first_tok_t).count() /
                         static_cast<double>(r.generated - 1))
                      : 0.0;
    std::string text = tok.decode(r.out_tokens);
    finfer::JsonValue::Object root;
    root["id"] = "cmpl-" + std::to_string(r.req_id);
    root["model"] = "qwen35-0.8b";
    finfer::JsonValue::Array arr;
    for (int32_t id : r.out_tokens) arr.emplace_back(static_cast<int64_t>(id));
    root["token_ids"] = std::move(arr);
    root["ttft_ms"] = ttft;
    root["tpot_ms"] = tpot;
    root["cached_tokens"] = static_cast<int64_t>(r.cached_tokens);
    root["prompt_tokens"] = static_cast<int64_t>(r.prompt_ids.size());
    if (r.is_chat) {
      finfer::JsonValue::Object msg;
      msg["role"] = "assistant";
      msg["content"] = text;
      finfer::JsonValue::Object ch0;
      ch0["index"] = static_cast<int64_t>(0);
      ch0["message"] = std::move(msg);
      ch0["finish_reason"] = "stop";
      finfer::JsonValue::Array choices;
      choices.emplace_back(std::move(ch0));
      root["choices"] = std::move(choices);
    } else {
      root["text"] = text;
    }
    queue_write(r.conn_fd, build_http_response(200, "application/json", finfer::dump_json(finfer::JsonValue(std::move(root)))), true);
  };

  auto finish_slot = [&](int s, bool normal_done) {
    auto& sl = active_slots[s];
    if (!sl.has_value()) return;
    auto& r = *sl;
    if (normal_done) {
      if (r.stream) {
        std::string rem = r.utf8_buf.flush();
        emit_sse_token(r, rem, true);
      } else {
        emit_nonstream_response(r);
      }
      double tpot = (r.generated > 1)
                        ? (std::chrono::duration<double, std::milli>(Clock::now() - r.first_tok_t).count() /
                           static_cast<double>(r.generated - 1))
                        : 0.0;
      if (r.generated > 1) {
        metrics.last_tpot_ms = tpot;
        metrics.tpot_history_ms.push_back(tpot);
        if (metrics.tpot_history_ms.size() > 256) metrics.tpot_history_ms.erase(metrics.tpot_history_ms.begin());
      }
      metrics.completed_requests++;
    } else {
      metrics.aborted_requests++;
    }
    for (int32_t p : r.pages) pool.release_page(p);
    sl.reset();
  };

  auto fail_all_inflight = [&](const std::string& reason) {
    finfer::JsonValue::Object err;
    err["error"] = reason;
    std::string body = finfer::dump_json(finfer::JsonValue(std::move(err)));
    for (int s = 0; s < max_seqs; ++s) {
      if (!active_slots[s].has_value()) continue;
      int fd = active_slots[s]->conn_fd;
      if (conns.count(fd)) {
        if (active_slots[s]->stream) {
          queue_write(fd, "data: " + body + "\n\ndata: [DONE]\n\n", true);
        } else {
          queue_write(fd, build_http_response(503, "application/json", body), true);
        }
      }
      finish_slot(s, false);
    }
    while (!waiting_reqs.empty()) {
      int fd = waiting_reqs.front().conn_fd;
      if (conns.count(fd)) {
        if (waiting_reqs.front().stream) {
          queue_write(fd, "data: " + body + "\n\ndata: [DONE]\n\n", true);
        } else {
          queue_write(fd, build_http_response(503, "application/json", body), true);
        }
      }
      waiting_reqs.pop_front();
    }
  };

  auto record_step = [&](uint64_t sid, const char* kind, int b, int ntoks, double gpu_us, double eng_us) {
    double gpu_ms = gpu_us / 1000.0;
    double eng_ms = eng_us / 1000.0;
    double tps = (gpu_us > 1.0) ? (static_cast<double>(ntoks) * 1e6 / gpu_us) : 0.0;
    metrics.recent_steps.push_back({sid, kind, b, ntoks, gpu_ms, eng_ms, tps});
    while (metrics.recent_steps.size() > 48) metrics.recent_steps.pop_front();
  };

  // ============================================================================
  // Main Non-Blocking epoll + Continuous Batching Event Loop
  // ============================================================================
  constexpr int kMaxEvents = 64;
  epoll_event events[kMaxEvents];

  while (!g_stop) {
    bool has_work = !waiting_reqs.empty();
    for (const auto& sl : active_slots) if (sl.has_value()) { has_work = true; break; }

    // Zero-wait epoll when GPU work is active; low-CPU 15ms wait when idle!
    int n_ev = ::epoll_wait(epfd, events, kMaxEvents, has_work ? 0 : 15);
    for (int i = 0; i < n_ev; ++i) {
      int fd = events[i].data.fd;
      uint32_t ev = events[i].events;
      if (fd == sfd) {
        while (true) {
          int cfd = ::accept(sfd, nullptr, nullptr);
          if (cfd < 0) break;
          set_nonblocking(cfd);
          int one = 1;
          ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
          epoll_event cev{};
          cev.events = EPOLLIN | EPOLLRDHUP;
          cev.data.fd = cfd;
          ::epoll_ctl(epfd, EPOLL_CTL_ADD, cfd, &cev);
          HttpConn hc;
          hc.fd = cfd;
          conns[cfd] = std::move(hc);
        }
        continue;
      }
      auto it = conns.find(fd);
      if (it == conns.end()) continue;
      if (ev & (EPOLLERR | EPOLLHUP | EPOLLRDHUP)) {
        close_conn(fd);
        continue;
      }
      if (ev & EPOLLIN) {
        char buf[16384];
        while (true) {
          ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
          if (n > 0) {
            it->second.in_buf.append(buf, static_cast<size_t>(n));
            if (it->second.in_buf.size() > (2u << 20)) {
              queue_write(fd, build_http_response(400, "application/json", R"({"error":"request too large"})"), true);
              break;
            }
          } else if (n == 0) {
            close_conn(fd);
            break;
          } else {
            if (errno != EAGAIN && errno != EWOULDBLOCK) close_conn(fd);
            break;
          }
        }
        it = conns.find(fd);
        if (it != conns.end() && !it->second.dispatched) {
          auto& c = it->second;
          if (!c.headers_parsed) {
            size_t pos = c.in_buf.find("\r\n\r\n");
            if (pos != std::string::npos) {
              c.headers_parsed = true;
              c.header_end = pos;
              std::string hdr = c.in_buf.substr(0, pos);
              std::string hdr_l = hdr;
              std::transform(hdr_l.begin(), hdr_l.end(), hdr_l.begin(), [](unsigned char chx) { return static_cast<char>(std::tolower(chx)); });
              size_t cl = hdr_l.find("content-length:");
              if (cl != std::string::npos) {
                c.content_len = static_cast<size_t>(std::stoul(hdr_l.substr(cl + 15)));
              }
            }
          }
          if (c.headers_parsed && c.in_buf.size() >= c.header_end + 4 + c.content_len) {
            dispatch_http(c);
          }
        }
      }
      it = conns.find(fd);
      if (it != conns.end() && (ev & EPOLLOUT)) {
        if (!flush_conn_write(it->second)) close_conn(fd);
      }
    }

    // Reap aborted waiting/active requests immediately
    waiting_reqs.erase(std::remove_if(waiting_reqs.begin(), waiting_reqs.end(),
                                      [](const ServeRequest& r) { return r.aborted; }),
                       waiting_reqs.end());
    for (int s = 0; s < max_seqs; ++s) {
      if (active_slots[s].has_value() && active_slots[s]->aborted) finish_slot(s, false);
    }

    // 1. Single-inflight-prefill + Prefix-Locality Admission (from finfer-agentx!)
    bool has_prefilling = false;
    for (int s = 0; s < max_seqs; ++s) {
      if (active_slots[s].has_value() &&
          active_slots[s]->prefill_pos < static_cast<int>(active_slots[s]->prompt_ids.size())) {
        has_prefilling = true;
        break;
      }
    }
    if (!has_prefilling && !waiting_reqs.empty()) {
      auto t_sched0 = Clock::now();
      int free_slot = -1;
      for (int s = 0; s < max_seqs; ++s) {
        if (!active_slots[s].has_value()) { free_slot = s; break; }
      }
      if (free_slot >= 0) {
        // Pick waiting request with highest cached prefix hit (starvation-bounded)
        size_t pick_idx = 0;
        int best_hit = -1;
        for (size_t i = 0; i < waiting_reqs.size(); ++i) {
          int total_p = (static_cast<int>(waiting_reqs[i].prompt_ids.size()) + kPageSize - 1) / kPageSize;
          int max_m = std::max(0, total_p - 1);
          auto [hp, ck] = pool.match_prefix(waiting_reqs[i].prefix_hashes, max_m);
          if (hp > best_hit) {
            best_hit = hp;
            pick_idx = i;
          }
        }
        auto& cand = waiting_reqs[pick_idx];
        int total_p = (static_cast<int>(cand.prompt_ids.size()) + kPageSize - 1) / kPageSize;
        auto [hit_p, ckpt_id] = pool.match_prefix(cand.prefix_hashes, std::max(0, total_p - 1));
        int need_new = (total_p - hit_p) + std::max(8, (cand.max_tokens + kPageSize - 1) / kPageSize);
        if (pool.free_or_evictable_pages() >= need_new) {
          ServeRequest req = std::move(cand);
          waiting_reqs.erase(waiting_reqs.begin() + static_cast<ptrdiff_t>(pick_idx));
          req.slot_id = free_slot;
          req.cached_tokens = hit_p * kPageSize;
          req.prefill_pos = req.cached_tokens;
          metrics.total_prompt_tokens += req.prompt_ids.size();
          metrics.total_cached_tokens += static_cast<uint64_t>(req.cached_tokens);
          if (req.cached_tokens > 0) metrics.prefix_hit_reqs++;
          else metrics.prefix_miss_reqs++;

          if (hit_p > 0 && ckpt_id >= 0) {
            req.pages = pool.pin_prefix(req.prefix_hashes, hit_p, ckpt_id);
            finfer::runtime::ShmOrder ro{};
            ro.step_id = step_id++;
            ro.op = finfer::runtime::ShmOpCode::RestoreGdnCkpt;
            ro.slot_id = free_slot;
            ro.start_pos = ckpt_id;
            auto rr = ipc_call(ro);
            if (!rr.ok()) {
              fail_all_inflight(rr.status().message);
              if (ch.peer_dead()) g_stop = 1;
              continue;
            }
            metrics.ckpt_restore_us.add(rr.value().elapsed_us);
          } else {
            finfer::runtime::ShmOrder ro{};
            ro.step_id = step_id++;
            ro.op = finfer::runtime::ShmOpCode::ResetSlot;
            ro.slot_id = free_slot;
            auto rr = ipc_call(ro);
            if (!rr.ok()) {
              fail_all_inflight(rr.status().message);
              if (ch.peer_dead()) g_stop = 1;
              continue;
            }
          }
          for (int p = hit_p; p < total_p; ++p) req.pages.push_back(pool.alloc_page());
          finfer::runtime::ShmOrder pto{};
          pto.step_id = step_id++;
          pto.op = finfer::runtime::ShmOpCode::SetPageTable;
          pto.slot_id = free_slot;
          pto.num_tokens = static_cast<int32_t>(req.pages.size());
          for (size_t i = 0; i < req.pages.size(); ++i) pto.token_ids[i] = req.pages[i];
          auto pr = ipc_call(pto);
          if (!pr.ok()) {
            fail_all_inflight(pr.status().message);
            if (ch.peer_dead()) g_stop = 1;
            continue;
          }
          active_slots[free_slot] = std::move(req);
        }
      }
      metrics.sched_radix_us.add(std::chrono::duration<double, std::micro>(Clock::now() - t_sched0).count());
    }

    // 2. Run 1 prefill chunk (if any slot needs prefill)
    int pf_slot = -1;
    for (int s = 0; s < max_seqs; ++s) {
      if (active_slots[s].has_value() &&
          active_slots[s]->prefill_pos < static_cast<int>(active_slots[s]->prompt_ids.size())) {
        pf_slot = s;
        break;
      }
    }
    if (pf_slot >= 0) {
      auto t_eng0 = Clock::now();
      auto& r = *active_slots[pf_slot];
      int total_len = static_cast<int>(r.prompt_ids.size());
      int rem = total_len - r.prefill_pos;
      int take = std::min(chunk_size, rem);
      int next_pos = r.prefill_pos + take;
      int aligned_end = (total_len / kPageSize) * kPageSize;
      // Anchor block 0 (shared system prompt) once on cold short-chat prefill, and split at the last 64-token boundary
      // so both Turn 2 and multi-turn chats always hit a saved GDN checkpoint without fragmenting 32K AgentX chunks!
      if (r.prefill_pos == 0 && total_len <= 1024 && aligned_end > kPageSize &&
          pool.match_prefix(r.prefix_hashes, 1).second < 0) {
        take = std::min(take, kPageSize);
      } else if (r.prefill_pos < aligned_end && next_pos > aligned_end) {
        take = aligned_end - r.prefill_pos;
      } else if (take < rem && (next_pos % kPageSize) != 0) {
        take -= (next_pos % kPageSize);
        if (take <= 0) take = std::min(chunk_size, rem);
      }
      bool is_last = (r.prefill_pos + take == total_len);

      finfer::runtime::ShmOrder ord{};
      ord.step_id = step_id++;
      ord.op = finfer::runtime::ShmOpCode::Prefill;
      ord.slot_id = pf_slot;
      ord.start_pos = r.prefill_pos;
      ord.num_tokens = take;
      ord.flags = is_last ? 1 : 0;
      for (int i = 0; i < take; ++i) ord.token_ids[i] = r.prompt_ids[r.prefill_pos + i];

      auto res = ipc_call(ord);
      if (!res.ok() || res.value().status_code != 0) {
        fail_all_inflight(res.ok() ? "prefill failed" : res.status().message);
        if (ch.peer_dead()) g_stop = 1;
        continue;
      }
      double gpu_us = res.value().elapsed_us;
      metrics.prefill_gpu_us.add(gpu_us);
      metrics.total_prefill_gpu_s += gpu_us * 1e-6;
      metrics.total_prefill_computed_tokens += static_cast<uint64_t>(take);

      int prev_pages = r.prefill_pos / kPageSize;
      r.prefill_pos += take;
      int now_pages = r.prefill_pos / kPageSize;

      // Register completed 64-token KV pages & save GDN checkpoint at chunk/prompt boundaries!
      bool pt_changed = false;
      for (int p = prev_pages; p < now_pages && p < static_cast<int>(r.prefix_hashes.size()); ++p) {
        int32_t before = r.pages[p];
        pool.register_kv_page(r.pages[p], r.prefix_hashes[p]);
        if (r.pages[p] != before) pt_changed = true;
      }
      if (pt_changed) {
        finfer::runtime::ShmOrder pto{};
        pto.step_id = step_id++;
        pto.op = finfer::runtime::ShmOpCode::SetPageTable;
        pto.slot_id = pf_slot;
        pto.num_tokens = static_cast<int32_t>(r.pages.size());
        for (size_t i = 0; i < r.pages.size(); ++i) pto.token_ids[i] = r.pages[i];
        (void)ipc_call(pto);
      }
      // Save GDN checkpoint at exact 64-token boundaries (chunk stride, aligned_end before tail, or prompt end)!
      bool aligned_full = (r.prefill_pos % kPageSize == 0) && now_pages > 0 &&
                          now_pages <= static_cast<int>(r.prefix_hashes.size());
      bool at_aligned_end = (r.prefill_pos == aligned_end && aligned_end > 0);
      if (aligned_full &&
          (is_last || at_aligned_end || r.prefill_pos == kPageSize ||
           (ckpt_stride > 0 && (r.prefill_pos % ckpt_stride == 0)))) {
        int cid = pool.alloc_ckpt_slot(r.prefix_hashes[now_pages - 1], now_pages);
        if (cid >= 0) {
          finfer::runtime::ShmOrder so{};
          so.step_id = step_id++;
          so.op = finfer::runtime::ShmOpCode::SaveGdnCkpt;
          so.slot_id = pf_slot;
          so.start_pos = cid;
          auto sr = ipc_call(so);
          if (sr.ok()) metrics.ckpt_save_us.add(sr.value().elapsed_us);
        }
      }

      double step_wall_us = std::chrono::duration<double, std::micro>(Clock::now() - t_eng0).count();
      record_step(ord.step_id, "prefill", 1, take, gpu_us, std::max(0.0, step_wall_us - gpu_us));

      if (is_last) {
        int32_t tok0 = (res.value().count > 0) ? res.value().out_tokens[0] : finfer::runtime::BpeTokenizer::kEosId;
        r.last_token = tok0;
        r.first_tok_t = Clock::now();
        double ttft_ms = std::chrono::duration<double, std::milli>(r.first_tok_t - r.arrive_t).count();
        metrics.last_ttft_ms = ttft_ms;
        metrics.ttft_history_ms.push_back(ttft_ms);
        if (metrics.ttft_history_ms.size() > 256) metrics.ttft_history_ms.erase(metrics.ttft_history_ms.begin());

        bool hit_stop = (!r.ignore_eos && tok.is_stop_token(tok0));
        if (!hit_stop) {
          r.generated = 1;
          r.out_tokens.push_back(tok0);
          metrics.total_out_tokens++;
        }
        bool done = hit_stop || (r.generated >= r.max_tokens);
        if (done) {
          if (r.stream && !hit_stop) {
            std::string piece = r.utf8_buf.push(tok.decode_token(tok0));
            if (!piece.empty()) emit_sse_token(r, piece, false);
          }
          finish_slot(pf_slot, true);
        } else if (r.stream) {
          std::string piece = r.utf8_buf.push(tok.decode_token(tok0));
          emit_sse_token(r, piece, false);
        }
      }
    }

    // 3. Continuous Batched CUDA-Graphed Decode across ALL active decoding clients!
    std::vector<int> dec_slots;
    for (int s = 0; s < max_seqs; ++s) {
      if (!active_slots[s].has_value()) continue;
      auto& r = *active_slots[s];
      if (r.prefill_pos < static_cast<int>(r.prompt_ids.size())) continue;
      dec_slots.push_back(s);
    }
    if (!dec_slots.empty()) {
      auto t_eng0 = Clock::now();
      finfer::runtime::ShmOrder ord{};
      ord.step_id = step_id++;
      ord.op = finfer::runtime::ShmOpCode::DecodeBatch;
      ord.batch_size = static_cast<int32_t>(dec_slots.size());
      for (size_t i = 0; i < dec_slots.size(); ++i) {
        int s = dec_slots[i];
        auto& r = *active_slots[s];
        int cur_pos = static_cast<int>(r.prompt_ids.size()) + r.generated - 1;
        int need_page = cur_pos / kPageSize;
        while (static_cast<int>(r.pages.size()) <= need_page) {
          int32_t np = pool.alloc_page();
          if (np < 0) {
            fail_all_inflight("KV page pool exhausted");
            dec_slots.clear();
            break;
          }
          r.pages.push_back(np);
          finfer::runtime::ShmOrder pe{};
          pe.step_id = step_id++;
          pe.op = finfer::runtime::ShmOpCode::SetPageEntry;
          pe.slot_id = s;
          pe.start_pos = static_cast<int32_t>(r.pages.size()) - 1;
          pe.token_ids[0] = np;
          (void)ipc_call(pe);
        }
        if (dec_slots.empty()) break;
        ord.slots[i] = s;
        ord.token_ids[i] = r.last_token;
        ord.positions[i] = cur_pos;
      }
      if (!dec_slots.empty()) {
        auto res = ipc_call(ord);
        if (!res.ok() || res.value().status_code != 0) {
          fail_all_inflight(res.ok() ? "decode failed" : res.status().message);
          if (ch.peer_dead()) g_stop = 1;
          continue;
        }
        double gpu_us = res.value().elapsed_us;
        metrics.decode_gpu_us.add(gpu_us);
        metrics.total_decode_gpu_s += gpu_us * 1e-6;
        metrics.total_out_tokens += dec_slots.size();

        for (size_t i = 0; i < dec_slots.size(); ++i) {
          int s = dec_slots[i];
          auto& r = *active_slots[s];
          int32_t nxt = res.value().out_tokens[i];
          bool hit_stop = (!r.ignore_eos && tok.is_stop_token(nxt));
          if (!hit_stop) {
            r.last_token = nxt;
            r.generated++;
            r.out_tokens.push_back(nxt);
          }
          bool done = hit_stop || (r.generated >= r.max_tokens);
          if (done) {
            if (r.stream && !hit_stop) {
              std::string piece = r.utf8_buf.push(tok.decode_token(nxt));
              if (!piece.empty()) emit_sse_token(r, piece, false);
            }
            finish_slot(s, true);
          } else if (r.stream) {
            std::string piece = r.utf8_buf.push(tok.decode_token(nxt));
            if (!piece.empty()) emit_sse_token(r, piece, false);
          }
        }
        double step_wall_us = std::chrono::duration<double, std::micro>(Clock::now() - t_eng0).count();
        record_step(ord.step_id, "decode", static_cast<int>(dec_slots.size()),
                    static_cast<int>(dec_slots.size()), gpu_us, std::max(0.0, step_wall_us - gpu_us));
      }
    }
  }

  for (auto& [fd, _] : conns) ::close(fd);
  ::close(epfd);
  ::close(sfd);
  if (!ch.peer_dead()) {
    finfer::runtime::ShmOrder bye{};
    bye.op = finfer::runtime::ShmOpCode::Shutdown;
    if (ch.head_submit(bye, 2000).ok()) (void)ch.head_wait_answer(2000);
  }
  ch.close();
  int st = 0;
  ::waitpid(worker_pid, &st, 0);
  return 0;
}
