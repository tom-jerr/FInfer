#pragma once

#include <atomic>
#include <cstdint>
#include <string>

#include "finfer/core/types.hpp"

namespace finfer::runtime {

static constexpr int kIpcMaxTokens = 2048;
static constexpr int kIpcMaxSeqs = 64;
static constexpr uint64_t kIpcRingCap = 16;  // power of 2 bounded SPSC queue depth
static constexpr uint64_t kIpcRingMask = kIpcRingCap - 1;

static constexpr int kIpcMaxOps = 24;

enum class ShmOpCode : uint32_t {
  None = 0,
  ResetSlot = 1,
  Prefill = 2,
  DecodeBatch = 3,
  Shutdown = 4,
  SetPageTable = 5,
  SetPageEntry = 6,
  SaveGdnCkpt = 7,
  RestoreGdnCkpt = 8,
  ProfileOps = 9,
};

struct alignas(64) ShmOrder {
  uint64_t step_id = 0;
  ShmOpCode op = ShmOpCode::None;
  int32_t batch_size = 0;       // for DecodeBatch
  int32_t num_tokens = 0;       // for Prefill / SetPageTable count
  int32_t slot_id = 0;          // for ResetSlot / Prefill / PageTable / GdnCkpt
  int32_t start_pos = 0;        // for Prefill / logical_page / ckpt_id
  int32_t flags = 1;            // Prefill: bit0 = compute_logits (default 1)
  int32_t slots[kIpcMaxSeqs] = {};
  int32_t positions[kIpcMaxSeqs] = {};
  int32_t token_ids[kIpcMaxTokens] = {};
};

struct ShmOpTiming {
  char name[24] = {};
  double us = 0.0;
};

struct alignas(64) ShmAnswer {
  uint64_t step_id = 0;
  int32_t status_code = 0;      // 0 = Ok
  int32_t count = 0;
  double elapsed_us = 0.0;
  int32_t out_tokens[kIpcMaxSeqs] = {};
  int32_t op_count = 0;
  ShmOpTiming ops[kIpcMaxOps] = {};
};

// Bounded SPSC lock-free ring buffers (Head->Worker orders, Worker->Head answers)
// with peer PID & close flags for crash/timeout detection.
struct ShmChannelBlock {
  alignas(64) std::atomic<uint64_t> order_head{0};   // written by Head
  alignas(64) std::atomic<uint64_t> order_tail{0};   // written by Worker
  alignas(64) std::atomic<uint64_t> answer_head{0};  // written by Worker
  alignas(64) std::atomic<uint64_t> answer_tail{0};  // written by Head
  alignas(64) std::atomic<int32_t> head_pid{0};
  std::atomic<int32_t> worker_pid{0};
  std::atomic<uint32_t> closed{0};
  ShmOrder orders[kIpcRingCap];
  ShmAnswer answers[kIpcRingCap];
};

// Single-node Head <-> Worker channel over POSIX shared memory + UDS handshake.
// Supports multiple in-flight pipelined commands (up to kIpcRingCap) with backpressure,
// wait timeouts, and automatic peer crash detection.
class ShmIpcChannel {
 public:
  ShmIpcChannel() = default;
  ~ShmIpcChannel();
  ShmIpcChannel(const ShmIpcChannel&) = delete;
  ShmIpcChannel& operator=(const ShmIpcChannel&) = delete;
  ShmIpcChannel(ShmIpcChannel&& o) noexcept;
  ShmIpcChannel& operator=(ShmIpcChannel&& o) noexcept;

  static Result<ShmIpcChannel> create_head(const std::string& shm_name);
  static Result<ShmIpcChannel> attach_worker(const std::string& shm_name);

  // Optionally register peer PID immediately after fork() so pre-attach crashes are detected.
  void set_peer_pid(int32_t pid);
  void close();
  bool peer_dead() const { return peer_dead_; }

  // Head side: enqueue order (blocks with backpressure if ring full) and wait for next FIFO answer.
  // timeout_ms < 0 means wait indefinitely (still wakes immediately on peer crash or channel close).
  Status head_submit(const ShmOrder& ord, int timeout_ms = 30000);
  Result<ShmAnswer> head_wait_answer(int timeout_ms = 30000);

  // Worker side: wait for next FIFO order and enqueue answer (blocks with backpressure if full).
  Result<ShmOrder> worker_wait_order(int timeout_ms = -1);
  Status worker_post_answer(const ShmAnswer& ans, int timeout_ms = 30000);

 private:
  void cleanup();
  Status check_peer_alive();

  std::string shm_name_;
  bool owner_ = false;
  bool peer_dead_ = false;
  int32_t cached_peer_pid_ = 0;
  ShmChannelBlock* blk_ = nullptr;
};

// Minimal UDS handshake helpers so workers register with head before lockstep starts.
Result<int> uds_listen(const std::string& sock_path);
Result<int> uds_accept_one(int listen_fd, int timeout_ms = 30000);
Result<int> uds_connect(const std::string& sock_path);
Status uds_send_str(int fd, const std::string& msg);
Result<std::string> uds_recv_str(int fd, int timeout_ms = 30000);

}  // namespace finfer::runtime
