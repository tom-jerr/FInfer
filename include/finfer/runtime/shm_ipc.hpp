#pragma once

#include <atomic>
#include <cstdint>
#include <string>

#include "finfer/core/types.hpp"

namespace finfer::runtime {

static constexpr int kIpcMaxTokens = 2048;
static constexpr int kIpcMaxSeqs = 64;

enum class ShmOpCode : uint32_t {
  None = 0,
  ResetSlot = 1,
  Prefill = 2,
  DecodeBatch = 3,
  Shutdown = 4,
};

struct alignas(64) ShmOrder {
  uint64_t step_id = 0;
  ShmOpCode op = ShmOpCode::None;
  int32_t batch_size = 0;       // for DecodeBatch
  int32_t num_tokens = 0;       // for Prefill
  int32_t slot_id = 0;          // for ResetSlot / Prefill
  int32_t start_pos = 0;        // for Prefill
  int32_t slots[kIpcMaxSeqs] = {};
  int32_t positions[kIpcMaxSeqs] = {};
  int32_t token_ids[kIpcMaxTokens] = {};
};

struct alignas(64) ShmAnswer {
  uint64_t step_id = 0;
  int32_t status_code = 0;      // 0 = Ok
  int32_t count = 0;
  double elapsed_us = 0.0;
  int32_t out_tokens[kIpcMaxSeqs] = {};
};

struct ShmChannelBlock {
  alignas(64) std::atomic<uint64_t> order_seq{0};
  alignas(64) std::atomic<uint64_t> answer_seq{0};
  ShmOrder order;
  ShmAnswer answer;
};

// Single-node Head <-> Worker channel over POSIX shared memory + UDS handshake.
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

  // Head side: submit order and wait for worker answer.
  void head_submit(const ShmOrder& ord);
  ShmAnswer head_wait_answer();

  // Worker side: wait for next order and post answer.
  ShmOrder worker_wait_order();
  void worker_post_answer(const ShmAnswer& ans);

 private:
  void cleanup();

  std::string shm_name_;
  bool owner_ = false;
  ShmChannelBlock* blk_ = nullptr;
  uint64_t local_seq_ = 0;
};

// Minimal UDS handshake helpers so workers register with head before lockstep starts.
Result<int> uds_listen(const std::string& sock_path);
Result<int> uds_accept_one(int listen_fd);
Result<int> uds_connect(const std::string& sock_path);
Status uds_send_str(int fd, const std::string& msg);
Result<std::string> uds_recv_str(int fd);

}  // namespace finfer::runtime
