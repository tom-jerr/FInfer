#include <chrono>
#include <iostream>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "test_util.hpp"
#include "finfer/runtime/shm_ipc.hpp"

FINFER_TEST(shm_ipc_two_worker_lockstep_roundtrip) {
  const std::string sock = "/tmp/finfer_test_ipc_" + std::to_string(getpid()) + ".sock";
  auto lfd = finfer::runtime::uds_listen(sock);
  FINFER_CHECK(lfd.ok());

  constexpr int kWorkers = 2;
  std::vector<finfer::runtime::ShmIpcChannel> head_chs;
  std::vector<std::string> shm_names;
  for (int r = 0; r < kWorkers; ++r) {
    std::string name = "/finfer_test_" + std::to_string(getpid()) + "_r" + std::to_string(r);
    shm_names.push_back(name);
    auto ch = finfer::runtime::ShmIpcChannel::create_head(name);
    FINFER_CHECK(ch.ok());
    head_chs.push_back(std::move(ch.value()));
  }

  std::vector<pid_t> pids;
  for (int r = 0; r < kWorkers; ++r) {
    pid_t pid = fork();
    FINFER_CHECK(pid >= 0);
    if (pid == 0) {
      // Child worker process
      auto cfd = finfer::runtime::uds_connect(sock);
      if (!cfd.ok()) _exit(10);
      auto name_res = finfer::runtime::uds_recv_str(cfd.value());
      if (!name_res.ok()) _exit(11);
      auto ch_res = finfer::runtime::ShmIpcChannel::attach_worker(name_res.value());
      if (!ch_res.ok()) _exit(12);
      finfer::runtime::uds_send_str(cfd.value(), "READY");
      ::close(cfd.value());
      auto& ch = ch_res.value();
      while (true) {
        auto ord = ch.worker_wait_order();
        finfer::runtime::ShmAnswer ans{};
        ans.step_id = ord.step_id;
        if (ord.op == finfer::runtime::ShmOpCode::Shutdown) {
          ch.worker_post_answer(ans);
          _exit(0);
        }
        ans.count = ord.batch_size;
        for (int i = 0; i < ord.batch_size; ++i) ans.out_tokens[i] = ord.token_ids[i] + r + 1;
        ch.worker_post_answer(ans);
      }
    }
    pids.push_back(pid);
  }

  // Head UDS handshake with both workers
  for (int r = 0; r < kWorkers; ++r) {
    auto cfd = finfer::runtime::uds_accept_one(lfd.value());
    FINFER_CHECK(cfd.ok());
    FINFER_CHECK(finfer::runtime::uds_send_str(cfd.value(), shm_names[r]).ok());
    auto ack = finfer::runtime::uds_recv_str(cfd.value());
    FINFER_CHECK(ack.ok() && ack.value() == "READY");
    ::close(cfd.value());
  }
  ::close(lfd.value());
  ::unlink(sock.c_str());

  // Measure 100 lockstep rounds across 2 worker processes
  auto t0 = std::chrono::steady_clock::now();
  for (int step = 1; step <= 100; ++step) {
    finfer::runtime::ShmOrder ord{};
    ord.step_id = static_cast<uint64_t>(step);
    ord.op = finfer::runtime::ShmOpCode::DecodeBatch;
    ord.batch_size = 2;
    ord.token_ids[0] = step * 10;
    ord.token_ids[1] = step * 10 + 1;
    // Submit all first (lockstep!), then wait all!
    for (int r = 0; r < kWorkers; ++r) head_chs[r].head_submit(ord);
    for (int r = 0; r < kWorkers; ++r) {
      auto ans = head_chs[r].head_wait_answer();
      FINFER_CHECK_EQ(ans.step_id, static_cast<uint64_t>(step));
      FINFER_CHECK_EQ(ans.count, 2);
      FINFER_CHECK_EQ(ans.out_tokens[0], step * 10 + r + 1);
    }
  }
  double avg_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100.0;
  std::cout << "2-process SHM lockstep avg round-trip: " << avg_us << " us\n";

  // Clean shutdown
  finfer::runtime::ShmOrder bye{};
  bye.op = finfer::runtime::ShmOpCode::Shutdown;
  for (int r = 0; r < kWorkers; ++r) head_chs[r].head_submit(bye);
  for (int r = 0; r < kWorkers; ++r) head_chs[r].head_wait_answer();
  for (pid_t pid : pids) {
    int st = 0;
    waitpid(pid, &st, 0);
    FINFER_CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  }
}
