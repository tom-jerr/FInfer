#include <chrono>
#include <csignal>
#include <iostream>
#include <sys/wait.h>
#include <thread>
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
        auto ord_res = ch.worker_wait_order();
        if (!ord_res.ok()) _exit(0);
        const auto& ord = ord_res.value();
        finfer::runtime::ShmAnswer ans{};
        ans.step_id = ord.step_id;
        if (ord.op == finfer::runtime::ShmOpCode::Shutdown) {
          (void)ch.worker_post_answer(ans);
          _exit(0);
        }
        ans.count = ord.batch_size;
        for (int i = 0; i < ord.batch_size; ++i) ans.out_tokens[i] = ord.token_ids[i] + r + 1;
        if (!ch.worker_post_answer(ans).ok()) _exit(13);
      }
    }
    pids.push_back(pid);
    head_chs[r].set_peer_pid(pid);
  }

  for (int r = 0; r < kWorkers; ++r) {
    auto cfd = finfer::runtime::uds_accept_one(lfd.value(), 5000);
    FINFER_CHECK(cfd.ok());
    FINFER_CHECK(finfer::runtime::uds_send_str(cfd.value(), shm_names[r]).ok());
    auto ack = finfer::runtime::uds_recv_str(cfd.value(), 5000);
    FINFER_CHECK(ack.ok() && ack.value() == "READY");
    ::close(cfd.value());
  }
  ::close(lfd.value());
  ::unlink(sock.c_str());

  auto t0 = std::chrono::steady_clock::now();
  for (int step = 1; step <= 100; ++step) {
    finfer::runtime::ShmOrder ord{};
    ord.step_id = static_cast<uint64_t>(step);
    ord.op = finfer::runtime::ShmOpCode::DecodeBatch;
    ord.batch_size = 2;
    ord.token_ids[0] = step * 10;
    ord.token_ids[1] = step * 10 + 1;
    for (int r = 0; r < kWorkers; ++r) FINFER_CHECK(head_chs[r].head_submit(ord, 5000).ok());
    for (int r = 0; r < kWorkers; ++r) {
      auto ans_res = head_chs[r].head_wait_answer(5000);
      FINFER_CHECK(ans_res.ok());
      const auto& ans = ans_res.value();
      FINFER_CHECK_EQ(ans.step_id, static_cast<uint64_t>(step));
      FINFER_CHECK_EQ(ans.count, 2);
      FINFER_CHECK_EQ(ans.out_tokens[0], step * 10 + r + 1);
    }
  }
  double avg_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100.0;
  std::cout << "2-process SHM lockstep avg round-trip: " << avg_us << " us\n";

  finfer::runtime::ShmOrder bye{};
  bye.op = finfer::runtime::ShmOpCode::Shutdown;
  for (int r = 0; r < kWorkers; ++r) FINFER_CHECK(head_chs[r].head_submit(bye, 5000).ok());
  for (int r = 0; r < kWorkers; ++r) FINFER_CHECK(head_chs[r].head_wait_answer(5000).ok());
  for (pid_t pid : pids) {
    int st = 0;
    waitpid(pid, &st, 0);
    FINFER_CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  }
}

FINFER_TEST(shm_ipc_pipelined_queue_no_overwrite_and_backpressure) {
  const std::string shm = "/finfer_test_pipe_" + std::to_string(getpid());
  auto hch = finfer::runtime::ShmIpcChannel::create_head(shm);
  FINFER_CHECK(hch.ok());

  constexpr int kTotal = 24;  // > kIpcRingCap (16) -> exercises both pipelining and backpressure!
  pid_t pid = fork();
  FINFER_CHECK(pid >= 0);
  if (pid == 0) {
    auto wch = finfer::runtime::ShmIpcChannel::attach_worker(shm);
    if (!wch.ok()) _exit(10);
    // Deliberately pause 15ms so Head fills the queue before Worker starts draining.
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    for (int i = 1; i <= kTotal; ++i) {
      auto ord = wch.value().worker_wait_order(5000);
      if (!ord.ok()) _exit(11);
      finfer::runtime::ShmAnswer ans{};
      ans.step_id = ord.value().step_id;
      ans.count = 1;
      ans.out_tokens[0] = ord.value().token_ids[0] * 3;
      if (!wch.value().worker_post_answer(ans, 5000).ok()) _exit(12);
    }
    _exit(0);
  }
  hch.value().set_peer_pid(pid);

  // Submit first 12 orders back-to-back without waiting, then drain/submit the remaining 12!
  for (int i = 1; i <= 12; ++i) {
    finfer::runtime::ShmOrder ord{};
    ord.step_id = static_cast<uint64_t>(i);
    ord.op = finfer::runtime::ShmOpCode::DecodeBatch;
    ord.token_ids[0] = i;
    FINFER_CHECK(hch.value().head_submit(ord, 5000).ok());
  }
  // Concurrent producer thread pushes orders 13..24 (exceeds ring cap 16 -> tests backpressure) while main drains.
  std::thread drain([&]() {
    for (int i = 1; i <= kTotal; ++i) {
      auto ans = hch.value().head_wait_answer(5000);
      FINFER_CHECK(ans.ok());
      FINFER_CHECK_EQ(ans.value().step_id, static_cast<uint64_t>(i));
      FINFER_CHECK_EQ(ans.value().out_tokens[0], i * 3);
    }
  });
  for (int i = 13; i <= kTotal; ++i) {
    finfer::runtime::ShmOrder ord{};
    ord.step_id = static_cast<uint64_t>(i);
    ord.op = finfer::runtime::ShmOpCode::DecodeBatch;
    ord.token_ids[0] = i;
    FINFER_CHECK(hch.value().head_submit(ord, 5000).ok());
  }
  drain.join();
  int st = 0;
  waitpid(pid, &st, 0);
  FINFER_CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
}

FINFER_TEST(shm_ipc_worker_crash_detected_fast) {
  const std::string shm = "/finfer_test_crash_" + std::to_string(getpid());
  auto hch = finfer::runtime::ShmIpcChannel::create_head(shm);
  FINFER_CHECK(hch.ok());

  pid_t pid = fork();
  FINFER_CHECK(pid >= 0);
  if (pid == 0) {
    auto wch = finfer::runtime::ShmIpcChannel::attach_worker(shm);
    if (!wch.ok()) _exit(10);
    auto ord = wch.value().worker_wait_order(5000);
    (void)ord;
    // Simulate sudden OOM / SIGKILL crash without posting answer!
    ::raise(SIGKILL);
    _exit(99);
  }
  hch.value().set_peer_pid(pid);

  finfer::runtime::ShmOrder ord{};
  ord.step_id = 1;
  ord.op = finfer::runtime::ShmOpCode::Prefill;
  FINFER_CHECK(hch.value().head_submit(ord, 5000).ok());

  auto t0 = std::chrono::steady_clock::now();
  auto ans = hch.value().head_wait_answer(5000);  // 5s timeout, but MUST fail fast on SIGKILL!
  auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
  FINFER_CHECK(!ans.ok());
  FINFER_CHECK_EQ(ans.status().code, finfer::ErrorCode::IoError);
  FINFER_CHECK(hch.value().peer_dead());
  FINFER_CHECK(elapsed_ms < 500);
}

FINFER_TEST(shm_ipc_stalled_worker_times_out) {
  const std::string shm = "/finfer_test_to_" + std::to_string(getpid());
  auto hch = finfer::runtime::ShmIpcChannel::create_head(shm);
  FINFER_CHECK(hch.ok());

  pid_t pid = fork();
  FINFER_CHECK(pid >= 0);
  if (pid == 0) {
    auto wch = finfer::runtime::ShmIpcChannel::attach_worker(shm);
    if (!wch.ok()) _exit(10);
    // Alive but stalled (never posts answer) until Head closes channel.
    auto ord = wch.value().worker_wait_order(5000);
    (void)ord;
    auto ord2 = wch.value().worker_wait_order(5000);
    (void)ord2;
    _exit(0);
  }
  hch.value().set_peer_pid(pid);

  finfer::runtime::ShmOrder ord{};
  ord.step_id = 1;
  ord.op = finfer::runtime::ShmOpCode::DecodeBatch;
  FINFER_CHECK(hch.value().head_submit(ord, 5000).ok());

  auto t0 = std::chrono::steady_clock::now();
  auto ans = hch.value().head_wait_answer(80);
  auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
  FINFER_CHECK(!ans.ok());
  FINFER_CHECK_EQ(ans.status().code, finfer::ErrorCode::Timeout);
  FINFER_CHECK(elapsed_ms >= 60 && elapsed_ms < 500);

  // Closing Head channel must wake Worker cleanly without hanging!
  hch.value().close();
  int st = 0;
  waitpid(pid, &st, 0);
  FINFER_CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
}
