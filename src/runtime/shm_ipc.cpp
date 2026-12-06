#include "finfer/runtime/shm_ipc.hpp"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <sys/epoll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace finfer::runtime {
namespace {

using Clock = std::chrono::steady_clock;

Status wait_fd_readable(int fd, int timeout_ms, const char* op) {
  int epfd = ::epoll_create1(EPOLL_CLOEXEC);
  if (epfd < 0) return Status::Error(ErrorCode::IoError, std::string(op) + " epoll_create1 failed");
  epoll_event ev{};
  ev.events = EPOLLIN;
  ev.data.fd = fd;
  if (::epoll_ctl(epfd, EPOLL_CTL_ADD, fd, &ev) != 0) {
    ::close(epfd);
    return Status::Error(ErrorCode::IoError, std::string(op) + " epoll_ctl failed");
  }
  auto deadline = (timeout_ms >= 0) ? (Clock::now() + std::chrono::milliseconds(timeout_ms))
                                    : Clock::time_point::max();
  while (true) {
    int rem = -1;
    if (timeout_ms >= 0) {
      auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
      if (ms <= 0) {
        ::close(epfd);
        return Status::Error(ErrorCode::Timeout, std::string(op) + " timed out");
      }
      rem = static_cast<int>(ms);
    }
    epoll_event out_ev{};
    int r = ::epoll_wait(epfd, &out_ev, 1, rem);
    if (r > 0) {
      ::close(epfd);
      return Status::Ok();
    }
    if (r == 0) {
      ::close(epfd);
      return Status::Error(ErrorCode::Timeout, std::string(op) + " timed out");
    }
    if (errno == EINTR) continue;
    int err = errno;
    ::close(epfd);
    return Status::Error(ErrorCode::IoError, std::string(op) + " epoll_wait failed: " + std::strerror(err));
  }
}

}  // namespace

ShmIpcChannel::~ShmIpcChannel() { cleanup(); }

ShmIpcChannel::ShmIpcChannel(ShmIpcChannel&& o) noexcept
    : shm_name_(std::move(o.shm_name_)),
      owner_(o.owner_),
      peer_dead_(o.peer_dead_),
      cached_peer_pid_(o.cached_peer_pid_),
      blk_(o.blk_) {
  o.blk_ = nullptr;
  o.owner_ = false;
  o.peer_dead_ = false;
  o.cached_peer_pid_ = 0;
}

ShmIpcChannel& ShmIpcChannel::operator=(ShmIpcChannel&& o) noexcept {
  if (this != &o) {
    cleanup();
    shm_name_ = std::move(o.shm_name_);
    owner_ = o.owner_;
    peer_dead_ = o.peer_dead_;
    cached_peer_pid_ = o.cached_peer_pid_;
    blk_ = o.blk_;
    o.blk_ = nullptr;
    o.owner_ = false;
    o.peer_dead_ = false;
    o.cached_peer_pid_ = 0;
  }
  return *this;
}

void ShmIpcChannel::close() {
  if (blk_ && blk_ != MAP_FAILED) {
    blk_->closed.store(1, std::memory_order_release);
  }
}

void ShmIpcChannel::cleanup() {
  close();
  if (blk_ && blk_ != MAP_FAILED) munmap(blk_, sizeof(ShmChannelBlock));
  if (owner_ && !shm_name_.empty()) shm_unlink(shm_name_.c_str());
  blk_ = nullptr;
  owner_ = false;
}

void ShmIpcChannel::set_peer_pid(int32_t pid) {
  cached_peer_pid_ = pid;
  if (blk_ && owner_ && pid > 0) {
    blk_->worker_pid.store(pid, std::memory_order_release);
  }
}

Result<ShmIpcChannel> ShmIpcChannel::create_head(const std::string& shm_name) {
  shm_unlink(shm_name.c_str());
  int fd = shm_open(shm_name.c_str(), O_CREAT | O_RDWR | O_EXCL, 0600);
  if (fd < 0) return Status::Error(ErrorCode::IoError, "shm_open create failed: " + shm_name);
  if (ftruncate(fd, sizeof(ShmChannelBlock)) != 0) {
    ::close(fd);
    shm_unlink(shm_name.c_str());
    return Status::Error(ErrorCode::IoError, "ftruncate shm failed");
  }
  void* ptr = mmap(nullptr, sizeof(ShmChannelBlock), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  ::close(fd);
  if (ptr == MAP_FAILED) {
    shm_unlink(shm_name.c_str());
    return Status::Error(ErrorCode::IoError, "mmap shm failed");
  }
  auto* blk = new (ptr) ShmChannelBlock();
  blk->head_pid.store(static_cast<int32_t>(getpid()), std::memory_order_release);
  ShmIpcChannel ch;
  ch.shm_name_ = shm_name;
  ch.owner_ = true;
  ch.blk_ = blk;
  return ch;
}

Result<ShmIpcChannel> ShmIpcChannel::attach_worker(const std::string& shm_name) {
  int fd = shm_open(shm_name.c_str(), O_RDWR, 0600);
  if (fd < 0) return Status::Error(ErrorCode::IoError, "shm_open attach failed: " + shm_name);
  void* ptr = mmap(nullptr, sizeof(ShmChannelBlock), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  ::close(fd);
  if (ptr == MAP_FAILED) return Status::Error(ErrorCode::IoError, "mmap worker shm failed");
  auto* blk = static_cast<ShmChannelBlock*>(ptr);
  blk->worker_pid.store(static_cast<int32_t>(getpid()), std::memory_order_release);
  ShmIpcChannel ch;
  ch.shm_name_ = shm_name;
  ch.owner_ = false;
  ch.blk_ = blk;
  ch.cached_peer_pid_ = blk->head_pid.load(std::memory_order_acquire);
  return ch;
}

Status ShmIpcChannel::check_peer_alive() {
  if (!blk_) return Status::Error(ErrorCode::InvalidArg, "shm channel not initialized");
  if (peer_dead_) return Status::Error(ErrorCode::IoError, "ipc peer already dead");
  if (blk_->closed.load(std::memory_order_acquire) != 0) {
    peer_dead_ = true;
    return Status::Error(ErrorCode::IoError, "ipc channel closed by peer");
  }
  int32_t pid = cached_peer_pid_;
  if (pid <= 0) {
    pid = owner_ ? blk_->worker_pid.load(std::memory_order_acquire)
                 : blk_->head_pid.load(std::memory_order_acquire);
    if (pid > 0) cached_peer_pid_ = pid;
  }
  if (pid <= 0) return Status::Ok();

  if (owner_) {
    // Check child process first via waitpid(WNOHANG) so zombies are detected and reaped immediately.
    int st = 0;
    pid_t r = ::waitpid(static_cast<pid_t>(pid), &st, WNOHANG);
    if (r == static_cast<pid_t>(pid)) {
      peer_dead_ = true;
      blk_->closed.store(1, std::memory_order_release);
      if (WIFSIGNALED(st)) {
        return Status::Error(ErrorCode::IoError, "worker crashed with signal " + std::to_string(WTERMSIG(st)));
      }
      return Status::Error(ErrorCode::IoError, "worker exited unexpectedly with status " + std::to_string(WEXITSTATUS(st)));
    }
    if (r == 0) return Status::Ok();
    // ECHILD: peer is not our direct child (e.g. thread or external process) -> fallback to kill(0).
    if (errno != ECHILD) return Status::Ok();
  }
  if (::kill(static_cast<pid_t>(pid), 0) != 0 && errno == ESRCH) {
    peer_dead_ = true;
    blk_->closed.store(1, std::memory_order_release);
    return Status::Error(ErrorCode::IoError, owner_ ? "worker process vanished" : "head process vanished");
  }
  return Status::Ok();
}

namespace {

// Fast spin -> yield (keeps ~3us lockstep latency) -> low-CPU sleep with periodic liveness & timeout checks.
template <typename ReadyFn, typename LivenessFn>
Status wait_until(ReadyFn&& ready, LivenessFn&& check_alive, int timeout_ms, const char* what) {
  for (int spin = 0; spin < 4000; ++spin) {
    if (ready()) return Status::Ok();
  }
  auto start = Clock::now();
  int poll_cnt = 0;
  while (!ready()) {
    if ((poll_cnt & 15) == 0) {
      if (auto s = check_alive(); !s.ok()) {
        if (ready()) return Status::Ok();
        return s;
      }
      if (timeout_ms >= 0) {
        auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
        if (elapsed_ms >= timeout_ms) {
          return Status::Error(ErrorCode::Timeout, std::string(what) + " timed out after " +
                                                       std::to_string(timeout_ms) + "ms");
        }
      }
    }
    if (poll_cnt++ < 128) {
      std::this_thread::yield();
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  return Status::Ok();
}

}  // namespace

Status ShmIpcChannel::head_submit(const ShmOrder& ord, int timeout_ms) {
  if (!blk_) return Status::Error(ErrorCode::InvalidArg, "shm channel not initialized");
  if (peer_dead_ || blk_->closed.load(std::memory_order_acquire) != 0) {
    peer_dead_ = true;
    return Status::Error(ErrorCode::IoError, "ipc channel closed or worker dead");
  }
  const uint64_t head = blk_->order_head.load(std::memory_order_relaxed);
  auto st = wait_until(
      [&]() { return (head - blk_->order_tail.load(std::memory_order_acquire)) < kIpcRingCap; },
      [&]() { return check_peer_alive(); }, timeout_ms, "head_submit");
  if (!st.ok()) return st;
  blk_->orders[head & kIpcRingMask] = ord;
  blk_->order_head.store(head + 1, std::memory_order_release);
  return Status::Ok();
}

Result<ShmAnswer> ShmIpcChannel::head_wait_answer(int timeout_ms) {
  if (!blk_) return Status::Error(ErrorCode::InvalidArg, "shm channel not initialized");
  const uint64_t tail = blk_->answer_tail.load(std::memory_order_relaxed);
  auto st = wait_until(
      [&]() { return blk_->answer_head.load(std::memory_order_acquire) > tail; },
      [&]() { return check_peer_alive(); }, timeout_ms, "head_wait_answer");
  if (!st.ok()) return st;
  ShmAnswer ans = blk_->answers[tail & kIpcRingMask];
  blk_->answer_tail.store(tail + 1, std::memory_order_release);
  return ans;
}

Result<ShmOrder> ShmIpcChannel::worker_wait_order(int timeout_ms) {
  if (!blk_) return Status::Error(ErrorCode::InvalidArg, "shm channel not initialized");
  const uint64_t tail = blk_->order_tail.load(std::memory_order_relaxed);
  auto st = wait_until(
      [&]() { return blk_->order_head.load(std::memory_order_acquire) > tail; },
      [&]() { return check_peer_alive(); }, timeout_ms, "worker_wait_order");
  if (!st.ok()) return st;
  ShmOrder ord = blk_->orders[tail & kIpcRingMask];
  blk_->order_tail.store(tail + 1, std::memory_order_release);
  return ord;
}

Status ShmIpcChannel::worker_post_answer(const ShmAnswer& ans, int timeout_ms) {
  if (!blk_) return Status::Error(ErrorCode::InvalidArg, "shm channel not initialized");
  if (peer_dead_ || blk_->closed.load(std::memory_order_acquire) != 0) {
    peer_dead_ = true;
    return Status::Error(ErrorCode::IoError, "ipc channel closed or head dead");
  }
  const uint64_t head = blk_->answer_head.load(std::memory_order_relaxed);
  auto st = wait_until(
      [&]() { return (head - blk_->answer_tail.load(std::memory_order_acquire)) < kIpcRingCap; },
      [&]() { return check_peer_alive(); }, timeout_ms, "worker_post_answer");
  if (!st.ok()) return st;
  blk_->answers[head & kIpcRingMask] = ans;
  blk_->answer_head.store(head + 1, std::memory_order_release);
  return Status::Ok();
}

Result<int> uds_listen(const std::string& sock_path) {
  ::unlink(sock_path.c_str());
  int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) return Status::Error(ErrorCode::IoError, "uds socket() failed");
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
  if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(fd, 16) != 0) {
    ::close(fd);
    return Status::Error(ErrorCode::IoError, "uds bind/listen failed: " + sock_path);
  }
  return fd;
}

Result<int> uds_accept_one(int listen_fd, int timeout_ms) {
  if (auto s = wait_fd_readable(listen_fd, timeout_ms, "uds_accept_one"); !s.ok()) return s;
  int cfd = ::accept(listen_fd, nullptr, nullptr);
  if (cfd < 0) return Status::Error(ErrorCode::IoError, "uds accept failed");
  return cfd;
}

Result<int> uds_connect(const std::string& sock_path) {
  int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) return Status::Error(ErrorCode::IoError, "uds client socket failed");
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
  for (int attempt = 0; attempt < 100; ++attempt) {
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) return fd;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ::close(fd);
  return Status::Error(ErrorCode::IoError, "uds connect timed out: " + sock_path);
}

Status uds_send_str(int fd, const std::string& msg) {
  uint32_t len = static_cast<uint32_t>(msg.size());
  if (::send(fd, &len, 4, 0) != 4 || (len > 0 && ::send(fd, msg.data(), len, 0) != static_cast<ssize_t>(len))) {
    return Status::Error(ErrorCode::IoError, "uds send failed");
  }
  return Status::Ok();
}

Result<std::string> uds_recv_str(int fd, int timeout_ms) {
  if (auto s = wait_fd_readable(fd, timeout_ms, "uds_recv_str"); !s.ok()) return s;
  uint32_t len = 0;
  if (::recv(fd, &len, 4, MSG_WAITALL) != 4 || len > (1u << 20)) {
    return Status::Error(ErrorCode::IoError, "uds recv len failed");
  }
  std::string out(len, '\0');
  if (len > 0) {
    if (auto s = wait_fd_readable(fd, timeout_ms, "uds_recv_body"); !s.ok()) return s;
    if (::recv(fd, out.data(), len, MSG_WAITALL) != static_cast<ssize_t>(len)) {
      return Status::Error(ErrorCode::IoError, "uds recv body failed");
    }
  }
  return out;
}

}  // namespace finfer::runtime
