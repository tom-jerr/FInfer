#include "finfer/runtime/shm_ipc.hpp"

#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>

namespace finfer::runtime {

ShmIpcChannel::~ShmIpcChannel() { cleanup(); }

ShmIpcChannel::ShmIpcChannel(ShmIpcChannel&& o) noexcept
    : shm_name_(std::move(o.shm_name_)), owner_(o.owner_), blk_(o.blk_), local_seq_(o.local_seq_) {
  o.blk_ = nullptr;
  o.owner_ = false;
}

ShmIpcChannel& ShmIpcChannel::operator=(ShmIpcChannel&& o) noexcept {
  if (this != &o) {
    cleanup();
    shm_name_ = std::move(o.shm_name_);
    owner_ = o.owner_;
    blk_ = o.blk_;
    local_seq_ = o.local_seq_;
    o.blk_ = nullptr;
    o.owner_ = false;
  }
  return *this;
}

void ShmIpcChannel::cleanup() {
  if (blk_ && blk_ != MAP_FAILED) munmap(blk_, sizeof(ShmChannelBlock));
  if (owner_ && !shm_name_.empty()) shm_unlink(shm_name_.c_str());
  blk_ = nullptr;
  owner_ = false;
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
  ShmIpcChannel ch;
  ch.shm_name_ = shm_name;
  ch.owner_ = false;
  ch.blk_ = static_cast<ShmChannelBlock*>(ptr);
  return ch;
}

void ShmIpcChannel::head_submit(const ShmOrder& ord) {
  blk_->order = ord;
  ++local_seq_;
  blk_->order_seq.store(local_seq_, std::memory_order_release);
}

ShmAnswer ShmIpcChannel::head_wait_answer() {
  int spins = 0;
  while (blk_->answer_seq.load(std::memory_order_acquire) < local_seq_) {
    if (++spins > 2000) std::this_thread::yield();
  }
  return blk_->answer;
}

ShmOrder ShmIpcChannel::worker_wait_order() {
  uint64_t next = local_seq_ + 1;
  int spins = 0;
  while (blk_->order_seq.load(std::memory_order_acquire) < next) {
    if (++spins > 2000) std::this_thread::yield();
  }
  local_seq_ = next;
  return blk_->order;
}

void ShmIpcChannel::worker_post_answer(const ShmAnswer& ans) {
  blk_->answer = ans;
  blk_->answer_seq.store(local_seq_, std::memory_order_release);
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

Result<int> uds_accept_one(int listen_fd) {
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

Result<std::string> uds_recv_str(int fd) {
  uint32_t len = 0;
  if (::recv(fd, &len, 4, MSG_WAITALL) != 4 || len > (1u << 20)) {
    return Status::Error(ErrorCode::IoError, "uds recv len failed");
  }
  std::string out(len, '\0');
  if (len > 0 && ::recv(fd, out.data(), len, MSG_WAITALL) != static_cast<ssize_t>(len)) {
    return Status::Error(ErrorCode::IoError, "uds recv body failed");
  }
  return out;
}

}  // namespace finfer::runtime
