#pragma once

#include <cstdint>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace finfer {

enum class ErrorCode {
  Ok = 0,
  InvalidArg,
  Busy,
  ExceedsPool,
  VerifyFailed,
  IoError,
  NotSupported,
  Timeout,
};

inline std::ostream& operator<<(std::ostream& os, ErrorCode c) {
  switch (c) {
    case ErrorCode::Ok: return os << "Ok";
    case ErrorCode::InvalidArg: return os << "InvalidArg";
    case ErrorCode::Busy: return os << "Busy";
    case ErrorCode::ExceedsPool: return os << "ExceedsPool";
    case ErrorCode::VerifyFailed: return os << "VerifyFailed";
    case ErrorCode::IoError: return os << "IoError";
    case ErrorCode::NotSupported: return os << "NotSupported";
    case ErrorCode::Timeout: return os << "Timeout";
  }
  return os << "Unknown";
}

struct Status {
  ErrorCode code = ErrorCode::Ok;
  std::string message;

  bool ok() const { return code == ErrorCode::Ok; }
  static Status Ok() { return {}; }
  static Status Error(ErrorCode c, std::string msg) { return {c, std::move(msg)}; }
};

template <typename T>
class Result {
 public:
  Result(T v) : data_(std::move(v)) {}
  Result(Status s) : data_(std::move(s)) {}

  bool ok() const { return std::holds_alternative<T>(data_); }
  const T& value() const { return std::get<T>(data_); }
  T& value() { return std::get<T>(data_); }
  Status status() const {
    return ok() ? Status::Ok() : std::get<Status>(data_);
  }

 private:
  std::variant<T, Status> data_;
};

enum class DType {
  BF16,
  FP16,
  FP32,
  FP8E4M3,
  FP8E5M2,
  MXFP4,
  I32,
  I64,
  U8,
  I8,
};

inline const char* dtype_name(DType dt) {
  switch (dt) {
    case DType::BF16: return "bf16";
    case DType::FP16: return "fp16";
    case DType::FP32: return "fp32";
    case DType::FP8E4M3: return "fp8e4m3";
    case DType::FP8E5M2: return "fp8e5m2";
    case DType::MXFP4: return "mxfp4";
    case DType::I32: return "i32";
    case DType::I64: return "i64";
    case DType::U8: return "u8";
    case DType::I8: return "i8";
  }
  return "unknown";
}

inline uint64_t tensor_bytes(DType dt, uint64_t n) {
  switch (dt) {
    case DType::BF16:
    case DType::FP16: return n * 2;
    case DType::FP32:
    case DType::I32: return n * 4;
    case DType::I64: return n * 8;
    case DType::FP8E4M3:
    case DType::FP8E5M2:
    case DType::U8:
    case DType::I8: return n;
    case DType::MXFP4:
      // OCP MXFP4: 4-bit E2M1 payload + 1-byte E8M0 scale per 32 elements.
      return (n + 1) / 2 + (n + 31) / 32;
  }
  return 0;
}

enum class StateKind { Paged, PerSeqSlot };

struct StateDesc {
  std::string name;
  StateKind kind = StateKind::Paged;
  uint64_t bytes_per_unit = 0;  // bytes_per_token for Paged; bytes_per_seq for PerSeqSlot
  uint32_t page_tokens = 16;    // only used for Paged

  static StateDesc paged(std::string name, uint64_t bytes_per_token, uint32_t page_tokens) {
    return {std::move(name), StateKind::Paged, bytes_per_token, page_tokens};
  }
  static StateDesc per_seq_slot(std::string name, uint64_t bytes_per_seq) {
    return {std::move(name), StateKind::PerSeqSlot, bytes_per_seq, 0};
  }

  Status validate() const {
    if (name.empty()) return Status::Error(ErrorCode::InvalidArg, "state name empty");
    if (bytes_per_unit == 0) return Status::Error(ErrorCode::InvalidArg, "state bytes_per_unit must be > 0");
    if (kind == StateKind::Paged && page_tokens == 0) {
      return Status::Error(ErrorCode::InvalidArg, "paged state page_tokens must be > 0");
    }
    return Status::Ok();
  }
};

enum class PoolActKind { ZeroSlot, CopyPartialPage, CopySlot, FreePages, FreeSlot };

struct PoolAct {
  PoolActKind kind = PoolActKind::ZeroSlot;
  uint32_t src_id = 0;
  uint32_t dst_id = 0;
  uint32_t valid_tokens = 0;  // for CopyPartialPage
  uint64_t bytes = 0;         // estimated copy/zero bytes for SimBackend
};

enum class BatchMode { ChunkedPrefill, DecodeStep };

struct Request {
  uint64_t id = 0;
  uint64_t session_id = 0;
  uint32_t prompt_tokens = 0;
  uint32_t max_new_tokens = 1;
  uint32_t history_boundary_tokens = 0;  // 0 means no explicit mid-prompt recurrent checkpoint
  std::vector<uint64_t> block_hashes;
};

struct ScheduledSeq {
  uint64_t request_id = 0;
  uint32_t rows = 1;      // tokens processed this step (v1 decode == 1; prefill == chunk len)
  uint32_t ctx_len = 0;   // total context length including this step's rows
  bool valid = true;      // false for dummy pad rows
};

struct RankOrder {
  uint32_t rank = 0;
  std::string program_id;  // "prefill" or "decode"
  BatchMode mode = BatchMode::DecodeStep;
  uint32_t active_seqs = 0;
  uint32_t active_rows = 0;
  uint32_t padded_rows = 0;   // bucketed rows (or >=1 dummy pad row for idle DP rank)
  uint32_t max_ctx_len = 0;
  uint64_t kv_tokens_sum = 0;
  uint32_t spec_rows = 1;     // reserved for v2 MTP/speculative decoding; always 1 in v1
  std::vector<PoolAct> acts = {};
  std::vector<ScheduledSeq> seqs = {};
};

struct StepPlan {
  uint64_t step_id = 0;
  BatchMode mode = BatchMode::DecodeStep;
  std::string program_id;
  std::vector<RankOrder> rank_orders;
};

struct EmittedToken {
  uint64_t request_id = 0;
  uint32_t accepted_rows = 1;  // always 1 in v1
  bool finished = false;
};

struct RankAnswer {
  uint32_t rank = 0;
  uint64_t step_id = 0;
  double elapsed_us = 0.0;
  std::vector<EmittedToken> emitted;
};

}  // namespace finfer
