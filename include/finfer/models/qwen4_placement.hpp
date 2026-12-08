#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "finfer/core/types.hpp"
#include "finfer/models/qwen4_checkpoint.hpp"

namespace finfer::qwen4 {

struct Span {
  uint64_t begin = 0;
  uint64_t end = 0;
};

struct TensorSlice {
  std::vector<Span> rows;       // packed QKV/GDN conv has 3 spans; ordinary 0/1
  Span cols;                    // {0,0} = all columns
  bool replicated = false;
  bool allreduce_after = false;  // row-parallel linear: reduce partial [T, N]
};

class Qwen4Placement {
 public:
  static Result<Qwen4Placement> build(const Qwen4Config& cfg, uint32_t tp, uint32_t ep);

  TensorSlice slice(const std::string& tensor_name, uint32_t rank) const;
  bool is_local_expert(uint32_t rank, uint32_t expert) const;
  uint32_t local_expert_begin(uint32_t rank) const;
  uint32_t local_expert_end(uint32_t rank) const;

 private:
  Qwen4Config cfg_;
  uint32_t tp_ = 1;
  uint32_t ep_ = 1;
  uint32_t experts_per_rank_ = 0;
};

}  // namespace finfer::qwen4
