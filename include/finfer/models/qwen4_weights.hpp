#pragma once

#include <map>
#include <memory>
#include <string>

#include "finfer/core/types.hpp"
#include "finfer/hal/cuda_backend.hpp"
#include "finfer/models/qwen4_checkpoint.hpp"
#include "finfer/models/qwen4_gdn.hpp"
#include "finfer/models/qwen4_placement.hpp"

namespace finfer::qwen4 {

// Device-resident weights for one TP/EP rank. Dense tensors hold the local
// slice from Qwen4Placement; replicated tensors hold the full tensor; routed
// experts exist only for the rank's contiguous expert range. The host-resident
// n-gram table and the MTP head are not loaded here.
struct Qwen4RankWeights {
  static Result<std::unique_ptr<Qwen4RankWeights>> load(
      const Qwen4Checkpoint& ckpt, const Qwen4Placement& placement,
      uint32_t rank, int device_id);

  const cuda::CudaBuffer& tensor(const std::string& name) const;
  const GdnLayerWeights& gdn(uint32_t layer) const;

 private:
  std::map<std::string, cuda::CudaBuffer> tensors_;
  std::map<uint32_t, GdnLayerWeights> gdn_layers_;
  std::map<std::string, const cuda::CudaBuffer*> all_;
};

}  // namespace finfer::qwen4
