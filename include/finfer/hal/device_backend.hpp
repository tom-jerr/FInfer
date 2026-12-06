#pragma once

#include <string>
#include <vector>

#include "finfer/core/types.hpp"

namespace finfer {

// Pure backend boundary shared by SimBackend (CPU) and Phase 2 AccelBackends (CUDA/ROCm/Ascend).
class IDeviceBackend {
 public:
  virtual ~IDeviceBackend() = default;
  virtual std::string name() const = 0;
  virtual Result<std::vector<RankAnswer>> execute_step(const StepPlan& plan) = 0;
};

}  // namespace finfer
