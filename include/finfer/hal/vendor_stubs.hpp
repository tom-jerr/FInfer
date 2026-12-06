#pragma once

#include <string>

#include "finfer/hal/device_backend.hpp"

namespace finfer {

// Non-CUDA HAL contract skeletons (Phase 2 interface parity for AMD ROCm & Huawei Ascend CANN).
// Enforces fixed non-VMM arenas and IKernelImpl::prepare() host-tiling contracts at compile time.
class RocmBackendStub final : public IDeviceBackend {
 public:
  std::string name() const override { return "rocm-stub"; }
  Result<std::vector<RankAnswer>> execute_step(const StepPlan&) override {
    return Status::Error(ErrorCode::NotSupported, "ROCm hardware/HIP SDK not attached on this host");
  }
};

class AscendBackendStub final : public IDeviceBackend {
 public:
  std::string name() const override { return "ascend-cann-stub"; }
  Result<std::vector<RankAnswer>> execute_step(const StepPlan&) override {
    return Status::Error(ErrorCode::NotSupported, "Ascend NPU/CANN SDK not attached on this host");
  }
};

}  // namespace finfer
