#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "finfer/hal/device_backend.hpp"
#include "finfer/sim/cost_model.hpp"

namespace finfer {

struct WorkloadBucket {
  std::string program_id;
  BatchMode mode = BatchMode::DecodeStep;
  uint32_t groups = 1;
  uint32_t rows = 1;
  uint32_t mean_context = 0;
  uint64_t weight = 0;
};

class SimBackend final : public IDeviceBackend {
 public:
  SimBackend(VerifiedPlan plan, CostModel cost_model);

  std::string name() const override { return "sim:" + cost_model_.profile().spec.name; }
  Result<std::vector<RankAnswer>> execute_step(const StepPlan& plan) override;

  const std::map<std::string, double>& op_gpu_seconds() const { return op_gpu_seconds_; }
  std::vector<WorkloadBucket> workload_buckets() const;
  double last_step_us() const { return last_step_us_; }
  const std::vector<double>& last_rank_us() const { return last_rank_us_; }

 private:
  struct BucketAccum {
    uint64_t count = 0;
    uint64_t context_sum = 0;
  };
  using BucketKey = std::tuple<std::string, int, uint32_t, uint32_t, uint32_t>;

  VerifiedPlan plan_;
  CostModel cost_model_;
  double last_step_us_ = 0.0;
  std::vector<double> last_rank_us_;
  std::map<std::string, double> op_gpu_seconds_;
  std::map<BucketKey, BucketAccum> buckets_;
};

}  // namespace finfer
