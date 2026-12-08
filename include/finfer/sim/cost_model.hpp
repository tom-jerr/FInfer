#pragma once

#include <map>
#include <string>

#include "finfer/graph/model_graph.hpp"
#include "finfer/sim/hw_profile.hpp"

namespace finfer {

struct OpTimeEstimate {
  double total_us = 0.0;
  double compute_us = 0.0;
  double mem_us = 0.0;
  double comm_us = 0.0;
  double io_us = 0.0;  // pinned-host gather + H2D over PCIe (e.g. PLE n-gram lookup)
  bool used_calibration = false;
  // Raw traffic and physical (100% eff, no launch) ceilings for roofline reporting.
  double flops = 0.0;
  double bytes = 0.0;
  uint64_t host_bytes = 0;
  double l1_compute_us = 0.0;
  double l1_mem_us = 0.0;
};

struct ProgramTimeEstimate {
  double total_us = 0.0;
  double compute_us = 0.0;
  double comm_us = 0.0;
  double io_us = 0.0;
  double overlapped_us = 0.0;
  double l1_compute_us = 0.0;
  double l1_mem_us = 0.0;
  double l2_us = 0.0;  // per-op max(compute, mem), no launch/comm/IO overhead
  std::map<std::string, double> op_us;
};

class CostModel {
 public:
  explicit CostModel(HwProfile profile, double moe_imbalance_gamma = 1.2)
      : profile_(std::move(profile)), moe_gamma_(moe_imbalance_gamma) {}

  const HwProfile& profile() const { return profile_; }
  OpTimeEstimate estimate_op_us(const OpNode& op, const ShapeCtx& ctx, bool graph_mode) const;
  ProgramTimeEstimate estimate_program_us(const ProgramSpec& prog, const ShapeCtx& ctx) const;
  double estimate_pool_act_us(const PoolAct& act) const;

 private:
  bool try_interpolate(const std::string& key, double x, double& out_us) const;

  HwProfile profile_;
  double moe_gamma_ = 1.2;
};

}  // namespace finfer
