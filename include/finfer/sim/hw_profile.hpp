#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "finfer/core/types.hpp"

namespace finfer {

struct HwSpec {
  std::string name = "generic";
  uint64_t vram_bytes = 24ull * (1ull << 30);
  uint64_t comm_reserve_bytes = 1ull * (1ull << 30);
  double peak_bf16_tflops = 165.0;
  double peak_fp8_tflops = 330.0;
  double hbm_bw_gbps = 1008.0;
  double link_bw_gbps = 25.0;
  double link_alpha_us = 12.0;
  double graph_comm_alpha_us = 0.0;     // optional CUDA-graph collective alpha (0 -> link_alpha_us)
  double comm_overlap_eff = 0.80;       // measured GPU-side comm-compute overlap efficiency [0, 1]
  double eager_launch_us = 6.0;
  double graph_launch_us = 15.0;
  double graph_op_launch_us = 0.0;  // optional per-op graph/inter-kernel tax (calibrated)
  double compute_eff = 0.65;
  double bw_eff = 0.78;
  double fp8_moe_eff = 1.0;         // optional MoE FP8 grouped-GEMM kernel efficiency multiplier
  // Pinned-host embedding lookup (e.g. Qwen4 PLE n-gram table): gather latency + PCIe H2D.
  double host_io_base_us = 0.0;
  double host_io_bw_gbps = 0.0;
  double host_ram_gb = 0.0;         // 0 = unknown/unbounded
};

struct CalibPoint {
  double x = 0.0;   // primary scaling key (tokens, kv_tokens_sum, or comm_bytes)
  double us = 0.0;  // measured microsecond duration per op call
};

struct HwProfile {
  HwSpec spec;
  // Keyed by "<op_kind>:<dtype>" or "<op_kind>". Points sorted ascending by x.
  std::map<std::string, std::vector<CalibPoint>> calibrated_tables;

  static HwProfile from_analytical_spec(HwSpec spec) { return HwProfile{std::move(spec), {}}; }
  static Result<HwProfile> load_from_json(const std::string& path);
  static Result<HwProfile> parse_json_str(std::string_view json_text);
};

}  // namespace finfer
