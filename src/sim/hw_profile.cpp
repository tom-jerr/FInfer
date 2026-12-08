#include "finfer/sim/hw_profile.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>

#include "finfer/core/json.hpp"

namespace finfer {

Result<HwProfile> HwProfile::parse_json_str(std::string_view json_text) {
  auto parsed = parse_json(json_text);
  if (!parsed.ok()) return parsed.status();
  const auto& root = parsed.value();
  if (!root.is_object()) return Status::Error(ErrorCode::InvalidArg, "hw_profile root must be object");

  HwProfile prof;
  if (root.contains("name")) prof.spec.name = root["name"].as_string();
  if (root.contains("vram_gb")) {
    prof.spec.vram_bytes = static_cast<uint64_t>(root["vram_gb"].as_double() * static_cast<double>(1ull << 30));
  }
  if (root.contains("comm_reserve_gb")) {
    prof.spec.comm_reserve_bytes =
        static_cast<uint64_t>(root["comm_reserve_gb"].as_double() * static_cast<double>(1ull << 30));
  }
  if (root.contains("peak_bf16_tflops")) prof.spec.peak_bf16_tflops = root["peak_bf16_tflops"].as_double();
  if (root.contains("peak_fp8_tflops")) prof.spec.peak_fp8_tflops = root["peak_fp8_tflops"].as_double();
  if (root.contains("hbm_bw_gbps")) prof.spec.hbm_bw_gbps = root["hbm_bw_gbps"].as_double();
  if (root.contains("link_bw_gbps")) prof.spec.link_bw_gbps = root["link_bw_gbps"].as_double();
  if (root.contains("link_alpha_us")) prof.spec.link_alpha_us = root["link_alpha_us"].as_double();
  if (root.contains("graph_comm_alpha_us")) {
    prof.spec.graph_comm_alpha_us = root["graph_comm_alpha_us"].as_double();
  }
  if (root.contains("comm_overlap_eff")) {
    prof.spec.comm_overlap_eff = root["comm_overlap_eff"].as_double();
  }
  if (root.contains("eager_launch_us")) prof.spec.eager_launch_us = root["eager_launch_us"].as_double();
  if (root.contains("graph_launch_us")) prof.spec.graph_launch_us = root["graph_launch_us"].as_double();
  if (root.contains("graph_op_launch_us")) prof.spec.graph_op_launch_us = root["graph_op_launch_us"].as_double();
  if (root.contains("compute_eff")) prof.spec.compute_eff = root["compute_eff"].as_double();
  if (root.contains("bw_eff")) prof.spec.bw_eff = root["bw_eff"].as_double();
  if (root.contains("fp8_moe_eff")) prof.spec.fp8_moe_eff = root["fp8_moe_eff"].as_double();
  if (root.contains("host_io_base_us")) prof.spec.host_io_base_us = root["host_io_base_us"].as_double();
  if (root.contains("host_io_bw_gbps")) prof.spec.host_io_bw_gbps = root["host_io_bw_gbps"].as_double();
  if (root.contains("host_ram_gb")) prof.spec.host_ram_gb = root["host_ram_gb"].as_double();

  if (root.contains("calibrated_tables") && root["calibrated_tables"].is_object()) {
    for (const auto& [key, arr] : root["calibrated_tables"].as_object()) {
      if (!arr.is_array()) continue;
      std::vector<CalibPoint> pts;
      for (const auto& item : arr.as_array()) {
        if (!item.is_object()) continue;
        double x = item["x"].as_double();
        double us = item["us"].as_double();
        if (x > 0.0 && us > 0.0) pts.push_back({x, us});
      }
      std::sort(pts.begin(), pts.end(), [](const CalibPoint& a, const CalibPoint& b) { return a.x < b.x; });
      if (!pts.empty()) prof.calibrated_tables[key] = std::move(pts);
    }
  }
  return prof;
}

Result<HwProfile> HwProfile::load_from_json(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) return Status::Error(ErrorCode::IoError, "failed to open hw_profile: " + path);
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return parse_json_str(oss.str());
}

}  // namespace finfer
