#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "finfer/core/scheduler.hpp"
#include "finfer/sim/sim_backend.hpp"

namespace finfer {

struct TraceRequest {
  uint64_t id = 0;
  uint64_t arrival_us = 0;
  uint64_t session_id = 0;
  uint32_t prompt_tokens = 0;
  uint32_t output_tokens = 1;
  uint32_t history_boundary_tokens = 0;
  std::vector<uint64_t> block_hashes;
};

struct SimReport {
  uint64_t completed_requests = 0;
  uint64_t rejected_requests = 0;
  uint64_t total_steps = 0;
  uint64_t total_output_tokens = 0;
  uint64_t evictions = 0;
  double total_wall_ms = 0.0;
  double output_tok_per_s = 0.0;
  double prefix_hit_rate = 0.0;
  double ttft_p50_ms = 0.0;
  double ttft_p90_ms = 0.0;
  double ttft_p99_ms = 0.0;
  double tpot_p50_ms = 0.0;
  double tpot_p90_ms = 0.0;
  double tpot_p99_ms = 0.0;
  std::map<uint64_t, double> request_ttft_ms;
  std::map<std::string, double> op_gpu_seconds;
  std::vector<WorkloadBucket> workload_buckets;
};

class TraceDriver {
 public:
  static Result<std::vector<TraceRequest>> parse_jsonl(std::string_view content);
  static Result<std::vector<TraceRequest>> load_jsonl(const std::string& path);
  static Result<SimReport> run(IScheduler& scheduler, SimBackend& backend,
                               std::vector<TraceRequest> trace);
};

std::string export_workload_toml(const std::vector<WorkloadBucket>& buckets, uint32_t samples = 32);

}  // namespace finfer
