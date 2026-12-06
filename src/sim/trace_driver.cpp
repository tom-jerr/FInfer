#include "finfer/sim/trace_driver.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

#include "finfer/core/json.hpp"

namespace finfer {
namespace {

double percentile(std::vector<double>& vals, double p) {
  if (vals.empty()) return 0.0;
  std::sort(vals.begin(), vals.end());
  size_t idx = static_cast<size_t>(std::ceil(p * static_cast<double>(vals.size())));
  if (idx > 0) --idx;
  if (idx >= vals.size()) idx = vals.size() - 1;
  return vals[idx];
}

}  // namespace

Result<std::vector<TraceRequest>> TraceDriver::parse_jsonl(std::string_view content) {
  std::vector<TraceRequest> out;
  size_t pos = 0;
  uint64_t auto_id = 1;
  while (pos < content.size()) {
    size_t nl = content.find('\n', pos);
    std::string_view line =
        (nl == std::string_view::npos) ? content.substr(pos) : content.substr(pos, nl - pos);
    pos = (nl == std::string_view::npos) ? content.size() : (nl + 1);
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
      line.remove_suffix(1);
    }
    if (line.empty()) continue;

    auto parsed = parse_json(line);
    if (!parsed.ok()) return parsed.status();
    const auto& obj = parsed.value();
    if (!obj.is_object()) return Status::Error(ErrorCode::InvalidArg, "trace line must be JSON object");

    TraceRequest tr;
    tr.id = obj.contains("id") ? obj["id"].as_u64() : auto_id++;
    tr.arrival_us = obj["arrival_us"].as_u64();
    tr.session_id = obj.contains("session_id") ? obj["session_id"].as_u64() : tr.id;
    tr.prompt_tokens = static_cast<uint32_t>(obj["prompt_tokens"].as_u64());
    tr.output_tokens = static_cast<uint32_t>(obj.contains("output_tokens") ? obj["output_tokens"].as_u64() : 1);
    tr.history_boundary_tokens = static_cast<uint32_t>(obj["history_boundary_tokens"].as_u64());
    if (obj.contains("block_hashes") && obj["block_hashes"].is_array()) {
      for (const auto& h : obj["block_hashes"].as_array()) tr.block_hashes.push_back(h.as_u64());
    }
    out.push_back(std::move(tr));
  }
  return out;
}

Result<std::vector<TraceRequest>> TraceDriver::load_jsonl(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) return Status::Error(ErrorCode::IoError, "failed to open trace: " + path);
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return parse_jsonl(oss.str());
}

Result<SimReport> TraceDriver::run(IScheduler& scheduler, SimBackend& backend,
                                   std::vector<TraceRequest> trace) {
  std::sort(trace.begin(), trace.end(), [](const TraceRequest& a, const TraceRequest& b) {
    if (a.arrival_us != b.arrival_us) return a.arrival_us < b.arrival_us;
    return a.id < b.id;
  });

  struct ReqTrack {
    uint64_t arrival_us = 0;
    uint32_t target_output = 1;
    uint32_t generated = 0;
    uint64_t last_token_us = 0;
    bool got_first = false;
  };
  std::map<uint64_t, ReqTrack> tracks;
  std::vector<double> ttft_ms;
  std::vector<double> tpot_ms;
  SimReport report;

  size_t next_idx = 0;
  uint64_t now_us = trace.empty() ? 0 : trace.front().arrival_us;
  const uint64_t start_us = now_us;

  while (next_idx < trace.size() || scheduler.has_pending_work()) {
    while (next_idx < trace.size() && trace[next_idx].arrival_us <= now_us) {
      const auto& tr = trace[next_idx++];
      Request req;
      req.id = tr.id;
      req.session_id = tr.session_id;
      req.prompt_tokens = tr.prompt_tokens;
      req.max_new_tokens = tr.output_tokens;
      req.history_boundary_tokens = tr.history_boundary_tokens;
      req.block_hashes = tr.block_hashes;
      auto st = scheduler.submit(std::move(req), now_us);
      if (st.ok()) {
        tracks[tr.id] = {tr.arrival_us, tr.output_tokens, 0, 0, false};
      }
    }

    auto plan = scheduler.schedule_step(now_us);
    if (!plan.has_value()) {
      if (next_idx < trace.size()) {
        now_us = std::max(now_us, trace[next_idx].arrival_us);
        continue;
      }
      break;
    }

    auto ans_res = backend.execute_step(*plan);
    if (!ans_res.ok()) return ans_res.status();
    auto& answers = ans_res.value();

    const uint64_t step_us = static_cast<uint64_t>(std::llround(backend.last_step_us()));
    now_us += std::max<uint64_t>(1, step_us);

    if (plan->mode == BatchMode::DecodeStep) {
      std::map<uint64_t, bool> seen_req;
      for (auto& ans : answers) {
        for (auto& tok : ans.emitted) {
          auto it = tracks.find(tok.request_id);
          if (it == tracks.end()) continue;
          if (!seen_req[tok.request_id]) {
            seen_req[tok.request_id] = true;
            auto& tk = it->second;
            if (!tk.got_first) {
              tk.got_first = true;
              double first_ms = static_cast<double>(now_us - tk.arrival_us) / 1000.0;
              ttft_ms.push_back(first_ms);
              report.request_ttft_ms[tok.request_id] = first_ms;
            } else {
              tpot_ms.push_back(static_cast<double>(now_us - tk.last_token_us) / 1000.0);
            }
            tk.last_token_us = now_us;
            tk.generated += tok.accepted_rows;
            report.total_output_tokens += tok.accepted_rows;
          }
          tok.finished = (it->second.generated >= it->second.target_output);
        }
      }
    }

    scheduler.on_step_complete(answers, now_us);
  }

  const auto m = scheduler.metrics();
  report.completed_requests = m.completed;
  report.rejected_requests = m.rejected;
  report.total_steps = m.total_steps;
  report.evictions = m.evictions;
  report.total_wall_ms = static_cast<double>(now_us - start_us) / 1000.0;
  report.output_tok_per_s =
      (report.total_wall_ms > 0.0)
          ? (static_cast<double>(report.total_output_tokens) / (report.total_wall_ms / 1000.0))
          : 0.0;
  report.prefix_hit_rate =
      (m.prefix_query_tokens > 0)
          ? (static_cast<double>(m.prefix_hit_tokens) / static_cast<double>(m.prefix_query_tokens))
          : 0.0;
  report.ttft_p50_ms = percentile(ttft_ms, 0.50);
  report.ttft_p90_ms = percentile(ttft_ms, 0.90);
  report.ttft_p99_ms = percentile(ttft_ms, 0.99);
  report.tpot_p50_ms = percentile(tpot_ms, 0.50);
  report.tpot_p90_ms = percentile(tpot_ms, 0.90);
  report.tpot_p99_ms = percentile(tpot_ms, 0.99);
  report.op_gpu_seconds = backend.op_gpu_seconds();
  report.workload_buckets = backend.workload_buckets();
  return report;
}

std::string export_workload_toml(const std::vector<WorkloadBucket>& buckets, uint32_t samples) {
  std::ostringstream os;
  os << "# Generated by finfer-sim\n";
  os << "samples = " << samples << "\n";
  os << "seed = 0\n";
  for (const auto& b : buckets) {
    os << "\n[[sweep]]\n";
    os << "groups = [" << b.groups << "]\n";
    if (b.mode == BatchMode::ChunkedPrefill) {
      os << "chunk = [" << b.rows << "]\n";
    } else {
      os << "rows = [" << b.rows << "]\n";
    }
    os << "context = [" << b.mean_context << "]\n";
    os << "weight = " << b.weight << "\n";
  }
  return os.str();
}

}  // namespace finfer
