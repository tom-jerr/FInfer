#include "finfer/graph/model_graph.hpp"

#include <algorithm>
#include <utility>

namespace finfer {
namespace {

uint64_t align_up(uint64_t v, uint64_t align) {
  return ((v + align - 1) / align) * align;
}

Status verify_when_coverage(const OpNode& op, const ProgramSpec& prog) {
  if (op.variants.empty()) {
    return Status::Error(ErrorCode::VerifyFailed, "op " + op.name + " has no kernel variants");
  }
  for (const auto& v : op.variants) {
    if (!v.kernel) {
      return Status::Error(ErrorCode::VerifyFailed, "op " + op.name + " has null kernel");
    }
  }
  if (op.variants.size() == 1 && op.variants[0].when.is_unconditional()) {
    return Status::Ok();
  }

  const std::string& var = op.variants[0].when.var;
  if (var != "tokens" && var != "seqs") {
    return Status::Error(ErrorCode::VerifyFailed,
                         "op " + op.name + " uses unsupported when var '" + var + "'");
  }
  const uint32_t domain_max = (var == "seqs") ? prog.max_seqs : prog.max_tokens;
  std::vector<std::pair<uint32_t, uint32_t>> intervals;
  for (const auto& v : op.variants) {
    if (v.when.var != var) {
      return Status::Error(ErrorCode::VerifyFailed, "op " + op.name + " mixes multiple when vars");
    }
    uint32_t lo = v.when.min_val;
    uint32_t hi = (v.when.max_val == 0) ? domain_max : std::min(v.when.max_val, domain_max);
    if (lo == 0 || lo > hi) {
      return Status::Error(ErrorCode::VerifyFailed, "op " + op.name + " has invalid when range");
    }
    intervals.emplace_back(lo, hi);
  }
  std::sort(intervals.begin(), intervals.end());

  uint32_t covered = 0;
  for (const auto& [lo, hi] : intervals) {
    if (lo <= covered) {
      return Status::Error(ErrorCode::VerifyFailed, "op " + op.name + " has overlapping when ranges");
    }
    if (lo > covered + 1) {
      return Status::Error(ErrorCode::VerifyFailed, "op " + op.name + " has uncovered when gap");
    }
    covered = hi;
  }
  if (covered < domain_max) {
    return Status::Error(ErrorCode::VerifyFailed,
                         "op " + op.name + " does not cover up to domain max");
  }
  return Status::Ok();
}

std::vector<GraphSegment> partition_segments(const ProgramSpec& prog) {
  std::vector<GraphSegment> segs;
  if (prog.ops.empty()) return segs;
  auto op_graph_safe = [&](const OpNode& op) {
    if (!prog.graph_enabled) return false;
    for (const auto& v : op.variants) {
      if (!v.kernel->is_graph_safe()) return false;
    }
    return true;
  };
  for (uint32_t i = 0; i < prog.ops.size(); ++i) {
    bool safe = op_graph_safe(prog.ops[i]);
    if (!segs.empty() && segs.back().graph_captured == safe) {
      segs.back().end_op = i;
    } else {
      segs.push_back({i, i, safe});
    }
  }
  return segs;
}

}  // namespace

Result<VerifiedPlan> GraphVerifier::verify(const ModelGraph& graph) {
  if (auto s = SingleNodeTopology(graph.topology).validate(); !s.ok()) return s;
  for (const auto& st : graph.states) {
    if (auto s = st.validate(); !s.ok()) return s;
  }

  VerifiedPlan plan;
  plan.graph = graph;
  for (const auto& buf : graph.buffers) {
    if (buf.max_elements == 0) {
      return Status::Error(ErrorCode::VerifyFailed, "buffer " + buf.name + " has max_elements == 0");
    }
    if (buf.kind == BufferKind::Weight) {
      plan.total_weight_bytes += tensor_bytes(buf.dtype, buf.max_elements);
    }
  }

  for (const auto& [prog_id, prog] : graph.programs) {
    if (prog.max_tokens == 0 || prog.max_seqs == 0) {
      return Status::Error(ErrorCode::VerifyFailed, "program " + prog_id + " has zero bounds");
    }

    // Track workspace liveness [first_use, last_use] across ops in this program.
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> ws_live;
    auto record_use = [&](const BufferUse& u, uint32_t op_idx) -> Status {
      if (u.buffer_id >= graph.buffers.size()) {
        return Status::Error(ErrorCode::VerifyFailed, "buffer_id out of range");
      }
      const auto& b = graph.buffers[u.buffer_id];
      if (b.dtype != u.expected_dtype) {
        return Status::Error(ErrorCode::VerifyFailed,
                             "dtype mismatch on buffer " + b.name + " (expected " +
                                 dtype_name(u.expected_dtype) + ", actual " + dtype_name(b.dtype) + ")");
      }
      if (b.kind == BufferKind::Workspace) {
        auto it = ws_live.find(u.buffer_id);
        if (it == ws_live.end()) {
          ws_live.emplace(u.buffer_id, std::make_pair(op_idx, op_idx));
        } else {
          it->second.first = std::min(it->second.first, op_idx);
          it->second.second = std::max(it->second.second, op_idx);
        }
      }
      return Status::Ok();
    };

    for (uint32_t i = 0; i < prog.ops.size(); ++i) {
      const auto& op = prog.ops[i];
      if (auto s = verify_when_coverage(op, prog); !s.ok()) return s;
      for (const auto& r : op.reads) {
        if (auto s = record_use(r, i); !s.ok()) return s;
      }
      for (const auto& w : op.writes) {
        if (auto s = record_use(w, i); !s.ok()) return s;
      }
    }

    // Greedy interval coloring for static workspace aliasing (256-byte aligned).
    struct Span {
      uint32_t buf_id;
      uint32_t start;
      uint32_t end;
      uint64_t size;
      uint64_t offset;
    };
    std::vector<Span> placed;
    uint64_t prog_peak = 0;
    for (const auto& [bid, range] : ws_live) {
      const uint64_t sz = align_up(tensor_bytes(graph.buffers[bid].dtype, graph.buffers[bid].max_elements), 256);
      // Collect occupied byte intervals of live-overlapping buffers.
      std::vector<std::pair<uint64_t, uint64_t>> busy;
      for (const auto& p : placed) {
        bool overlaps = !(range.second < p.start || range.first > p.end);
        if (overlaps) busy.emplace_back(p.offset, p.offset + p.size);
      }
      std::sort(busy.begin(), busy.end());
      uint64_t candidate = 0;
      for (const auto& [lo, hi] : busy) {
        if (candidate + sz <= lo) break;
        candidate = std::max(candidate, hi);
      }
      placed.push_back({bid, range.first, range.second, sz, candidate});
      plan.workspace_offsets[bid] = candidate;
      prog_peak = std::max(prog_peak, candidate + sz);
    }
    plan.peak_workspace_bytes = std::max(plan.peak_workspace_bytes, prog_peak);
    plan.segments[prog_id] = partition_segments(prog);
  }

  return plan;
}

}  // namespace finfer
