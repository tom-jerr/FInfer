#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "finfer/core/parallel_topology.hpp"
#include "finfer/core/types.hpp"
#include "finfer/hal/kernel_impl.hpp"

namespace finfer {

enum class BufferKind { Input, Weight, Workspace, Output };

struct BufferDesc {
  uint32_t id = 0;
  std::string name;
  DType dtype = DType::BF16;
  BufferKind kind = BufferKind::Workspace;
  WeightRole weight_role = WeightRole::Replicated;
  uint64_t max_elements = 0;
};

struct BufferUse {
  uint32_t buffer_id = 0;
  DType expected_dtype = DType::BF16;
};

enum class OpKind {
  Gemm,
  GroupedGemm,
  Attention,
  RecurrentStep,
  MoERoute,
  MoEAllToAll,
  CollectiveAllReduce,
  CollectiveAllGather,
  CollectiveReduceScatter,
  Norm,
  Elementwise,
  Sample,
  Embedding,
};

inline const char* op_kind_name(OpKind k) {
  switch (k) {
    case OpKind::Gemm: return "gemm";
    case OpKind::GroupedGemm: return "grouped_gemm";
    case OpKind::Attention: return "attention";
    case OpKind::RecurrentStep: return "recurrent_step";
    case OpKind::MoERoute: return "moe_route";
    case OpKind::MoEAllToAll: return "moe_alltoall";
    case OpKind::CollectiveAllReduce: return "allreduce";
    case OpKind::CollectiveAllGather: return "allgather";
    case OpKind::CollectiveReduceScatter: return "reducescatter";
    case OpKind::Norm: return "norm";
    case OpKind::Elementwise: return "elementwise";
    case OpKind::Sample: return "sample";
    case OpKind::Embedding: return "embedding";
  }
  return "unknown";
}

struct WhenPredicate {
  std::string var;        // "", "tokens", or "seqs"
  uint32_t min_val = 1;
  uint32_t max_val = 0;   // 0 means unbounded upper limit

  bool is_unconditional() const { return var.empty(); }
  bool matches(const ShapeCtx& ctx) const {
    if (var.empty()) return true;
    uint32_t v = (var == "seqs") ? ctx.seqs : ctx.tokens;
    if (v < min_val) return false;
    if (max_val != 0 && v > max_val) return false;
    return true;
  }
};

struct DispatchedKernel {
  WhenPredicate when;
  std::shared_ptr<IKernelImpl> kernel;
};

struct CostSignature {
  DType compute_dtype = DType::BF16;
  double flops_per_token = 0.0;
  double flops_per_kv_token = 0.0;      // attention FLOPs per (query_token * ctx_token)
  uint64_t weight_bytes = 0;            // per-rank weight bytes read per call
  uint64_t act_bytes_per_token = 0;     // per-rank activation read+write bytes per token
  uint64_t kv_bytes_per_kv_token = 0;   // per-rank KV read bytes per ctx token
  uint64_t state_bytes_per_seq = 0;     // per-rank recurrent state read+write bytes per seq
  uint64_t comm_bytes_per_token = 0;    // collective payload bytes per token
  uint32_t comm_group_size = 1;
  uint64_t host_bytes_per_token = 0;    // pinned-host lookup bytes per token (PCIe H2D, not HBM)
  bool tokens_from_seqs = false;        // lm_head/sample: rows = active seqs, not prefill chunk tokens
  uint32_t repeat = 1;                  // optional multiplier for repeated identical layers
  bool is_moe_routed = false;
  // Optional MoE active-expert saturation (Coupon Collector): f_active(T) = 1 - (1 - k/E)^T
  uint32_t moe_num_experts = 0;
  uint32_t moe_top_k = 0;
  uint32_t moe_tokens_mult = 1;         // e.g., attn_dp when DP ranks share EP experts
  uint32_t moe_ep_ranks = 1;            // if > 1, uses dynamic binomial load-imbalance gamma(T, ep)
  // Optional Sparse Attention KV budget cap (e.g. Qwen4 DSA budget = 2048 tokens)
  uint32_t sparse_kv_budget = 0;
  // Optional comm-compute overlap specification (for comm ops on stream_id > 0)
  double overlap_fraction = 0.0;        // max fraction of this comm op overlapable [0, 1]
  std::string overlap_partner;          // op name (e.g. "shared_expert") or "*" for DBO layer compute
};

struct OpNode {
  uint32_t id = 0;
  std::string name;
  OpKind kind = OpKind::Gemm;
  uint8_t stream_id = 0;  // v1 executes sequentially on stream 0; reserved for v2 multi-stream DAG
  std::vector<BufferUse> reads;
  std::vector<BufferUse> writes;
  CostSignature cost;
  std::vector<DispatchedKernel> variants;
};

struct ProgramSpec {
  std::string id;
  bool graph_enabled = false;
  uint32_t max_tokens = 2048;
  uint32_t max_seqs = 128;
  std::vector<OpNode> ops;
};

struct ModelGraph {
  std::string model_name;
  ParallelConfig topology;
  std::vector<StateDesc> states;
  std::vector<BufferDesc> buffers;
  std::map<std::string, ProgramSpec> programs;
  uint64_t host_resident_bytes = 0;  // pinned host tables (e.g. n-gram embedding), all ranks
};

class ModelGraphBuilder {
 public:
  ModelGraphBuilder(std::string model_name, ParallelConfig topology) {
    graph_.model_name = std::move(model_name);
    graph_.topology = topology;
  }

  void add_state(StateDesc s) { graph_.states.push_back(std::move(s)); }
  void add_host_resident(uint64_t bytes) { graph_.host_resident_bytes += bytes; }

  uint32_t add_buffer(std::string name, DType dtype, BufferKind kind, uint64_t max_elements,
                      WeightRole role = WeightRole::Replicated) {
    uint32_t id = static_cast<uint32_t>(graph_.buffers.size());
    graph_.buffers.push_back({id, std::move(name), dtype, kind, role, max_elements});
    return id;
  }

  void add_program(std::string id, bool graph_enabled, uint32_t max_tokens, uint32_t max_seqs) {
    graph_.programs[id] = ProgramSpec{id, graph_enabled, max_tokens, max_seqs, {}};
  }

  uint32_t add_op(const std::string& program_id, OpNode op) {
    auto& prog = graph_.programs.at(program_id);
    op.id = static_cast<uint32_t>(prog.ops.size());
    prog.ops.push_back(std::move(op));
    return prog.ops.back().id;
  }

  ModelGraph build() { return std::move(graph_); }

 private:
  ModelGraph graph_;
};

struct GraphSegment {
  uint32_t start_op = 0;  // inclusive
  uint32_t end_op = 0;    // inclusive
  bool graph_captured = false;
};

struct VerifiedPlan {
  ModelGraph graph;
  uint64_t total_weight_bytes = 0;
  uint64_t peak_workspace_bytes = 0;
  std::map<std::string, std::vector<GraphSegment>> segments;
  std::map<uint32_t, uint64_t> workspace_offsets;
};

class GraphVerifier {
 public:
  static Result<VerifiedPlan> verify(const ModelGraph& graph);
};

}  // namespace finfer
