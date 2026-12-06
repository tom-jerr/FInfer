#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "finfer/core/types.hpp"

namespace finfer {

struct ShapeCtx {
  uint32_t tokens = 1;
  uint32_t seqs = 1;
  uint32_t max_ctx = 1;
  uint64_t kv_tokens_sum = 1;
  uint32_t num_layers = 1;
};

struct StreamHandle {
  uint64_t raw = 0;
};

struct BufferHandle {
  uint64_t raw = 0;
};

struct WorkspaceReq {
  uint64_t bytes = 0;
  uint64_t alignment = 256;
};

// Holds vendor-specific host tiling/plan metadata (e.g. AscendC TilingData, cuBLASLt plan, CUDA grid/block).
struct TilingScratch {
  std::vector<uint8_t> host_bytes;
};

struct KernelBindings {
  std::vector<BufferHandle> inputs;
  std::vector<BufferHandle> outputs;
  BufferHandle workspace;
};

class IKernelImpl {
 public:
  virtual ~IKernelImpl() = default;
  virtual std::string name() const = 0;
  virtual Status prepare(const ShapeCtx& ctx, WorkspaceReq& ws_req, TilingScratch& tiling) = 0;
  virtual Status enqueue(StreamHandle stream, const KernelBindings& bindings,
                         const TilingScratch& tiling) = 0;
  virtual bool is_graph_safe() const = 0;
};

class StubKernelImpl final : public IKernelImpl {
 public:
  StubKernelImpl(std::string name, bool graph_safe = true)
      : name_(std::move(name)), graph_safe_(graph_safe) {}

  std::string name() const override { return name_; }
  Status prepare(const ShapeCtx&, WorkspaceReq& ws_req, TilingScratch&) override {
    ws_req = {};
    return Status::Ok();
  }
  Status enqueue(StreamHandle, const KernelBindings&, const TilingScratch&) override {
    return Status::Ok();
  }
  bool is_graph_safe() const override { return graph_safe_; }

 private:
  std::string name_;
  bool graph_safe_ = true;
};

}  // namespace finfer
