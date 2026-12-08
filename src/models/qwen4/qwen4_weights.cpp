#include "finfer/models/qwen4_weights.hpp"

#include <cuda_runtime.h>

namespace finfer::qwen4 {
namespace {

using cuda::CudaBuffer;

Status cuda_check(cudaError_t err, const char* ctx) {
  if (err == cudaSuccess) return Status::Ok();
  return Status::Error(ErrorCode::IoError, std::string(ctx) + ": " + cudaGetErrorString(err));
}

size_t elem_size(DType dt) {
  switch (dt) {
    case DType::BF16:
    case DType::FP16: return 2;
    case DType::FP32:
    case DType::I32: return 4;
    case DType::I64: return 8;
    case DType::FP8E4M3:
    case DType::FP8E5M2:
    case DType::U8: return 1;
    default: return 0;
  }
}

struct GdnField {
  const char* suffix;
  CudaBuffer GdnLayerWeights::*member;
};

constexpr GdnField kGdnFields[] = {
    {"in_proj_qkv.weight", &GdnLayerWeights::in_qkv},
    {"in_proj_z.weight", &GdnLayerWeights::in_z},
    {"in_proj_a.weight", &GdnLayerWeights::in_a},
    {"in_proj_b.weight", &GdnLayerWeights::in_b},
    {"conv1d.weight", &GdnLayerWeights::conv_w},
    {"A_log", &GdnLayerWeights::a_log},
    {"dt_bias", &GdnLayerWeights::dt_bias},
    {"norm.weight", &GdnLayerWeights::norm_w},
    {"out_proj.weight", &GdnLayerWeights::out_proj},
};

std::string gdn_prefix(uint32_t layer) {
  return "model.language_model.layers." + std::to_string(layer) + ".linear_attn.";
}

}  // namespace

Result<std::unique_ptr<Qwen4RankWeights>> Qwen4RankWeights::load(
    const Qwen4Checkpoint& ckpt, const Qwen4Placement& placement, uint32_t rank,
    int device_id) {
  if (auto s = cuda_check(cudaSetDevice(device_id), "cudaSetDevice"); !s.ok()) return s;

  auto out = std::unique_ptr<Qwen4RankWeights>(new Qwen4RankWeights());
  for (const auto& [name, loc] : ckpt.tensors()) {
    if (name.find("ngram_embedding.shard_") != std::string::npos) continue;
    if (name.starts_with("mtp.")) continue;

    const TensorInfo& ti = *loc.info;
    const TensorSlice slice = placement.slice(name, rank);
    const bool column_slice = slice.cols.end > slice.cols.begin;
    if (!slice.replicated && slice.rows.empty() && !column_slice) continue;

    const size_t es = elem_size(ti.dtype);
    if (es == 0) {
      return Status::Error(ErrorCode::NotSupported,
                           "unsupported dtype " + std::string(dtype_name(ti.dtype)) + " for " + name);
    }
    const uint8_t* src = ckpt.data(name);
    if (src == nullptr) return Status::Error(ErrorCode::IoError, "missing data for " + name);

    size_t bytes = ti.byte_size;
    if (!slice.replicated) {
      const uint64_t src_rows = ti.shape.empty() ? 0 : ti.shape[0];
      if (src_rows == 0) return Status::Error(ErrorCode::VerifyFailed, "empty tensor " + name);
      const size_t src_row_bytes = static_cast<size_t>(ti.byte_size / src_rows);
      if (column_slice) {
        const uint64_t cols = ti.shape.back();
        if (slice.cols.end > cols) return Status::Error(ErrorCode::VerifyFailed, "col slice out of range: " + name);
        const size_t local_row_bytes = static_cast<size_t>(slice.cols.end - slice.cols.begin) * es;
        bytes = static_cast<size_t>(src_rows) * local_row_bytes;
      } else {
        uint64_t local_rows = 0;
        for (const auto& span : slice.rows) {
          if (span.end > src_rows) return Status::Error(ErrorCode::VerifyFailed, "row slice out of range: " + name);
          local_rows += span.end - span.begin;
        }
        bytes = static_cast<size_t>(local_rows) * src_row_bytes;
      }
    }

    auto buf = CudaBuffer::alloc(bytes);
    if (!buf.ok()) return buf.status();
    CudaBuffer& dst = buf.value();

    if (slice.replicated) {
      if (auto s = cuda_check(cudaMemcpyAsync(dst.ptr, src, bytes, cudaMemcpyHostToDevice, nullptr),
                              "cudaMemcpyAsync");
          !s.ok()) {
        return s;
      }
    } else if (column_slice) {
      const size_t src_row_bytes = static_cast<size_t>(ti.byte_size / ti.shape[0]);
      const size_t local_row_bytes = static_cast<size_t>(slice.cols.end - slice.cols.begin) * es;
      if (auto s = cuda_check(cudaMemcpy2DAsync(dst.ptr, local_row_bytes,
                                                src + slice.cols.begin * es, src_row_bytes,
                                                local_row_bytes, ti.shape[0], cudaMemcpyHostToDevice,
                                                nullptr),
                              "cudaMemcpy2DAsync");
          !s.ok()) {
        return s;
      }
    } else {
      const size_t src_row_bytes = static_cast<size_t>(ti.byte_size / ti.shape[0]);
      uint8_t* d = static_cast<uint8_t*>(dst.ptr);
      for (const auto& span : slice.rows) {
        const size_t n = static_cast<size_t>(span.end - span.begin) * src_row_bytes;
        if (auto s = cuda_check(cudaMemcpyAsync(d, src + span.begin * src_row_bytes, n,
                                                cudaMemcpyHostToDevice, nullptr),
                                "cudaMemcpyAsync");
            !s.ok()) {
          return s;
        }
        d += n;
      }
    }
    out->tensors_.emplace(name, std::move(dst));
  }

  if (auto s = cuda_check(cudaStreamSynchronize(0), "cudaStreamSynchronize"); !s.ok()) return s;

  const Qwen4Config& cfg = ckpt.config();
  for (uint32_t layer = 0; layer < cfg.num_layers; ++layer) {
    if (cfg.layer_types[layer] != "linear_attention") continue;
    const std::string prefix = gdn_prefix(layer);
    GdnLayerWeights w;
    for (const auto& field : kGdnFields) {
      auto it = out->tensors_.find(prefix + field.suffix);
      if (it == out->tensors_.end()) {
        return Status::Error(ErrorCode::VerifyFailed, "missing GDN tensor: " + prefix + field.suffix);
      }
      w.*field.member = std::move(it->second);
      out->tensors_.erase(it);
    }
    out->gdn_layers_.emplace(layer, std::move(w));
  }

  for (const auto& [name, buf] : out->tensors_) out->all_.emplace(name, &buf);
  for (auto& [layer, w] : out->gdn_layers_) {
    const std::string prefix = gdn_prefix(layer);
    for (const auto& field : kGdnFields) out->all_.emplace(prefix + field.suffix, &(w.*field.member));
  }
  return out;
}

const cuda::CudaBuffer& Qwen4RankWeights::tensor(const std::string& name) const {
  return *all_.at(name);
}

const GdnLayerWeights& Qwen4RankWeights::gdn(uint32_t layer) const {
  return gdn_layers_.at(layer);
}

}  // namespace finfer::qwen4
