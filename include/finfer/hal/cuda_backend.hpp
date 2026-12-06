#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include "finfer/core/types.hpp"

namespace finfer::cuda {

struct DeviceInfo {
  std::string name;
  int major = 0;
  int minor = 0;
  int sm_count = 0;
  uint64_t total_vram_bytes = 0;
  uint64_t l2_cache_bytes = 0;
};

struct CudaBuffer {
  void* ptr = nullptr;
  size_t bytes = 0;

  CudaBuffer() = default;
  ~CudaBuffer();
  CudaBuffer(const CudaBuffer&) = delete;
  CudaBuffer& operator=(const CudaBuffer&) = delete;
  CudaBuffer(CudaBuffer&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
    o.ptr = nullptr;
    o.bytes = 0;
  }
  CudaBuffer& operator=(CudaBuffer&& o) noexcept;

  static Result<CudaBuffer> alloc(size_t nbytes);
  static Result<CudaBuffer> alloc_zeroed(size_t nbytes);
  Status copy_from_host(const void* src, size_t nbytes) const;
  Status copy_to_host(void* dst, size_t nbytes) const;
};

class CudaGraphExec {
 public:
  CudaGraphExec() = default;
  ~CudaGraphExec();
  CudaGraphExec(const CudaGraphExec&) = delete;
  CudaGraphExec& operator=(const CudaGraphExec&) = delete;
  CudaGraphExec(CudaGraphExec&& o) noexcept;
  CudaGraphExec& operator=(CudaGraphExec&& o) noexcept;

  bool valid() const { return exec_ != nullptr; }
  Status capture(void* stream, const std::function<void()>& body);
  Status replay(void* stream) const;

 private:
  void reset();
  void* graph_ = nullptr;
  void* exec_ = nullptr;
};

// Thin CUDA 13 + cuBLAS HAL context (one per accelerator process).
class CudaContext {
 public:
  CudaContext() = default;
  ~CudaContext();
  CudaContext(const CudaContext&) = delete;
  CudaContext& operator=(const CudaContext&) = delete;

  static Result<CudaContext*> create(int device_id = 0);

  const DeviceInfo& info() const { return info_; }
  void* stream() const { return stream_; }
  void* cublas() const { return cublas_; }

  Status synchronize() const;
  // Flushes L2 cache (> 3x L2 size) on stream for cold benchmarking.
  Status flush_l2();
  // Times a lambda on stream using CUDA events (returns median microseconds).
  double bench_us(const std::function<void()>& fn, int iters = 25, int warmup = 5, bool cold_l2 = true);

  // Computes C[M, N] = A[M, K] @ B[N, K]^T in BF16 with FP32 accumulation (row-major).
  Status gemm_bf16_tn(const void* A, const void* B, void* C, int M, int N, int K,
                      float beta = 0.0f) const;
  // Autotuned cuBLASLt version (benchmarks top sm_89 heuristics once per (M,N,K) outside graph capture).
  Status gemm_bf16_tn_lt(const void* A, const void* B, void* C, int M, int N, int K,
                         float beta = 0.0f);

  // Row-major strided batched GEMM: C[b] = alpha * op(A[b]) @ op(B[b]) + beta * C[b]
  // A, B are BF16; C is FP32 if out_fp32 else BF16.
  Status gemm_bf16_strided_batched(const void* A, bool trans_a, int64_t stride_a,
                                   const void* B, bool trans_b, int64_t stride_b,
                                   void* C, int64_t stride_c, bool out_fp32,
                                   int M, int N, int K, int batch_count,
                                   float alpha = 1.0f, float beta = 0.0f) const;

 private:
  struct LtState;
  int device_id_ = 0;
  DeviceInfo info_;
  void* stream_ = nullptr;
  void* cublas_ = nullptr;
  LtState* lt_ = nullptr;
  CudaBuffer l2_flush_buf_;
};

}  // namespace finfer::cuda
