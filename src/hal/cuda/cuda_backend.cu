#include "finfer/hal/cuda_backend.hpp"

#include <algorithm>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>

namespace finfer::cuda {
namespace {

Status cuda_check(cudaError_t err, const char* ctx) {
  if (err == cudaSuccess) return Status::Ok();
  return Status::Error(ErrorCode::IoError, std::string(ctx) + ": " + cudaGetErrorString(err));
}

Status cublas_check(cublasStatus_t st, const char* ctx) {
  if (st == CUBLAS_STATUS_SUCCESS) return Status::Ok();
  return Status::Error(ErrorCode::IoError, std::string(ctx) + ": cublas error " + std::to_string(st));
}

}  // namespace

CudaBuffer::~CudaBuffer() {
  if (ptr) cudaFree(ptr);
}

CudaBuffer& CudaBuffer::operator=(CudaBuffer&& o) noexcept {
  if (this != &o) {
    if (ptr) cudaFree(ptr);
    ptr = o.ptr;
    bytes = o.bytes;
    o.ptr = nullptr;
    o.bytes = 0;
  }
  return *this;
}

Result<CudaBuffer> CudaBuffer::alloc(size_t nbytes) {
  CudaBuffer b;
  b.bytes = std::max<size_t>(16, nbytes);
  auto s = cuda_check(cudaMalloc(&b.ptr, b.bytes), "cudaMalloc");
  if (!s.ok()) return s;
  return Result<CudaBuffer>(std::move(b));
}

Result<CudaBuffer> CudaBuffer::alloc_zeroed(size_t nbytes) {
  auto b = alloc(nbytes);
  if (!b.ok()) return b;
  auto s = cuda_check(cudaMemset(b.value().ptr, 0, b.value().bytes), "cudaMemset");
  if (!s.ok()) return s;
  return b;
}

Status CudaBuffer::copy_from_host(const void* src, size_t nbytes) const {
  if (nbytes > bytes) return Status::Error(ErrorCode::InvalidArg, "copy_from_host exceeds buffer");
  return cuda_check(cudaMemcpy(ptr, src, nbytes, cudaMemcpyHostToDevice), "cudaMemcpyH2D");
}

Status CudaBuffer::copy_to_host(void* dst, size_t nbytes) const {
  if (nbytes > bytes) return Status::Error(ErrorCode::InvalidArg, "copy_to_host exceeds buffer");
  return cuda_check(cudaMemcpy(dst, ptr, nbytes, cudaMemcpyDeviceToHost), "cudaMemcpyD2H");
}

CudaGraphExec::~CudaGraphExec() { reset(); }

CudaGraphExec::CudaGraphExec(CudaGraphExec&& o) noexcept : graph_(o.graph_), exec_(o.exec_) {
  o.graph_ = nullptr;
  o.exec_ = nullptr;
}

CudaGraphExec& CudaGraphExec::operator=(CudaGraphExec&& o) noexcept {
  if (this != &o) {
    reset();
    graph_ = o.graph_;
    exec_ = o.exec_;
    o.graph_ = nullptr;
    o.exec_ = nullptr;
  }
  return *this;
}

void CudaGraphExec::reset() {
  if (exec_) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec_));
  if (graph_) cudaGraphDestroy(static_cast<cudaGraph_t>(graph_));
  exec_ = nullptr;
  graph_ = nullptr;
}

Status CudaGraphExec::capture(void* stream, const std::function<void()>& body) {
  reset();
  auto cs = static_cast<cudaStream_t>(stream);
  if (auto s = cuda_check(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal), "BeginCapture"); !s.ok()) {
    return s;
  }
  body();
  cudaGraph_t g = nullptr;
  if (auto s = cuda_check(cudaStreamEndCapture(cs, &g), "EndCapture"); !s.ok()) return s;
  cudaGraphExec_t ex = nullptr;
  if (auto s = cuda_check(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0), "Instantiate"); !s.ok()) {
    cudaGraphDestroy(g);
    return s;
  }
  graph_ = g;
  exec_ = ex;
  return Status::Ok();
}

Status CudaGraphExec::replay(void* stream) const {
  if (!exec_) return Status::Error(ErrorCode::InvalidArg, "graph not captured");
  return cuda_check(cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec_), static_cast<cudaStream_t>(stream)),
                    "cudaGraphLaunch");
}

CudaContext::~CudaContext() {
  if (cublas_) cublasDestroy(static_cast<cublasHandle_t>(cublas_));
  if (stream_) cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
}

Result<CudaContext*> CudaContext::create(int device_id) {
  auto* ctx = new CudaContext();
  ctx->device_id_ = device_id;
  if (auto s = cuda_check(cudaSetDevice(device_id), "cudaSetDevice"); !s.ok()) {
    delete ctx;
    return s;
  }
  cudaDeviceProp prop{};
  if (auto s = cuda_check(cudaGetDeviceProperties(&prop, device_id), "cudaGetDeviceProperties"); !s.ok()) {
    delete ctx;
    return s;
  }
  ctx->info_.name = prop.name;
  ctx->info_.major = prop.major;
  ctx->info_.minor = prop.minor;
  ctx->info_.sm_count = prop.multiProcessorCount;
  ctx->info_.total_vram_bytes = prop.totalGlobalMem;
  ctx->info_.l2_cache_bytes = static_cast<uint64_t>(prop.l2CacheSize);

  cudaStream_t st = nullptr;
  if (auto s = cuda_check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "StreamCreate"); !s.ok()) {
    delete ctx;
    return s;
  }
  ctx->stream_ = st;

  cublasHandle_t bh = nullptr;
  if (auto s = cublas_check(cublasCreate(&bh), "cublasCreate"); !s.ok()) {
    delete ctx;
    return s;
  }
  cublasSetStream(bh, st);
  cublasSetMathMode(bh, CUBLAS_DEFAULT_MATH);
  ctx->cublas_ = bh;

  size_t flush_bytes = std::max<size_t>(64ull << 20, static_cast<size_t>(prop.l2CacheSize) * 3);
  auto fb = CudaBuffer::alloc_zeroed(flush_bytes);
  if (!fb.ok()) {
    delete ctx;
    return fb.status();
  }
  ctx->l2_flush_buf_ = std::move(fb.value());
  return ctx;
}

Status CudaContext::synchronize() const {
  return cuda_check(cudaStreamSynchronize(static_cast<cudaStream_t>(stream_)), "StreamSync");
}

Status CudaContext::flush_l2() {
  return cuda_check(cudaMemsetAsync(l2_flush_buf_.ptr, 0, l2_flush_buf_.bytes,
                                    static_cast<cudaStream_t>(stream_)),
                    "flush_l2");
}

double CudaContext::bench_us(const std::function<void()>& fn, int iters, int warmup, bool cold_l2) {
  auto cs = static_cast<cudaStream_t>(stream_);
  for (int i = 0; i < warmup; ++i) {
    if (cold_l2) flush_l2();
    fn();
  }
  cudaStreamSynchronize(cs);
  cudaEvent_t ev_s = nullptr, ev_e = nullptr;
  cudaEventCreate(&ev_s);
  cudaEventCreate(&ev_e);
  std::vector<double> ts;
  ts.reserve(static_cast<size_t>(iters));
  for (int i = 0; i < iters; ++i) {
    if (cold_l2) flush_l2();
    cudaEventRecord(ev_s, cs);
    fn();
    cudaEventRecord(ev_e, cs);
    cudaEventSynchronize(ev_e);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev_s, ev_e);
    ts.push_back(static_cast<double>(ms) * 1000.0);
  }
  cudaEventDestroy(ev_s);
  cudaEventDestroy(ev_e);
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

Status CudaContext::gemm_bf16_tn(const void* A, const void* B, void* C, int M, int N, int K,
                                 float beta) const {
  // Row-major C[M, N] = A[M, K] @ B[N, K]^T  <=>  Col-major C^T[N, M] = B^T[N, K] @ A^T[K, M]
  const float alpha = 1.0f;
  return cublas_check(
      cublasGemmEx(static_cast<cublasHandle_t>(cublas_), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                   B, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta, C, CUDA_R_16BF, N,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
      "cublasGemmEx_bf16");
}

}  // namespace finfer::cuda
