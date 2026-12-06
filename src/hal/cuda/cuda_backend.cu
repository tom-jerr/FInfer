#include "finfer/hal/cuda_backend.hpp"

#include <algorithm>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <map>
#include <tuple>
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

struct CudaContext::LtState {
  cublasLtHandle_t handle = nullptr;
  CudaBuffer workspace;
  std::map<std::tuple<int, int, int>, cublasLtMatmulAlgo_t> algo_cache;

  ~LtState() {
    if (handle) cublasLtDestroy(handle);
  }
};

CudaContext::~CudaContext() {
  delete lt_;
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

  ctx->lt_ = new LtState();
  if (auto s = cublas_check(cublasLtCreate(&ctx->lt_->handle), "cublasLtCreate"); !s.ok()) {
    delete ctx;
    return s;
  }
  auto wb = CudaBuffer::alloc(32ull << 20);
  if (!wb.ok()) {
    delete ctx;
    return wb.status();
  }
  ctx->lt_->workspace = std::move(wb.value());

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

Status CudaContext::gemm_bf16_tn_lt(const void* A, const void* B, void* C, int M, int N, int K,
                                    float beta) {
  auto cs = static_cast<cudaStream_t>(stream_);
  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatrixLayout_t layout_b = nullptr, layout_a = nullptr, layout_c = nullptr;
  cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
  cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));

  // Col-major C^T[N, M] = B^T[N, K] @ A^T[K, M]:
  // Lt matmul takes (A_lt = B [K x N col-major, op_T -> N x K], B_lt = A [K x M col-major], C_lt = C [N x M col-major])
  cublasLtMatrixLayoutCreate(&layout_b, CUDA_R_16BF, K, N, K);
  cublasLtMatrixLayoutCreate(&layout_a, CUDA_R_16BF, K, M, K);
  cublasLtMatrixLayoutCreate(&layout_c, CUDA_R_16BF, N, M, N);

  const float alpha = 1.0f;
  auto key = std::make_tuple(M, N, K);
  auto it = lt_->algo_cache.find(key);
  if (it == lt_->algo_cache.end()) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(cs, &cap_st);

    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    size_t ws_size = lt_->workspace.bytes;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size));

    constexpr int kMaxAlgos = 16;
    cublasLtMatmulHeuristicResult_t res[kMaxAlgos];
    int n_found = 0;
    cublasLtMatmulAlgoGetHeuristic(lt_->handle, op_desc, layout_b, layout_a, layout_c, layout_c,
                                   pref, kMaxAlgos, res, &n_found);
    cublasLtMatmulPreferenceDestroy(pref);

    if (n_found > 0) {
      int best_idx = 0;
      if (cap_st == cudaStreamCaptureStatusNone && n_found > 1) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        float best_ms = 1e30f;
        for (int i = 0; i < n_found; ++i) {
          if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
          auto st0 = cublasLtMatmul(lt_->handle, op_desc, &alpha, B, layout_b, A, layout_a, &beta,
                                    C, layout_c, C, layout_c, &res[i].algo, lt_->workspace.ptr,
                                    lt_->workspace.bytes, cs);
          if (st0 != CUBLAS_STATUS_SUCCESS) continue;
          cudaEventRecord(e0, cs);
          for (int r = 0; r < 3; ++r) {
            cublasLtMatmul(lt_->handle, op_desc, &alpha, B, layout_b, A, layout_a, &beta,
                           C, layout_c, C, layout_c, &res[i].algo, lt_->workspace.ptr,
                           lt_->workspace.bytes, cs);
          }
          cudaEventRecord(e1, cs);
          cudaEventSynchronize(e1);
          float ms = 1e30f;
          cudaEventElapsedTime(&ms, e0, e1);
          if (ms < best_ms) {
            best_ms = ms;
            best_idx = i;
          }
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
      }
      it = lt_->algo_cache.emplace(key, res[best_idx].algo).first;
    }
  }

  cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
  if (it != lt_->algo_cache.end()) {
    st = cublasLtMatmul(lt_->handle, op_desc, &alpha, B, layout_b, A, layout_a, &beta,
                        C, layout_c, C, layout_c, &it->second, lt_->workspace.ptr,
                        lt_->workspace.bytes, cs);
  }
  cublasLtMatrixLayoutDestroy(layout_b);
  cublasLtMatrixLayoutDestroy(layout_a);
  cublasLtMatrixLayoutDestroy(layout_c);
  cublasLtMatmulDescDestroy(op_desc);
  if (st != CUBLAS_STATUS_SUCCESS) return gemm_bf16_tn(A, B, C, M, N, K, beta);
  return Status::Ok();
}

Status CudaContext::gemm_bf16_strided_batched(const void* A, bool trans_a, int64_t stride_a,
                                              const void* B, bool trans_b, int64_t stride_b,
                                              void* C, int64_t stride_c, bool out_fp32,
                                              int M, int N, int K, int batch_count,
                                              float alpha, float beta) const {
  // Row-major C[M, N] = op(A)[M, K] @ op(B)[K, N]
  // <=> Col-major C^T[N, M] = op(B)^T[N, K] @ op(A)^T[K, M]
  // If row-major A is not transposed: A is [M, K] row-major = [K, M] col-major -> op_col = N, lda = K.
  // If row-major A is transposed:     A is [K, M] row-major = [M, K] col-major -> op_col = T, lda = M.
  // If row-major B is not transposed: B is [K, N] row-major = [N, K] col-major -> op_col = N, ldb = N.
  // If row-major B is transposed:     B is [N, K] row-major = [K, N] col-major -> op_col = T, ldb = K.
  cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  int ldb = trans_b ? K : N;
  int lda = trans_a ? M : K;
  cudaDataType_t c_type = out_fp32 ? CUDA_R_32F : CUDA_R_16BF;
  return cublas_check(
      cublasGemmStridedBatchedEx(static_cast<cublasHandle_t>(cublas_), op_b, op_a, N, M, K,
                                 &alpha, B, CUDA_R_16BF, ldb, stride_b,
                                 A, CUDA_R_16BF, lda, stride_a,
                                 &beta, C, c_type, N, stride_c,
                                 batch_count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
      "cublasGemmStridedBatchedEx");
}

}  // namespace finfer::cuda
