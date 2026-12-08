#include "finfer/models/qwen4_gdn.hpp"

#include <cmath>
#include <cublas_v2.h>
#include <string>

namespace finfer::qwen4 {
namespace {

using bf16 = __nv_bfloat16;
using finfer::cuda::CudaBuffer;

constexpr int kConvW = 4;

__host__ __device__ __forceinline__ float b2f(bf16 v) { return __bfloat162float(v); }
__host__ __device__ __forceinline__ bf16 f2b(float v) { return __float2bfloat16(v); }

Status cuda_check(cudaError_t err, const char* ctx) {
  if (err == cudaSuccess) return Status::Ok();
  return Status::Error(ErrorCode::IoError, std::string(ctx) + ": " + cudaGetErrorString(err));
}

// Row-major C[M, N] = A[M, K] @ B[N, K]^T in BF16, same path as CudaContext::gemm_bf16_tn.
Status gemm_bf16_tn(cudaStream_t stream, const void* A, const void* B, void* C, int M, int N,
                    int K) {
  // shortcut: one leaked cuBLAS handle per calling thread; give the runner a context-owned
  // handle once it has one.
  thread_local cublasHandle_t handle = nullptr;
  if (handle == nullptr) {
    const auto st = cublasCreate(&handle);
    if (st != CUBLAS_STATUS_SUCCESS) {
      return Status::Error(ErrorCode::IoError, "cublasCreate failed");
    }
  }
  cublasSetStream(handle, stream);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const auto st = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF,
                               K, A, CUDA_R_16BF, K, &beta, C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F,
                               CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (st != CUBLAS_STATUS_SUCCESS) {
    return Status::Error(ErrorCode::IoError, "cublasGemmEx_bf16: cublas error " +
                                                 std::to_string(st));
  }
  return Status::Ok();
}

__global__ void k_conv1d_silu(const bf16* x, const bf16* w, bf16* y, int T, int qkv_dim) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(T) * qkv_dim) return;
  const int t = static_cast<int>(i / qkv_dim);
  const int c = static_cast<int>(i % qkv_dim);
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < kConvW; ++k) {
    const int tt = t - (kConvW - 1 - k);
    if (tt >= 0) acc += b2f(x[static_cast<size_t>(tt) * qkv_dim + c]) * b2f(w[c * kConvW + k]);
  }
  y[i] = f2b(acc / (1.0f + __expf(-acc)));
}

// One warp per (V head, 32-column tile); S stays in SMEM for all T.
__global__ void k_gdn_recurrent(const bf16* conv, const bf16* a_in, const bf16* b_in,
                                const bf16* A_log, const bf16* dt_bias, float* state, float* out,
                                int T, int hk, int hv, int d, int qkv_dim, int z_dim) {
  const int tiles = d >> 5;
  const int blk = blockIdx.x;
  const int tile = blk % tiles;
  const int h = blk / tiles;  // V head
  const int lane = threadIdx.x;
  const int vg = tile * 32 + lane;
  const int hk_i = h * hk / hv;  // V head -> K head (repeat hv/hk)
  const int d32 = d >> 5;
  float* S = state + static_cast<size_t>(h) * d * d;

  extern __shared__ float smem[];
  float* s_tile = smem;                             // [d][32]
  float* sq = smem + static_cast<size_t>(d) * 32;   // [d]
  float* sk = sq + d;                               // [d]

  for (int k = 0; k < d; ++k) s_tile[k * 32 + lane] = S[k * d + vg];

  const float inv_sqrt_d = rsqrtf(static_cast<float>(d));
  const float neg_exp_a = -__expf(b2f(A_log[h]));
  const float dtb = b2f(dt_bias[h]);

  for (int t = 0; t < T; ++t) {
    const bf16* row = conv + static_cast<size_t>(t) * qkv_dim;
    float q2 = 0.0f, k2 = 0.0f;
#pragma unroll
    for (int i = 0; i < d32; ++i) {
      const int idx = i * 32 + lane;
      const float qv = b2f(row[hk_i * d + idx]);
      const float kv = b2f(row[(hk + hk_i) * d + idx]);
      sq[idx] = qv;
      sk[idx] = kv;
      q2 += qv * qv;
      k2 += kv * kv;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      q2 += __shfl_xor_sync(0xffffffff, q2, off);
      k2 += __shfl_xor_sync(0xffffffff, k2, off);
    }
    const float q_scale = rsqrtf(q2 + 1e-6f) * inv_sqrt_d;
    const float k_scale = rsqrtf(k2 + 1e-6f);
#pragma unroll
    for (int i = 0; i < d32; ++i) {
      const int idx = i * 32 + lane;
      sq[idx] *= q_scale;
      sk[idx] *= k_scale;
    }
    __syncwarp();

    const float a = b2f(a_in[static_cast<size_t>(t) * hv + h]);
    const float bv = b2f(b_in[static_cast<size_t>(t) * hv + h]);
    const float x = a + dtb;
    const float sp = (x > 20.0f) ? x : log1pf(__expf(x));
    const float dec = __expf(neg_exp_a * sp);
    const float bet = 1.0f / (1.0f + __expf(-bv));
    const float vv = b2f(row[2 * hk * d + h * d + vg]);

    float kv_mem = 0.0f;
#pragma unroll 4
    for (int k = 0; k < d; ++k) kv_mem += s_tile[k * 32 + lane] * sk[k];
    const float delta = (vv - kv_mem * dec) * bet;

    float o_val = 0.0f;
#pragma unroll 4
    for (int k = 0; k < d; ++k) {
      const float s_new = s_tile[k * 32 + lane] * dec + sk[k] * delta;
      s_tile[k * 32 + lane] = s_new;
      o_val += s_new * sq[k];
    }
    out[static_cast<size_t>(t) * z_dim + h * d + vg] = o_val;
  }

#pragma unroll 4
  for (int k = 0; k < d; ++k) S[k * d + vg] = s_tile[k * 32 + lane];
}

__global__ void k_rmsnorm_gate(const float* o, const bf16* z, const bf16* w, bf16* out, int T,
                               int hv, int d, int z_dim) {
  const int idx = blockIdx.x;  // t * hv + head
  const int t = idx / hv;
  const int h = idx % hv;
  const int lane = threadIdx.x;
  const int d32 = d >> 5;
  extern __shared__ float v[];

  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < d32; ++i) {
    const int dcol = lane + i * 32;
    v[dcol] = o[static_cast<size_t>(t) * z_dim + h * d + dcol];
    ss += v[dcol] * v[dcol];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
  const float rms = rsqrtf(ss / static_cast<float>(d) + 1e-6f);
#pragma unroll
  for (int i = 0; i < d32; ++i) {
    const int dcol = lane + i * 32;
    const size_t off = static_cast<size_t>(t) * z_dim + h * d + dcol;
    const float gate = 1.0f / (1.0f + __expf(-b2f(z[off])));
    out[off] = f2b(v[dcol] * rms * b2f(w[dcol]) * gate);
  }
}

}  // namespace

Status qwen4_gdn_forward(const GdnLayerWeights& w, const GdnDims& dims, const bf16* x, bf16* out,
                         int T, float* state, cudaStream_t stream) {
  const int hk = dims.hk, hv = dims.hv, d = dims.d, qkv_dim = dims.qkv_dim, z_dim = dims.z_dim;
  if (T <= 0 || hk <= 0 || hv <= 0 || d <= 0 || (d & 31) != 0 || (hv % hk) != 0 ||
      dims.h <= 0 || qkv_dim != 2 * hk * d + hv * d || z_dim != hv * d) {
    return Status::Error(ErrorCode::InvalidArg, "qwen4_gdn_forward: invalid GdnDims");
  }

  // shortcut: per-call temporaries, pass a context-owned workspace when the runner lands
  const size_t tokens = static_cast<size_t>(T);
  auto qkv = CudaBuffer::alloc(tokens * qkv_dim * 2);
  auto z = CudaBuffer::alloc(tokens * z_dim * 2);
  auto a = CudaBuffer::alloc(tokens * hv * 2);
  auto b = CudaBuffer::alloc(tokens * hv * 2);
  auto conv = CudaBuffer::alloc(tokens * qkv_dim * 2);
  auto o_f32 = CudaBuffer::alloc(tokens * z_dim * sizeof(float));
  auto o_gated = CudaBuffer::alloc(tokens * z_dim * 2);
  if (!qkv.ok()) return qkv.status();
  if (!z.ok()) return z.status();
  if (!a.ok()) return a.status();
  if (!b.ok()) return b.status();
  if (!conv.ok()) return conv.status();
  if (!o_f32.ok()) return o_f32.status();
  if (!o_gated.ok()) return o_gated.status();

  auto gemm = [&](const void* A, const CudaBuffer& B, void* C, int M, int N, int K) {
    return gemm_bf16_tn(stream, A, B.ptr, C, M, N, K);
  };
  Status st = gemm(x, w.in_qkv, qkv.value().ptr, T, qkv_dim, dims.h);
  if (!st.ok()) return st;
  st = gemm(x, w.in_z, z.value().ptr, T, z_dim, dims.h);
  if (!st.ok()) return st;
  st = gemm(x, w.in_a, a.value().ptr, T, hv, dims.h);
  if (!st.ok()) return st;
  st = gemm(x, w.in_b, b.value().ptr, T, hv, dims.h);
  if (!st.ok()) return st;

  constexpr int kConvThreads = 256;
  const int conv_blocks = static_cast<int>((tokens * qkv_dim + kConvThreads - 1) / kConvThreads);
  k_conv1d_silu<<<conv_blocks, kConvThreads, 0, stream>>>(
      static_cast<const bf16*>(qkv.value().ptr), static_cast<const bf16*>(w.conv_w.ptr),
      static_cast<bf16*>(conv.value().ptr), T, qkv_dim);

  const int tiles = d >> 5;
  const size_t rec_smem = (static_cast<size_t>(d) * 32 + 2 * d) * sizeof(float);
  k_gdn_recurrent<<<hv * tiles, 32, rec_smem, stream>>>(
      static_cast<const bf16*>(conv.value().ptr), static_cast<const bf16*>(a.value().ptr),
      static_cast<const bf16*>(b.value().ptr), static_cast<const bf16*>(w.a_log.ptr),
      static_cast<const bf16*>(w.dt_bias.ptr), state, static_cast<float*>(o_f32.value().ptr), T, hk,
      hv, d, qkv_dim, z_dim);

  k_rmsnorm_gate<<<T * hv, 32, static_cast<size_t>(d) * sizeof(float), stream>>>(
      static_cast<const float*>(o_f32.value().ptr), static_cast<const bf16*>(z.value().ptr),
      static_cast<const bf16*>(w.norm_w.ptr), static_cast<bf16*>(o_gated.value().ptr), T, hv, d,
      z_dim);

  st = gemm(o_gated.value().ptr, w.out_proj, out, T, dims.h, z_dim);
  if (!st.ok()) return st;
  return cuda_check(cudaGetLastError(), "qwen4_gdn_forward");
}
}  // namespace finfer::qwen4
