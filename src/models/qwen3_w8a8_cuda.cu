#include "finfer/models/qwen3_w8a8_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <vector>

#include "finfer/core/json.hpp"
#include "finfer/runtime/safetensors.hpp"

namespace finfer::cuda {
namespace {

using bf16 = __nv_bfloat16;

#define Q3_CUDA_CHECK(call)                                                                \
  do {                                                                                     \
    cudaError_t err__ = (call);                                                            \
    if (err__ != cudaSuccess) {                                                            \
      return Status::Error(ErrorCode::IoError,                                             \
                           std::string(#call) + ": " + cudaGetErrorString(err__));         \
    }                                                                                      \
  } while (0)

// Exact 128-element sign vector matching PyTorch `torch.Generator(device='cpu').manual_seed(0)`
// used by QuanTools `hadamard_matrix(128, seed=0)` (H_s0 = diag(signs) @ H_sylvester(128)).
__constant__ float c_hadamard_signs_s0[128] = {
    -1.f,  1.f,  1.f, -1.f,  1.f,  1.f,  1.f,  1.f,  1.f,  1.f,  1.f, -1.f, -1.f,  1.f, -1.f, -1.f,
    -1.f, -1.f, -1.f,  1.f, -1.f,  1.f,  1.f, -1.f, -1.f,  1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f,
     1.f, -1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f, -1.f,  1.f, -1.f,  1.f,  1.f,  1.f,  1.f,  1.f,
    -1.f,  1.f, -1.f,  1.f,  1.f,  1.f,  1.f, -1.f,  1.f, -1.f, -1.f,  1.f,  1.f, -1.f,  1.f, -1.f,
     1.f, -1.f, -1.f, -1.f, -1.f, -1.f,  1.f,  1.f, -1.f, -1.f, -1.f,  1.f,  1.f, -1.f,  1.f, -1.f,
    -1.f,  1.f, -1.f,  1.f,  1.f,  1.f,  1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f, -1.f,  1.f, -1.f,
    -1.f,  1.f,  1.f, -1.f,  1.f, -1.f, -1.f,  1.f, -1.f, -1.f, -1.f,  1.f,  1.f, -1.f,  1.f, -1.f,
    -1.f, -1.f, -1.f, -1.f,  1.f, -1.f,  1.f, -1.f,  1.f,  1.f,  1.f,  1.f,  1.f, -1.f,  1.f,  1.f,
};

// In-register 128-element orthonormal FWHT across one 32-thread warp (4 elements per lane).
// Computes x @ (diag(signs) @ H_sylvester(128)) = (x * signs) @ H_sylvester(128).
__device__ __forceinline__ void warp_fwht128(float& v0, float& v1, float& v2, float& v3,
                                             int lane, bool use_seed0) {
  if (use_seed0) {
    int base = lane * 4;
    v0 *= c_hadamard_signs_s0[base + 0];
    v1 *= c_hadamard_signs_s0[base + 1];
    v2 *= c_hadamard_signs_s0[base + 2];
    v3 *= c_hadamard_signs_s0[base + 3];
  }
  // Stride 1
  float a0 = v0 + v1;
  float a1 = v0 - v1;
  float a2 = v2 + v3;
  float a3 = v2 - v3;
  // Stride 2
  v0 = a0 + a2;
  v1 = a1 + a3;
  v2 = a0 - a2;
  v3 = a1 - a3;
  // Strides 4, 8, 16, 32, 64 across warp lanes
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    float o0 = __shfl_xor_sync(0xffffffff, v0, mask);
    float o1 = __shfl_xor_sync(0xffffffff, v1, mask);
    float o2 = __shfl_xor_sync(0xffffffff, v2, mask);
    float o3 = __shfl_xor_sync(0xffffffff, v3, mask);
    bool hi = (lane & mask) != 0;
    v0 = hi ? (o0 - v0) : (v0 + o0);
    v1 = hi ? (o1 - v1) : (v1 + o1);
    v2 = hi ? (o2 - v2) : (v2 + o2);
    v3 = hi ? (o3 - v3) : (v3 + o3);
  }
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  v0 *= kInvSqrt128;
  v1 *= kInvSqrt128;
  v2 *= kInvSqrt128;
  v3 *= kInvSqrt128;
}

__device__ __forceinline__ int8_t quant_i8_val(float v, float inv_scale) {
  int q = __float2int_rn(v * inv_scale);
  q = max(-127, min(127, q));
  return static_cast<int8_t>(q);
}

// ============================================================================
// Core Elementwise / Norm / Quantization / Rotation Kernels
// ============================================================================

__global__ void k_q3_embed_lookup(const int32_t* token_ids, const bf16* embed_w, bf16* out,
                                  int T, int H) {
  int t = blockIdx.x;
  if (t >= T) return;
  int tok = token_ids[t];
  const uint4* src = reinterpret_cast<const uint4*>(embed_w + static_cast<size_t>(tok) * H);
  uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * H);
  int H8 = H >> 3;
  for (int i = threadIdx.x; i < H8; i += blockDim.x) dst[i] = src[i];
}

// Standard Qwen3 RMSNorm (y = x * rsqrt(mean(x^2)+eps) * w) fused with dynamic per-token INT8 quant.
// Optionally fuses residual add (x += delta) when delta != nullptr.
__global__ void k_q3_rmsnorm_quant_i8(bf16* x, const bf16* delta, const bf16* w,
                                      int8_t* out_i8, float* out_scale,
                                      int T, int H, float eps) {
  int t = blockIdx.x;
  if (t >= T) return;
  const int H8 = H >> 3;
  uint4* xr8 = reinterpret_cast<uint4*>(x + static_cast<size_t>(t) * H);
  const uint4* dr8 = delta ? reinterpret_cast<const uint4*>(delta + static_cast<size_t>(t) * H) : nullptr;
  const uint4* w8 = reinterpret_cast<const uint4*>(w);

  float sum_sq = 0.0f;
  for (int i = threadIdx.x; i < H8; i += blockDim.x) {
    uint4 xv = xr8[i];
    bf16* xb = reinterpret_cast<bf16*>(&xv);
    if (dr8) {
      uint4 dv = dr8[i];
      const bf16* db = reinterpret_cast<const bf16*>(&dv);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float s = __bfloat162float(xb[k]) + __bfloat162float(db[k]);
        xb[k] = __float2bfloat16(s);
        sum_sq += s * s;
      }
      xr8[i] = xv;
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float s = __bfloat162float(xb[k]);
        sum_sq += s * s;
      }
    }
  }

  __shared__ float smem[32];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
  if (lane == 0) smem[warp] = sum_sq;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  float inv_rms = smem[0];

  // Pass 2: compute normalized values in shared memory (H=1024 -> 4 KiB) and reduce absmax
  __shared__ float y_buf[1024];
  float max_abs = 0.0f;
  for (int i = threadIdx.x; i < H8; i += blockDim.x) {
    uint4 xv = xr8[i];
    uint4 wv = w8[i];
    const bf16* xb = reinterpret_cast<const bf16*>(&xv);
    const bf16* wb = reinterpret_cast<const bf16*>(&wv);
    int base = i * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float val = __bfloat162float(xb[k]) * inv_rms * __bfloat162float(wb[k]);
      y_buf[base + k] = val;
      max_abs = fmaxf(max_abs, fabsf(val));
    }
  }

  for (int off = 16; off > 0; off >>= 1) max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffff, max_abs, off));
  if (lane == 0) smem[warp] = max_abs;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    if (lane == 0) {
      float sc = fmaxf(v / 127.0f, 1e-8f);
      smem[0] = sc;
      out_scale[t] = sc;
    }
  }
  __syncthreads();
  float inv_sc = 1.0f / smem[0];

  int8_t* dst = out_i8 + static_cast<size_t>(t) * H;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    dst[i] = quant_i8_val(y_buf[i], inv_sc);
  }
}

// Dynamic per-token INT8 quantization for arbitrary width D (e.g. o_proj input D=2048).
__global__ void k_q3_quant_bf16_to_i8(const bf16* x, int8_t* out_i8, float* out_scale, int T, int D) {
  int t = blockIdx.x;
  if (t >= T) return;
  const int D8 = D >> 3;
  const uint4* xr8 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * D);
  float max_abs = 0.0f;
  for (int i = threadIdx.x; i < D8; i += blockDim.x) {
    uint4 xv = xr8[i];
    const bf16* xb = reinterpret_cast<const bf16*>(&xv);
#pragma unroll
    for (int k = 0; k < 8; ++k) max_abs = fmaxf(max_abs, fabsf(__bfloat162float(xb[k])));
  }
  __shared__ float smem[32];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffff, max_abs, off));
  if (lane == 0) smem[warp] = max_abs;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    if (lane == 0) {
      float sc = fmaxf(v / 127.0f, 1e-8f);
      smem[0] = sc;
      out_scale[t] = sc;
    }
  }
  __syncthreads();
  float inv_sc = 1.0f / smem[0];
  int8_t* dst = out_i8 + static_cast<size_t>(t) * D;
  for (int i = threadIdx.x; i < D8; i += blockDim.x) {
    uint4 xv = xr8[i];
    const bf16* xb = reinterpret_cast<const bf16*>(&xv);
    int base = i * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) dst[base + k] = quant_i8_val(__bfloat162float(xb[k]), inv_sc);
  }
}

// Fused SwiGLU (silu(gate) * up) + R4 Block-128 Seeded FWHT + Dynamic Per-Token INT8 Quant!
// Grid: (T,), Block: (256,) (8 warps process 24 blocks of 128 dims = 3072 = kInter).
__global__ void k_q3_swiglu_r4_quant_i8(const bf16* gate_up, int8_t* out_i8, float* out_scale,
                                        int T, int I, bool apply_r4, bool r4_seed0) {
  int t = blockIdx.x;
  if (t >= T) return;
  const bf16* row = gate_up + static_cast<size_t>(t) * (2 * I);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;
  const int n_blocks = I >> 7;  // I / 128 = 24

  __shared__ float buf[3072];  // 12 KiB
  __shared__ float smem[32];

  float max_abs = 0.0f;
  for (int blk = warp; blk < n_blocks; blk += num_warps) {
    int base = blk * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float g = __bfloat162float(row[base + k]);
      float u = __bfloat162float(row[I + base + k]);
      v[k] = (g / (1.0f + expf(-g))) * u;
    }
    if (apply_r4) {
      warp_fwht128(v[0], v[1], v[2], v[3], lane, r4_seed0);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      buf[base + k] = v[k];
      max_abs = fmaxf(max_abs, fabsf(v[k]));
    }
  }

  for (int off = 16; off > 0; off >>= 1) max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffff, max_abs, off));
  if (lane == 0) smem[warp] = max_abs;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < num_warps) ? smem[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    if (lane == 0) {
      float sc = fmaxf(v / 127.0f, 1e-8f);
      smem[0] = sc;
      out_scale[t] = sc;
    }
  }
  __syncthreads();
  float inv_sc = 1.0f / smem[0];
  int8_t* dst = out_i8 + static_cast<size_t>(t) * I;
  for (int i = threadIdx.x; i < I; i += blockDim.x) {
    dst[i] = quant_i8_val(buf[i], inv_sc);
  }
}

// ============================================================================
// W8A8 INT8 Linear Kernels:
//   1. Custom Fused __dp4a Vectorized Weight-Reuse GEMV (M <= 8)
//   2. cuBLASLt IMMA INT8 Tensor Core + Coalesced Dequant Epilogue (M > 8)
// ============================================================================

template <int kMaxM, bool kAddResidual>
__global__ void k_w8a8_gemv_dp4a(const int8_t* __restrict__ x_i8,
                                 const float* __restrict__ x_scale,
                                 const int8_t* __restrict__ w_i8,
                                 const float* __restrict__ w_scale,
                                 bf16* __restrict__ out,
                                 int M, int N, int K) {
  // 4 warps per block (128 threads); each warp computes 1 output row n for all m in 0..M-1!
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (n >= N) return;

  const int K16 = K >> 4;  // K / 16 (int4 = 16x int8_t!)
  const int4* w_row = reinterpret_cast<const int4*>(w_i8 + static_cast<size_t>(n) * K);

  int32_t acc[kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) acc[m] = 0;

  for (int i = lane; i < K16; i += 32) {
    int4 wv = w_row[i];
#pragma unroll
    for (int m = 0; m < kMaxM; ++m) {
      if (m < M) {
        const int4* x_row = reinterpret_cast<const int4*>(x_i8 + static_cast<size_t>(m) * K);
        int4 xv = x_row[i];
        int32_t a = acc[m];
        a = __dp4a(xv.x, wv.x, a);
        a = __dp4a(xv.y, wv.y, a);
        a = __dp4a(xv.z, wv.z, a);
        a = __dp4a(xv.w, wv.w, a);
        acc[m] = a;
      }
    }
  }

  float ws = w_scale[n];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (m < M) {
      int32_t sum = acc[m];
      for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
      if (lane == 0) {
        float val = static_cast<float>(sum) * x_scale[m] * ws;
        bf16* dst = out + static_cast<size_t>(m) * N + n;
        if constexpr (kAddResidual) {
          *dst = __float2bfloat16(__bfloat162float(*dst) + val);
        } else {
          *dst = __float2bfloat16(val);
        }
      }
    }
  }
}

template <bool kAddResidual>
__global__ void k_dequant_i32_to_bf16(const int32_t* __restrict__ c_i32,
                                      const float* __restrict__ x_scale,
                                      const float* __restrict__ w_scale,
                                      bf16* __restrict__ out,
                                      int M, int N) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = M * N;
  if (idx >= total) return;
  int m = idx / N;
  int n = idx % N;
  float val = static_cast<float>(c_i32[idx]) * x_scale[m] * w_scale[n];
  if constexpr (kAddResidual) {
    out[idx] = __float2bfloat16(__bfloat162float(out[idx]) + val);
  } else {
    out[idx] = __float2bfloat16(val);
  }
}

// ============================================================================
// Fused QK-Norm + NeoX RoPE (theta=1e6) + R3 Block-128 FWHT + 2D [16, 64] INT8 KV Cache
// ============================================================================

__device__ __forceinline__ void apply_neox_rope_warp(float& v0, float& v1, float& v2, float& v3,
                                                     int lane, int pos, float rope_theta) {
  // NeoX half-rotation: dims [0..63] pair with [64..127], i.e. lane [0..15] pairs with lane+16!
  int pair_lane = lane ^ 16;
  float p0 = __shfl_sync(0xffffffff, v0, pair_lane);
  float p1 = __shfl_sync(0xffffffff, v1, pair_lane);
  float p2 = __shfl_sync(0xffffffff, v2, pair_lane);
  float p3 = __shfl_sync(0xffffffff, v3, pair_lane);

  int base = (lane & 15) * 4;
  bool is_hi = (lane >= 16);
  float vals[4] = {v0, v1, v2, v3};
  float peers[4] = {p0, p1, p2, p3};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    int d = base + k;  // 0..63
    float inv_freq = 1.0f / powf(rope_theta, static_cast<float>(2 * d) / 128.0f);
    float ang = static_cast<float>(pos) * inv_freq;
    float c = cosf(ang), s = sinf(ang);
    // rotate_half: lo gets -hi, hi gets +lo
    vals[k] = is_hi ? (vals[k] * c + peers[k] * s) : (vals[k] * c - peers[k] * s);
  }
  v0 = vals[0];
  v1 = vals[1];
  v2 = vals[2];
  v3 = vals[3];
}

// Prefill step 1: QK-Norm + RoPE + R3 FWHT -> q_out[T, 16, 128] (bf16), k_tmp[T, 8, 128] (bf16),
// and copy v from fused QKV -> v_tmp[T, 8, 128] (bf16).
// Grid: (T, kQHeads + kKvHeads) = (T, 24), Block: (32,) (1 warp per head).
__global__ void k_q3_qknorm_rope_r3_prefill(const bf16* qkv, const bf16* q_norm_w, const bf16* k_norm_w,
                                            bf16* q_out, bf16* k_tmp, bf16* v_tmp,
                                            int T, int start_pos, float eps, float rope_theta,
                                            bool apply_r3, bool r3_seed0) {
  int t = blockIdx.x;
  int h_all = blockIdx.y;
  int lane = threadIdx.x;
  if (t >= T) return;

  constexpr int kQDim = 16 * 128;   // 2048
  constexpr int kKvDim = 8 * 128;   // 1024
  constexpr int kQkvDim = kQDim + 2 * kKvDim;  // 4096
  const bf16* row = qkv + static_cast<size_t>(t) * kQkvDim;
  int pos = start_pos + t;

  if (h_all < 16) {
    int h = h_all;
    const bf16* src = row + h * 128 + lane * 4;
    float v0 = __bfloat162float(src[0]);
    float v1 = __bfloat162float(src[1]);
    float v2 = __bfloat162float(src[2]);
    float v3 = __bfloat162float(src[3]);
    float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    float inv = rsqrtf(ss / 128.0f + eps);
    int b = lane * 4;
    v0 *= inv * __bfloat162float(q_norm_w[b + 0]);
    v1 *= inv * __bfloat162float(q_norm_w[b + 1]);
    v2 *= inv * __bfloat162float(q_norm_w[b + 2]);
    v3 *= inv * __bfloat162float(q_norm_w[b + 3]);

    apply_neox_rope_warp(v0, v1, v2, v3, lane, pos, rope_theta);
    if (apply_r3) warp_fwht128(v0, v1, v2, v3, lane, r3_seed0);

    bf16* dst = q_out + (static_cast<size_t>(t) * 16 + h) * 128 + b;
    dst[0] = __float2bfloat16(v0);
    dst[1] = __float2bfloat16(v1);
    dst[2] = __float2bfloat16(v2);
    dst[3] = __float2bfloat16(v3);
  } else {
    int h = h_all - 16;
    const bf16* k_src = row + kQDim + h * 128 + lane * 4;
    float v0 = __bfloat162float(k_src[0]);
    float v1 = __bfloat162float(k_src[1]);
    float v2 = __bfloat162float(k_src[2]);
    float v3 = __bfloat162float(k_src[3]);
    float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    float inv = rsqrtf(ss / 128.0f + eps);
    int b = lane * 4;
    v0 *= inv * __bfloat162float(k_norm_w[b + 0]);
    v1 *= inv * __bfloat162float(k_norm_w[b + 1]);
    v2 *= inv * __bfloat162float(k_norm_w[b + 2]);
    v3 *= inv * __bfloat162float(k_norm_w[b + 3]);

    apply_neox_rope_warp(v0, v1, v2, v3, lane, pos, rope_theta);
    if (apply_r3) warp_fwht128(v0, v1, v2, v3, lane, r3_seed0);

    bf16* k_dst = k_tmp + (static_cast<size_t>(t) * 8 + h) * 128 + b;
    k_dst[0] = __float2bfloat16(v0);
    k_dst[1] = __float2bfloat16(v1);
    k_dst[2] = __float2bfloat16(v2);
    k_dst[3] = __float2bfloat16(v3);

    const bf16* v_src = row + kQDim + kKvDim + h * 128 + b;
    bf16* v_dst = v_tmp + (static_cast<size_t>(t) * 8 + h) * 128 + b;
    v_dst[0] = v_src[0];
    v_dst[1] = v_src[1];
    v_dst[2] = v_src[2];
    v_dst[3] = v_src[3];
  }
}

// Indexing helpers for Paged 2D [16, 64] INT8 KV Cache:
// kv_data:   [num_pages, kLayers, 2 (K=0,V=1), kKvHeads=8, 64, 128]
// kv_scales: [num_pages, kLayers, 2 (K=0,V=1), kKvHeads=8, 4 (tb), 2 (db)]
__device__ __forceinline__ size_t kv_data_offset(int phys_page, int layer, int kv_kind, int head,
                                                 int tok_in_page, int dim) {
  return (((((static_cast<size_t>(phys_page) * 28 + layer) * 2 + kv_kind) * 8 + head) * 64 +
           tok_in_page) *
          128) +
         dim;
}

__device__ __forceinline__ size_t kv_scale_offset(int phys_page, int layer, int kv_kind, int head,
                                                  int tb, int db) {
  return (((((static_cast<size_t>(phys_page) * 28 + layer) * 2 + kv_kind) * 8 + head) * 4 + tb) * 2) +
         db;
}

// Prefill step 2: Quantize K and V into 2D [16, 64] INT8 blocks in paged KV pool!
// Grid: (num_t_blocks, 8 kv_heads * 2 kv_kind * 2 d_blocks = 32), Block: (64,) (1 thread per dim in 64-dim block).
__global__ void k_q3_kv8_block_store_prefill(const bf16* k_tmp, const bf16* v_tmp,
                                             int8_t* kv_data, float* kv_scales,
                                             const int32_t* page_table_slot,
                                             int layer, int start_pos, int T) {
  const int first_tb = start_pos >> 4;
  const int g_tb = first_tb + blockIdx.x;
  const int blk_start = g_tb << 4;
  const int blk_end = blk_start + 16;
  const int write_lo = max(blk_start, start_pos);
  const int write_hi = min(blk_end, start_pos + T);
  if (write_lo >= write_hi) return;

  const int idx_y = blockIdx.y;
  const int db = idx_y & 1;           // 0..1 (dims 0..63 or 64..127)
  const int kv_kind = (idx_y >> 1) & 1;  // 0=K, 1=V
  const int head = idx_y >> 2;        // 0..7
  const int d_in_blk = threadIdx.x;   // 0..63
  const int dim = db * 64 + d_in_blk;

  const int log_page = blk_start >> 6;
  const int phys_page = page_table_slot[log_page];
  const int tb_in_page = (blk_start >> 4) & 3;
  const int page_base_tok = tb_in_page * 16;

  const bf16* src_buf = (kv_kind == 0) ? k_tmp : v_tmp;
  float local_max = 0.0f;
  for (int p = write_lo; p < write_hi; ++p) {
    int t = p - start_pos;
    float val = __bfloat162float(src_buf[(static_cast<size_t>(t) * 8 + head) * 128 + dim]);
    local_max = fmaxf(local_max, fabsf(val));
  }

  // Reduce max across 64 threads (2 warps)
  __shared__ float smem[2];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, off));
  if (lane == 0) smem[warp] = local_max;
  __syncthreads();
  float blk_max = fmaxf(smem[0], smem[1]);

  size_t sc_off = kv_scale_offset(phys_page, layer, kv_kind, head, tb_in_page, db);
  bool has_prior = (write_lo > blk_start);
  float old_scale = has_prior ? kv_scales[sc_off] : 0.0f;
  float new_scale = fmaxf(blk_max / 127.0f, 1e-8f);
  if (has_prior && old_scale > new_scale) {
    new_scale = old_scale;
  }

  // If appending into an existing partial 16-token block and scale grew, rescale prior int8 tokens in-place!
  if (has_prior && new_scale > old_scale && old_scale > 0.0f) {
    float ratio = old_scale / new_scale;
    int n_prior = write_lo - blk_start;
    for (int off_t = 0; off_t < n_prior; ++off_t) {
      size_t doff = kv_data_offset(phys_page, layer, kv_kind, head, page_base_tok + off_t, dim);
      float scaled = static_cast<float>(kv_data[doff]) * ratio;
      int q = max(-127, min(127, __float2int_rn(scaled)));
      kv_data[doff] = static_cast<int8_t>(q);
    }
  }

  float inv_sc = 1.0f / new_scale;
  for (int p = write_lo; p < write_hi; ++p) {
    int t = p - start_pos;
    int off_t = p - blk_start;
    float val = __bfloat162float(src_buf[(static_cast<size_t>(t) * 8 + head) * 128 + dim]);
    size_t doff = kv_data_offset(phys_page, layer, kv_kind, head, page_base_tok + off_t, dim);
    kv_data[doff] = quant_i8_val(val, inv_sc);
  }
  if (threadIdx.x == 0) {
    kv_scales[sc_off] = new_scale;
  }
}

// Batched decode fused kernel: QK-Norm + RoPE + R3 FWHT + 2D [16, 64] INT8 KV update!
// Grid: (B, 16 Q heads + 8 KV heads = 24), Block: (32,) (1 warp per head).
__global__ void k_q3_qknorm_rope_r3_kv8_decode(const bf16* qkv, const bf16* q_norm_w, const bf16* k_norm_w,
                                               bf16* q_out, int8_t* kv_data, float* kv_scales,
                                               const int* slots, const int* positions,
                                               const int32_t* page_tables, int max_pages_per_slot,
                                               int layer, int B, float eps, float rope_theta,
                                               bool apply_r3, bool r3_seed0) {
  int b = blockIdx.x;
  int h_all = blockIdx.y;
  int lane = threadIdx.x;
  if (b >= B) return;

  constexpr int kQDim = 2048;
  constexpr int kKvDim = 1024;
  constexpr int kQkvDim = 4096;
  const bf16* row = qkv + static_cast<size_t>(b) * kQkvDim;
  int pos = positions[b];

  if (h_all < 16) {
    int h = h_all;
    int d0 = lane * 4;
    const bf16* src = row + h * 128 + d0;
    float v0 = __bfloat162float(src[0]);
    float v1 = __bfloat162float(src[1]);
    float v2 = __bfloat162float(src[2]);
    float v3 = __bfloat162float(src[3]);
    float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    float inv = rsqrtf(ss / 128.0f + eps);
    v0 *= inv * __bfloat162float(q_norm_w[d0 + 0]);
    v1 *= inv * __bfloat162float(q_norm_w[d0 + 1]);
    v2 *= inv * __bfloat162float(q_norm_w[d0 + 2]);
    v3 *= inv * __bfloat162float(q_norm_w[d0 + 3]);
    apply_neox_rope_warp(v0, v1, v2, v3, lane, pos, rope_theta);
    if (apply_r3) warp_fwht128(v0, v1, v2, v3, lane, r3_seed0);
    bf16* dst = q_out + (static_cast<size_t>(b) * 16 + h) * 128 + d0;
    dst[0] = __float2bfloat16(v0);
    dst[1] = __float2bfloat16(v1);
    dst[2] = __float2bfloat16(v2);
    dst[3] = __float2bfloat16(v3);
  } else {
    int h = h_all - 16;
    int slot = slots[b];
    int log_page = pos >> 6;
    int phys_page = page_tables[static_cast<size_t>(slot) * max_pages_per_slot + log_page];
    int tok_in_page = pos & 63;
    int tb = tok_in_page >> 4;   // 0..3
    int off_t = tok_in_page & 15;  // 0..15
    int page_base_tok = tb * 16;
    int d0 = lane * 4;
    int db = lane >> 4;  // lanes 0..15 -> db=0 (dims 0..63), lanes 16..31 -> db=1 (dims 64..127)

    auto write_kv_vec = [&](int kv_kind, float x0, float x1, float x2, float x3) {
      float m = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
      // Reduce within half-warp (16 lanes = 64 dims = 1 d_blk!)
      for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, off));
      size_t sc_off = kv_scale_offset(phys_page, layer, kv_kind, h, tb, db);
      float new_sc = fmaxf(m / 127.0f, 1e-8f);
      if (off_t > 0) {
        float old_sc = kv_scales[sc_off];
        if (old_sc >= new_sc) {
          new_sc = old_sc;
        } else if (old_sc > 0.0f) {
          float ratio = old_sc / new_sc;
          for (int pt = 0; pt < off_t; ++pt) {
            size_t po = kv_data_offset(phys_page, layer, kv_kind, h, page_base_tok + pt, d0);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              int q = max(-127, min(127, __float2int_rn(static_cast<float>(kv_data[po + k]) * ratio)));
              kv_data[po + k] = static_cast<int8_t>(q);
            }
          }
          if ((lane & 15) == 0) kv_scales[sc_off] = new_sc;
        }
      } else {
        if ((lane & 15) == 0) kv_scales[sc_off] = new_sc;
      }
      float inv_sc = 1.0f / new_sc;
      size_t doff = kv_data_offset(phys_page, layer, kv_kind, h, tok_in_page, d0);
      kv_data[doff + 0] = quant_i8_val(x0, inv_sc);
      kv_data[doff + 1] = quant_i8_val(x1, inv_sc);
      kv_data[doff + 2] = quant_i8_val(x2, inv_sc);
      kv_data[doff + 3] = quant_i8_val(x3, inv_sc);
    };

    // K: norm + RoPE + R3 FWHT + 2D [16, 64] INT8 store
    const bf16* k_src = row + kQDim + h * 128 + d0;
    float k0 = __bfloat162float(k_src[0]);
    float k1 = __bfloat162float(k_src[1]);
    float k2 = __bfloat162float(k_src[2]);
    float k3 = __bfloat162float(k_src[3]);
    float ss = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    float inv = rsqrtf(ss / 128.0f + eps);
    k0 *= inv * __bfloat162float(k_norm_w[d0 + 0]);
    k1 *= inv * __bfloat162float(k_norm_w[d0 + 1]);
    k2 *= inv * __bfloat162float(k_norm_w[d0 + 2]);
    k3 *= inv * __bfloat162float(k_norm_w[d0 + 3]);
    apply_neox_rope_warp(k0, k1, k2, k3, lane, pos, rope_theta);
    if (apply_r3) warp_fwht128(k0, k1, k2, k3, lane, r3_seed0);
    write_kv_vec(0, k0, k1, k2, k3);

    // V: R2 already offline-fused into v_proj -> 2D [16, 64] INT8 store
    const bf16* v_src = row + kQDim + kKvDim + h * 128 + d0;
    write_kv_vec(1, __bfloat162float(v_src[0]), __bfloat162float(v_src[1]),
                 __bfloat162float(v_src[2]), __bfloat162float(v_src[3]));
  }
}

// ============================================================================
// Paged 2D [16, 64] INT8 GQA Attention Kernels (Prefill + Split-KV Decode)
// ============================================================================

// SM89 Tensor Core INT8 FlashAttention for 2D [16, 64] INT8 Paged KV Cache!
// Tile: Br = 32 query tokens x 2 GQA Q-heads = 64 queries (4 warps x 16 queries/warp), Bc = 16 KV tokens.
// - Q_i8 @ K_i8^T runs on SM89 INT8 Tensor Cores (wmma 16x16x16 signed char -> int32), split across the
//   two 64-dim KV scale blocks (d=0..63 and d=64..127) with exact per-block dequant scaling!
// - P_f16 @ V_f16 runs on SM89 FP16 Tensor Cores (wmma 16x16x16 half -> float) with online FlashAttention softmax.
// Grid: ((T + 31) / 32, 8 KV heads), Block: (128,) (4 warps), Dynamic SMEM: sizeof(TcAttnSmem) (~57.3 KiB).
struct alignas(16) TcAttnSmem {
  int8_t s_q_i8[4][16][128];   // 8192 B
  int8_t s_k[16][128];         // 2048 B
  half s_v_h[16][128];         // 4096 B
  int32_t s_tmp0[4][16][16];   // 4096 B
  int32_t s_tmp1[4][16][16];   // 4096 B
  half s_p_h[4][16][16];       // 2048 B
  float s_q_sc[4][16][2];      // 512 B
  float s_m[4][16];            // 256 B
  float s_l[4][16];            // 256 B
  float s_alpha[4][16];        // 256 B
  float s_ksc[2];              // 8 B
  float s_vsc[2];              // 8 B
  // Total = 25,872 bytes (~25.3 KiB) -> 3-4 resident blocks per SM on SM89!
};

__global__ void k_q3_attn_prefill_kv8_tc(const bf16* q_buf, const int8_t* kv_data, const float* kv_scales,
                                         const int32_t* page_table_slot, bf16* out_buf,
                                         int layer, int start_pos, int T) {
  namespace wmma = nvcuda::wmma;
  extern __shared__ uint8_t smem_raw[];
  TcAttnSmem& sm = *reinterpret_cast<TcAttnSmem*>(smem_raw);

  const int t_base = blockIdx.x * 32;
  const int kvh = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;   // 0..31

  const int gqa_sub = warp >> 1;
  const int q_half = warp & 1;
  const int qh = kvh * 2 + gqa_sub;
  const int warp_t_base = t_base + q_half * 16;
  const int max_kv_len = start_pos + min(t_base + 32, T);
  constexpr float kAttnScale = 0.08838834764831845f;  // 1 / sqrt(128)

  // Step 1: Load & quantize 16x128 Q tile into per-row, per-half-head (64-dim) INT8
  const int d0 = lane * 4;
  const int db = lane >> 4;
  for (int r = 0; r < 16; ++r) {
    int t = warp_t_base + r;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (t < T) {
      const bf16* qp = q_buf + (static_cast<size_t>(t) * 16 + qh) * 128 + d0;
      v0 = __bfloat162float(qp[0]) * kAttnScale;
      v1 = __bfloat162float(qp[1]) * kAttnScale;
      v2 = __bfloat162float(qp[2]) * kAttnScale;
      v3 = __bfloat162float(qp[3]) * kAttnScale;
    }
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    float q_sc = fmaxf(amax / 127.0f, 1e-8f);
    float inv_sc = (t < T) ? (1.0f / q_sc) : 0.0f;
    if ((lane & 15) == 0) sm.s_q_sc[warp][r][db] = (t < T) ? q_sc : 0.0f;
    sm.s_q_i8[warp][r][d0 + 0] = quant_i8_val(v0, inv_sc);
    sm.s_q_i8[warp][r][d0 + 1] = quant_i8_val(v1, inv_sc);
    sm.s_q_i8[warp][r][d0 + 2] = quant_i8_val(v2, inv_sc);
    sm.s_q_i8[warp][r][d0 + 3] = quant_i8_val(v3, inv_sc);
  }
  if (lane < 16) {
    sm.s_m[warp][lane] = -1e30f;
    sm.s_l[warp][lane] = 0.0f;
  }

  // Keep ALL 8 output tiles (16 x 128 FP32) permanently in WMMA accumulator registers!
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc[8];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) wmma::fill_fragment(o_acc[nt], 0.0f);

  // Pre-load Q_i8 WMMA fragments into registers? (8 tiles = 8 small int32x2 frags -> saves 8 SMEM loads per KV block!)
  wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> qa_reg[8];
  __syncwarp();
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    wmma::load_matrix_sync(qa_reg[kt], reinterpret_cast<const signed char*>(&sm.s_q_i8[warp][0][kt * 16]), 128);
  }
  __syncthreads();

  const int r0_acc = lane >> 2;       // SM80/89 wmma 16x16x16 float accumulator row for x[0,1,4,5]
  const int r1_acc = r0_acc + 8;      // row for x[2,3,6,7]
  const int warp_max_kv_len = start_pos + min(warp_t_base + 16, T);
  const bool warp_active = (warp_t_base < T);

  // Step 2: Stream over 16-token KV blocks (exact 1:1 match with kKvBlockT=16)
  for (int blk_base = 0; blk_base < max_kv_len; blk_base += 16) {
    const int log_page = blk_base >> 6;
    const int phys_page = page_table_slot[log_page];
    const int tb = (blk_base >> 4) & 3;
    const int blk_end = min(blk_base + 16, max_kv_len);
    const int blk_cnt = blk_end - blk_base;
    const int page_tok0 = tb * 16;

    if (tid < 2) {
      sm.s_ksc[tid] = kv_scales[kv_scale_offset(phys_page, layer, 0, kvh, tb, tid)];
      sm.s_vsc[tid] = kv_scales[kv_scale_offset(phys_page, layer, 1, kvh, tb, tid)];
    }
    __syncthreads();

    // 128 threads cooperatively load 16 x 128 bytes of K & V (1 int4 = 16 bytes per thread!)
    const int kv_tok = tid >> 3;
    const int kv_d0 = (tid & 7) * 16;
    const int kv_db = kv_d0 >> 6;
    if (kv_tok < blk_cnt) {
      const size_t k_off = kv_data_offset(phys_page, layer, 0, kvh, page_tok0 + kv_tok, kv_d0);
      const size_t v_off = kv_data_offset(phys_page, layer, 1, kvh, page_tok0 + kv_tok, kv_d0);
      *reinterpret_cast<int4*>(&sm.s_k[kv_tok][kv_d0]) = *reinterpret_cast<const int4*>(kv_data + k_off);

      int4 v_vec = *reinterpret_cast<const int4*>(kv_data + v_off);
      const int8_t* vb = reinterpret_cast<const int8_t*>(&v_vec);
      const float vsc = sm.s_vsc[kv_db];
      half2* vdst2 = reinterpret_cast<half2*>(&sm.s_v_h[kv_tok][kv_d0]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        vdst2[i] = __floats2half2_rn(static_cast<float>(vb[2 * i]) * vsc,
                                     static_cast<float>(vb[2 * i + 1]) * vsc);
      }
    } else {
      *reinterpret_cast<int4*>(&sm.s_k[kv_tok][kv_d0]) = make_int4(0, 0, 0, 0);
      int4* vdst4 = reinterpret_cast<int4*>(&sm.s_v_h[kv_tok][kv_d0]);
      vdst4[0] = make_int4(0, 0, 0, 0);
      vdst4[1] = make_int4(0, 0, 0, 0);
    }
    __syncthreads();

    if (warp_active && blk_base < warp_max_kv_len) {
      // 2a. INT8 Tensor Core Q_i8 @ K_i8^T (Q already resident in registers qa_reg[0..7]!)
      wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc0, acc1;
      wmma::fill_fragment(acc0, 0);
      wmma::fill_fragment(acc1, 0);
      wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> kb;

#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        wmma::load_matrix_sync(kb, reinterpret_cast<const signed char*>(&sm.s_k[0][kt * 16]), 128);
        wmma::mma_sync(acc0, qa_reg[kt], kb, acc0);
      }
#pragma unroll
      for (int kt = 4; kt < 8; ++kt) {
        wmma::load_matrix_sync(kb, reinterpret_cast<const signed char*>(&sm.s_k[0][kt * 16]), 128);
        wmma::mma_sync(acc1, qa_reg[kt], kb, acc1);
      }

      wmma::store_matrix_sync(&sm.s_tmp0[warp][0][0], acc0, 16, wmma::mem_row_major);
      wmma::store_matrix_sync(&sm.s_tmp1[warp][0][0], acc1, 16, wmma::mem_row_major);
      __syncwarp();

      // 2b. Full-warp (32-lane) parallel online softmax: 2 lanes per row (8 cols each)!
      // Keep __shfl_xor_sync(0xffffffff, ...) UNCONDITIONAL across all 32 lanes (no warp divergence deadlock!).
      const int r = lane >> 1;      // 0..15
      const int half_c = lane & 1;  // 0 -> cols 0..7, 1 -> cols 8..15
      const int c_off = half_c * 8;
      const int t = warp_t_base + r;
      const int my_kv_len = (t < T) ? (start_pos + t + 1) : 0;
      const int valid_c = max(0, min(blk_cnt, my_kv_len - blk_base));

      const float sc0 = sm.s_q_sc[warp][r][0] * sm.s_ksc[0];
      const float sc1 = sm.s_q_sc[warp][r][1] * sm.s_ksc[1];
      float s_loc[8];
      float m_loc = -1e30f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int c = c_off + k;
        if (c < valid_c) {
          float v = static_cast<float>(sm.s_tmp0[warp][r][c]) * sc0 +
                    static_cast<float>(sm.s_tmp1[warp][r][c]) * sc1;
          s_loc[k] = v;
          m_loc = fmaxf(m_loc, v);
        } else {
          s_loc[k] = -1e30f;
        }
      }
      float m_tile = fmaxf(m_loc, __shfl_xor_sync(0xffffffff, m_loc, 1));
      float m_old = sm.s_m[warp][r];
      float m_new = (valid_c > 0) ? fmaxf(m_old, m_tile) : m_old;
      float alpha = (valid_c > 0) ? expf(m_old - m_new) : 1.0f;
      float l_loc = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int c = c_off + k;
        float p = (c < valid_c) ? expf(s_loc[k] - m_new) : 0.0f;
        l_loc += p;
        sm.s_p_h[warp][r][c] = __float2half(p);
      }
      float l_tile = l_loc + __shfl_xor_sync(0xffffffff, l_loc, 1);
      if (half_c == 0) {
        sm.s_m[warp][r] = m_new;
        sm.s_l[warp][r] = sm.s_l[warp][r] * alpha + ((valid_c > 0) ? l_tile : 0.0f);
        sm.s_alpha[warp][r] = alpha;
      }
      __syncwarp();

      // 2c. In-register rescale + FP16 Tensor Core P_h @ V_h directly into o_acc[0..7] (ZERO SMEM O traffic!)
      const float a0 = sm.s_alpha[warp][r0_acc];
      const float a1 = sm.s_alpha[warp][r1_acc];
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
      wmma::load_matrix_sync(pa, &sm.s_p_h[warp][0][0], 16);
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;

#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt].x[0] *= a0; o_acc[nt].x[1] *= a0; o_acc[nt].x[4] *= a0; o_acc[nt].x[5] *= a0;
        o_acc[nt].x[2] *= a1; o_acc[nt].x[3] *= a1; o_acc[nt].x[6] *= a1; o_acc[nt].x[7] *= a1;
        wmma::load_matrix_sync(vb, &sm.s_v_h[0][nt * 16], 128);
        wmma::mma_sync(o_acc[nt], pa, vb, o_acc[nt]);
      }
    }
    __syncthreads();
  }

  // Step 3: Normalize in-register o_acc[0..7] by 1/l and store to out_buf via sm.s_tmp0 (16x16 staging)
  if (warp_active) {
    const float inv_l0 = 1.0f / fmaxf(sm.s_l[warp][r0_acc], 1e-12f);
    const float inv_l1 = 1.0f / fmaxf(sm.s_l[warp][r1_acc], 1e-12f);
    float* stage = reinterpret_cast<float*>(&sm.s_tmp0[warp][0][0]);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      o_acc[nt].x[0] *= inv_l0; o_acc[nt].x[1] *= inv_l0; o_acc[nt].x[4] *= inv_l0; o_acc[nt].x[5] *= inv_l0;
      o_acc[nt].x[2] *= inv_l1; o_acc[nt].x[3] *= inv_l1; o_acc[nt].x[6] *= inv_l1; o_acc[nt].x[7] *= inv_l1;
      wmma::store_matrix_sync(stage, o_acc[nt], 16, wmma::mem_row_major);
      __syncwarp();
      int col_base = nt * 16;
#pragma unroll
      for (int idx = lane; idx < 256; idx += 32) {
        int r = idx >> 4;
        int c = idx & 15;
        int t = warp_t_base + r;
        if (t < T) {
          out_buf[(static_cast<size_t>(t) * 16 + qh) * 128 + col_base + c] = __float2bfloat16(stage[idx]);
        }
      }
      __syncwarp();
    }
  }
}

// Prefill causal GQA attention reading 2D [16, 64] INT8 paged KV cache with 8x SMEM KV reuse!
// Each block processes 4 query tokens x 2 GQA Q-heads (= 8 warps = 256 threads) sharing 1 KV head.
// Grid: ((T + 3) / 4, 8 KV heads), Block: (256,)
__global__ void k_q3_attn_prefill_kv8(const bf16* q_buf, const int8_t* kv_data, const float* kv_scales,
                                      const int32_t* page_table_slot, bf16* out_buf,
                                      int layer, int start_pos, int T) {
  const int t_base = blockIdx.x * 4;
  const int kvh = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int q_off = warp & 3;  // 0..3
  const int gqa_sub = warp >> 2;  // 0..1
  const int t = t_base + q_off;
  const int qh = kvh * 2 + gqa_sub;
  const bool active = (t < T);

  const int d0 = lane * 4;
  const int db = lane >> 4;  // 0 for dims 0..63, 1 for dims 64..127
  const int my_kv_len = active ? (start_pos + t + 1) : 0;
  const int max_kv_len = start_pos + min(t_base + 4, T);
  constexpr float kAttnScale = 0.08838834764831845f;  // 1 / sqrt(128)

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  if (active) {
    const bf16* qp = q_buf + (static_cast<size_t>(t) * 16 + qh) * 128 + d0;
    q0 = __bfloat162float(qp[0]) * kAttnScale;
    q1 = __bfloat162float(qp[1]) * kAttnScale;
    q2 = __bfloat162float(qp[2]) * kAttnScale;
    q3 = __bfloat162float(qp[3]) * kAttnScale;
  }

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  // 4 KiB SMEM holds one exact 16-token INT8 KV block (16 x 32 int32s for K and V)
  __shared__ int32_t s_k[16][32];
  __shared__ int32_t s_v[16][32];
  __shared__ float s_ksc[2];
  __shared__ float s_vsc[2];

  // Iterate in 16-token blocks (1-to-1 with kKvBlockT=16!) so scales + KV load ONCE per 16 tokens for all 8 warps!
  for (int blk_base = 0; blk_base < max_kv_len; blk_base += 16) {
    const int log_page = blk_base >> 6;
    const int phys_page = page_table_slot[log_page];
    const int tb = (blk_base >> 4) & 3;
    const int blk_end = min(blk_base + 16, max_kv_len);
    const int blk_cnt = blk_end - blk_base;
    const int page_tok0 = tb * 16;

    if (tid < 2) {
      s_ksc[tid] = kv_scales[kv_scale_offset(phys_page, layer, 0, kvh, tb, tid)];
      s_vsc[tid] = kv_scales[kv_scale_offset(phys_page, layer, 1, kvh, tb, tid)];
    }
    // 256 threads cooperatively load up to 16 tokens x 32 int32s (2 int32s/thread, coalesced 128B transactions)
    const size_t k_blk_base = kv_data_offset(phys_page, layer, 0, kvh, page_tok0, 0);
    const size_t v_blk_base = kv_data_offset(phys_page, layer, 1, kvh, page_tok0, 0);
    const int32_t* k_blk_i32 = reinterpret_cast<const int32_t*>(kv_data + k_blk_base);
    const int32_t* v_blk_i32 = reinterpret_cast<const int32_t*>(kv_data + v_blk_base);
    const int n_i32 = blk_cnt * 32;
    if (tid < n_i32) {
      s_k[tid >> 5][tid & 31] = k_blk_i32[tid];
      s_v[tid >> 5][tid & 31] = v_blk_i32[tid];
    }
    if (tid + 256 < n_i32) {
      int idx2 = tid + 256;
      s_k[idx2 >> 5][idx2 & 31] = k_blk_i32[idx2];
      s_v[idx2 >> 5][idx2 & 31] = v_blk_i32[idx2];
    }
    __syncthreads();

    if (active && blk_base < my_kv_len) {
      const float k_sc = s_ksc[db];
      const float v_sc = s_vsc[db];
      const float qk0 = q0 * k_sc;
      const float qk1 = q1 * k_sc;
      const float qk2 = q2 * k_sc;
      const float qk3 = q3 * k_sc;
      const int my_end = min(blk_cnt, my_kv_len - blk_base);

      for (int p = 0; p < my_end; ++p) {
        int32_t k_pack = s_k[p][lane];
        float dot = qk0 * static_cast<float>(static_cast<int8_t>(k_pack & 0xFF)) +
                    qk1 * static_cast<float>(static_cast<int8_t>((k_pack >> 8) & 0xFF)) +
                    qk2 * static_cast<float>(static_cast<int8_t>((k_pack >> 16) & 0xFF)) +
                    qk3 * static_cast<float>(static_cast<int8_t>((k_pack >> 24) & 0xFF));
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);

        float m_new = fmaxf(m_max, dot);
        float alpha = expf(m_max - m_new);
        float w = expf(dot - m_new);
        l_sum = l_sum * alpha + w;
        m_max = m_new;

        int32_t v_pack = s_v[p][lane];
        float wv = w * v_sc;
        o0 = o0 * alpha + wv * static_cast<float>(static_cast<int8_t>(v_pack & 0xFF));
        o1 = o1 * alpha + wv * static_cast<float>(static_cast<int8_t>((v_pack >> 8) & 0xFF));
        o2 = o2 * alpha + wv * static_cast<float>(static_cast<int8_t>((v_pack >> 16) & 0xFF));
        o3 = o3 * alpha + wv * static_cast<float>(static_cast<int8_t>((v_pack >> 24) & 0xFF));
      }
    }
    __syncthreads();
  }

  if (active) {
    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    bf16* dst = out_buf + (static_cast<size_t>(t) * 16 + qh) * 128 + d0;
    dst[0] = __float2bfloat16(o0 * inv_l);
    dst[1] = __float2bfloat16(o1 * inv_l);
    dst[2] = __float2bfloat16(o2 * inv_l);
    dst[3] = __float2bfloat16(o3 * inv_l);
  }
}

// Split-KV INT8 Flash-Decoding Stage 1 with GQA-2x KV Reuse!
// Each warp processes BOTH GQA Q-heads (2*kvh, 2*kvh+1) simultaneously, halving KV DRAM bandwidth!
// Grid: (kDecodeSplits, 8 KV heads, B), Block: (32,)
constexpr int kDecodeSplits = 16;
__global__ void k_q3_split_kv_decode_s1(const bf16* q_buf, const int8_t* kv_data, const float* kv_scales,
                                        const int* slots, const int* positions,
                                        const int32_t* page_tables, int max_pages_per_slot,
                                        float* part_out, float* part_m, float* part_l,
                                        int layer, int B) {
  int sp = blockIdx.x;
  int kvh = blockIdx.y;
  int b = blockIdx.z;
  int lane = threadIdx.x;
  if (b >= B) return;

  int qh0 = kvh * 2;
  int qh1 = qh0 + 1;
  int slot = slots[b];
  int kv_len = positions[b] + 1;
  int n_blks = (kv_len + 15) >> 4;
  int blks_per_sp = (n_blks + kDecodeSplits - 1) / kDecodeSplits;
  int b_start = sp * blks_per_sp;
  int b_end = min(n_blks, b_start + blks_per_sp);

  size_t meta0 = (static_cast<size_t>(b) * 16 + qh0) * kDecodeSplits + sp;
  size_t meta1 = (static_cast<size_t>(b) * 16 + qh1) * kDecodeSplits + sp;
  if (b_start >= b_end) {
    if (lane == 0) {
      part_m[meta0] = -1e30f;
      part_l[meta0] = 0.0f;
      part_m[meta1] = -1e30f;
      part_l[meta1] = 0.0f;
    }
    return;
  }

  int d0 = lane * 4;
  int db = lane >> 4;
  constexpr float kAttnScale = 0.08838834764831845f;
  const int32_t* pt = page_tables + static_cast<size_t>(slot) * max_pages_per_slot;

  const bf16* qp0 = q_buf + (static_cast<size_t>(b) * 16 + qh0) * 128 + d0;
  float qA0 = __bfloat162float(qp0[0]) * kAttnScale;
  float qA1 = __bfloat162float(qp0[1]) * kAttnScale;
  float qA2 = __bfloat162float(qp0[2]) * kAttnScale;
  float qA3 = __bfloat162float(qp0[3]) * kAttnScale;

  const bf16* qp1 = q_buf + (static_cast<size_t>(b) * 16 + qh1) * 128 + d0;
  float qB0 = __bfloat162float(qp1[0]) * kAttnScale;
  float qB1 = __bfloat162float(qp1[1]) * kAttnScale;
  float qB2 = __bfloat162float(qp1[2]) * kAttnScale;
  float qB3 = __bfloat162float(qp1[3]) * kAttnScale;

  float mA = -1e30f, lA = 0.0f, oA0 = 0.0f, oA1 = 0.0f, oA2 = 0.0f, oA3 = 0.0f;
  float mB = -1e30f, lB = 0.0f, oB0 = 0.0f, oB1 = 0.0f, oB2 = 0.0f, oB3 = 0.0f;

  for (int g_tb = b_start; g_tb < b_end; ++g_tb) {
    int blk_base = g_tb << 4;
    int log_page = g_tb >> 2;
    int phys_page = pt[log_page];
    int tb = g_tb & 3;
    float k_sc = kv_scales[kv_scale_offset(phys_page, layer, 0, kvh, tb, db)];
    float v_sc = kv_scales[kv_scale_offset(phys_page, layer, 1, kvh, tb, db)];
    int blk_end = min(blk_base + 16, kv_len);
    int page_tok0 = tb * 16;

    float qAk0 = qA0 * k_sc, qAk1 = qA1 * k_sc, qAk2 = qA2 * k_sc, qAk3 = qA3 * k_sc;
    float qBk0 = qB0 * k_sc, qBk1 = qB1 * k_sc, qBk2 = qB2 * k_sc, qBk3 = qB3 * k_sc;

    const int32_t* k_base_i32 =
        reinterpret_cast<const int32_t*>(kv_data + kv_data_offset(phys_page, layer, 0, kvh, page_tok0, d0));
    const int32_t* v_base_i32 =
        reinterpret_cast<const int32_t*>(kv_data + kv_data_offset(phys_page, layer, 1, kvh, page_tok0, d0));
    int cnt = blk_end - blk_base;

    for (int p = 0; p < cnt; ++p) {
      int32_t k_pack = k_base_i32[p * 32];
      float kf0 = static_cast<float>(static_cast<int8_t>(k_pack & 0xFF));
      float kf1 = static_cast<float>(static_cast<int8_t>((k_pack >> 8) & 0xFF));
      float kf2 = static_cast<float>(static_cast<int8_t>((k_pack >> 16) & 0xFF));
      float kf3 = static_cast<float>(static_cast<int8_t>((k_pack >> 24) & 0xFF));

      float dotA = qAk0 * kf0 + qAk1 * kf1 + qAk2 * kf2 + qAk3 * kf3;
      float dotB = qBk0 * kf0 + qBk1 * kf1 + qBk2 * kf2 + qBk3 * kf3;
      for (int off = 16; off > 0; off >>= 1) {
        dotA += __shfl_xor_sync(0xffffffff, dotA, off);
        dotB += __shfl_xor_sync(0xffffffff, dotB, off);
      }

      float mA_new = fmaxf(mA, dotA);
      float aA = expf(mA - mA_new);
      float wA = expf(dotA - mA_new);
      lA = lA * aA + wA;
      mA = mA_new;

      float mB_new = fmaxf(mB, dotB);
      float aB = expf(mB - mB_new);
      float wB = expf(dotB - mB_new);
      lB = lB * aB + wB;
      mB = mB_new;

      int32_t v_pack = v_base_i32[p * 32];
      float vf0 = static_cast<float>(static_cast<int8_t>(v_pack & 0xFF));
      float vf1 = static_cast<float>(static_cast<int8_t>((v_pack >> 8) & 0xFF));
      float vf2 = static_cast<float>(static_cast<int8_t>((v_pack >> 16) & 0xFF));
      float vf3 = static_cast<float>(static_cast<int8_t>((v_pack >> 24) & 0xFF));

      float wvA = wA * v_sc;
      oA0 = oA0 * aA + wvA * vf0;
      oA1 = oA1 * aA + wvA * vf1;
      oA2 = oA2 * aA + wvA * vf2;
      oA3 = oA3 * aA + wvA * vf3;

      float wvB = wB * v_sc;
      oB0 = oB0 * aB + wvB * vf0;
      oB1 = oB1 * aB + wvB * vf1;
      oB2 = oB2 * aB + wvB * vf2;
      oB3 = oB3 * aB + wvB * vf3;
    }
  }

  float* dst0 = part_out + meta0 * 128 + d0;
  dst0[0] = oA0; dst0[1] = oA1; dst0[2] = oA2; dst0[3] = oA3;
  float* dst1 = part_out + meta1 * 128 + d0;
  dst1[0] = oB0; dst1[1] = oB1; dst1[2] = oB2; dst1[3] = oB3;
  if (lane == 0) {
    part_m[meta0] = mA;
    part_l[meta0] = lA;
    part_m[meta1] = mB;
    part_l[meta1] = lB;
  }
}

// Split-KV Stage 2 fused directly with dynamic per-token INT8 quantization for o_proj [B, 2048]!
// Grid: (B,), Block: (256,) (8 warps process 16 heads of 128 dims = 2048).
__global__ void k_q3_split_kv_reduce_quant_i8(const float* part_out, const float* part_m, const float* part_l,
                                              int8_t* out_i8, float* out_scale, int B) {
  int b = blockIdx.x;
  if (b >= B) return;
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int num_warps = blockDim.x >> 5;

  __shared__ float y_buf[2048];  // 8 KiB
  __shared__ float smem[32];

  float max_abs = 0.0f;
  for (int qh = warp; qh < 16; qh += num_warps) {
    size_t base_meta = (static_cast<size_t>(b) * 16 + qh) * kDecodeSplits;
    float m_tot = -1e30f;
#pragma unroll
    for (int sp = 0; sp < kDecodeSplits; ++sp) m_tot = fmaxf(m_tot, part_m[base_meta + sp]);
    float l_tot = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int d0 = lane * 4;
#pragma unroll
    for (int sp = 0; sp < kDecodeSplits; ++sp) {
      float ls = part_l[base_meta + sp];
      if (ls > 0.0f) {
        float fac = expf(part_m[base_meta + sp] - m_tot);
        l_tot += ls * fac;
        const float* po = part_out + (base_meta + sp) * 128 + d0;
        a0 += po[0] * fac;
        a1 += po[1] * fac;
        a2 += po[2] * fac;
        a3 += po[3] * fac;
      }
    }
    float inv_l = 1.0f / fmaxf(l_tot, 1e-12f);
    int out_base = qh * 128 + d0;
    y_buf[out_base + 0] = a0 * inv_l;
    y_buf[out_base + 1] = a1 * inv_l;
    y_buf[out_base + 2] = a2 * inv_l;
    y_buf[out_base + 3] = a3 * inv_l;
    max_abs = fmaxf(max_abs, fmaxf(fmaxf(fabsf(a0 * inv_l), fabsf(a1 * inv_l)),
                                   fmaxf(fabsf(a2 * inv_l), fabsf(a3 * inv_l))));
  }

  for (int off = 16; off > 0; off >>= 1) max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffff, max_abs, off));
  if (lane == 0) smem[warp] = max_abs;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < num_warps) ? smem[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    if (lane == 0) {
      float sc = fmaxf(v / 127.0f, 1e-8f);
      smem[0] = sc;
      out_scale[b] = sc;
    }
  }
  __syncthreads();
  float inv_sc = 1.0f / smem[0];
  int8_t* dst = out_i8 + static_cast<size_t>(b) * 2048;
  for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
    dst[i] = quant_i8_val(y_buf[i], inv_sc);
  }
}

// Fast 2-stage Argmax over vocab [B, kVocab]
constexpr int kArgmaxBlocks = 64;
__global__ void k_q3_argmax_s1(const bf16* logits, float* blk_val, int32_t* blk_idx, int B, int V) {
  int b = blockIdx.y;
  int blk = blockIdx.x;
  if (b >= B) return;
  const bf16* row = logits + static_cast<size_t>(b) * V;
  int chunk = (V + kArgmaxBlocks - 1) / kArgmaxBlocks;
  int start = blk * chunk;
  int end = min(V, start + chunk);
  float best_v = -1e30f;
  int32_t best_i = 0;
  for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
    float v = __bfloat162float(row[i]);
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  __shared__ float sv[32];
  __shared__ int32_t si[32];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffff, best_v, off);
    int32_t oi = __shfl_down_sync(0xffffffff, best_i, off);
    if (ov > best_v) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    sv[warp] = best_v;
    si[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    int nw = blockDim.x >> 5;
    float v = (lane < nw) ? sv[lane] : -1e30f;
    int32_t idx = (lane < nw) ? si[lane] : 0;
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffff, v, off);
      int32_t oi = __shfl_down_sync(0xffffffff, idx, off);
      if (ov > v) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0) {
      blk_val[b * kArgmaxBlocks + blk] = v;
      blk_idx[b * kArgmaxBlocks + blk] = idx;
    }
  }
}

__global__ void k_q3_argmax_s2(const float* blk_val, const int32_t* blk_idx, int32_t* out_ids, int B) {
  int b = blockIdx.x;
  if (b >= B) return;
  int tid = threadIdx.x;
  float best_v = (tid < kArgmaxBlocks) ? blk_val[b * kArgmaxBlocks + tid] : -1e30f;
  int32_t best_i = (tid < kArgmaxBlocks) ? blk_idx[b * kArgmaxBlocks + tid] : 0;
  __shared__ float sv[32];
  __shared__ int32_t si[32];
  int lane = tid & 31, warp = tid >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffff, best_v, off);
    int32_t oi = __shfl_down_sync(0xffffffff, best_i, off);
    if (ov > best_v) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    sv[warp] = best_v;
    si[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    int nw = blockDim.x >> 5;
    float v = (lane < nw) ? sv[lane] : -1e30f;
    int32_t idx = (lane < nw) ? si[lane] : 0;
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffff, v, off);
      int32_t oi = __shfl_down_sync(0xffffffff, idx, off);
      if (ov > v) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0) out_ids[b] = idx;
  }
}

__global__ void k_q3_extract_last_row(const bf16* src, bf16* dst, int T, int H) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < H) dst[i] = src[static_cast<size_t>(T - 1) * H + i];
}

__global__ void k_q3_zero_tail_rows(int8_t* x_i8, int M, int M_pad, int K) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int rem = (M_pad - M) * K;
  if (idx < rem) x_i8[static_cast<size_t>(M) * K + idx] = 0;
}

}  // namespace

// ============================================================================
// Qwen3W8A8CudaEngine::Impl
// ============================================================================

struct Qwen3LayerWeights {
  bf16* input_ln = nullptr;       // [1024]
  bf16* post_attn_ln = nullptr;   // [1024]
  bf16* q_norm = nullptr;         // [128]
  bf16* k_norm = nullptr;         // [128]
  int8_t* qkv_w = nullptr;        // [4096, 1024] (fused q[2048] + k[1024] + v[1024])
  float* qkv_s = nullptr;         // [4096]
  int8_t* o_w = nullptr;          // [1024, 2048]
  float* o_s = nullptr;           // [1024]
  int8_t* gate_up_w = nullptr;    // [6144, 1024] (fused gate[3072] + up[3072])
  float* gate_up_s = nullptr;     // [6144]
  int8_t* down_w = nullptr;       // [1024, 3072]
  float* down_s = nullptr;        // [1024]
  bool has_r3 = false;
  bool r3_seed0 = false;
  bool has_r4 = false;
  bool r4_seed0 = false;
};

struct Qwen3W8A8CudaEngine::Impl {
  std::unique_ptr<CudaContext> ctx;
  cublasLtHandle_t lt_handle = nullptr;
  void* lt_workspace = nullptr;
  size_t lt_workspace_bytes = 32 * 1024 * 1024;

  int max_seqs = 32;
  int max_ctx = 4096;
  int max_chunk = 1024;
  int num_kv_pages = 0;
  int max_pages_per_slot = 0;
  float rms_eps = 1e-6f;
  float rope_theta = 1000000.0f;
  bool use_cuda_graph = true;

  std::vector<void*> owned_ptrs;
  bf16* embed_w = nullptr;
  bf16* final_norm_w = nullptr;
  int8_t* lm_head_w = nullptr;
  float* lm_head_s = nullptr;
  Qwen3LayerWeights layers[kLayers];

  // Paged 2D [16, 64] INT8 KV Cache pool
  int8_t* kv_data = nullptr;
  float* kv_scales = nullptr;
  int32_t* d_page_tables = nullptr;
  std::vector<int32_t> h_page_tables;

  // Scratch activations
  int32_t* d_tokens = nullptr;
  int* d_slots = nullptr;
  int* d_positions = nullptr;
  bf16* d_x = nullptr;            // [max_chunk, 1024]
  bf16* d_last_x = nullptr;       // [1, 1024]
  int8_t* d_act_i8 = nullptr;     // [max_chunk_pad, 3072]
  float* d_act_scale = nullptr;   // [max_chunk_pad]
  int32_t* d_gemm_i32 = nullptr;  // [max_chunk_pad, 6144]
  bf16* d_qkv = nullptr;          // [max_chunk, 4096]
  bf16* d_q_buf = nullptr;        // [max_chunk, 2048]
  bf16* d_k_tmp = nullptr;        // [max_chunk, 1024]
  bf16* d_v_tmp = nullptr;        // [max_chunk, 1024]
  bf16* d_attn_out = nullptr;     // [max_chunk, 2048]
  bf16* d_gate_up = nullptr;      // [max_chunk, 6144]
  bf16* d_logits = nullptr;       // [max_seqs, 151936]

  // Split-KV decode scratch
  float* d_part_out = nullptr;    // [max_seqs * 16 * kDecodeSplits * 128]
  float* d_part_m = nullptr;      // [max_seqs * 16 * kDecodeSplits]
  float* d_part_l = nullptr;      // [max_seqs * 16 * kDecodeSplits]

  // Argmax scratch
  float* d_argmax_v = nullptr;
  int32_t* d_argmax_i = nullptr;
  int32_t* d_out_ids = nullptr;

  // CUDA Graph cache keyed by decode batch size B
  std::unordered_map<int, cudaGraphExec_t> decode_graphs;

  // cuBLASLt INT8 heuristic cache keyed by (M_pad, N, K) so graph capture never calls GetHeuristic
  struct LtAlgoEntry {
    bool valid = false;
    cublasLtMatmulAlgo_t algo{};
  };
  std::unordered_map<uint64_t, LtAlgoEntry> lt_algo_cache;

  cudaStream_t stream() const { return static_cast<cudaStream_t>(ctx->stream()); }

  ~Impl() {
    for (auto& [_, g] : decode_graphs) {
      if (g) cudaGraphExecDestroy(g);
    }
    if (lt_workspace) cudaFree(lt_workspace);
    if (lt_handle) cublasLtDestroy(lt_handle);
    for (void* p : owned_ptrs) cudaFree(p);
  }

  template <typename T>
  Result<T*> alloc_dev(size_t count) {
    T* ptr = nullptr;
    size_t bytes = count * sizeof(T);
    cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) {
      return Status::Error(ErrorCode::ExceedsPool,
                           "cudaMalloc(" + std::to_string(bytes) + ") failed: " + cudaGetErrorString(err));
    }
    owned_ptrs.push_back(ptr);
    return ptr;
  }

  Status run_w8a8_linear(const int8_t* x_i8, const float* x_scale, const int8_t* w_i8,
                         const float* w_scale, bf16* out, int M, int N, int K, bool add_residual) {
    cudaStream_t st = stream();
    if (M <= 8) {
      int blocks = (N + 3) / 4;
      if (M == 1) {
        if (add_residual)
          k_w8a8_gemv_dp4a<1, true><<<blocks, 128, 0, st>>>(x_i8, x_scale, w_i8, w_scale, out, M, N, K);
        else
          k_w8a8_gemv_dp4a<1, false><<<blocks, 128, 0, st>>>(x_i8, x_scale, w_i8, w_scale, out, M, N, K);
      } else if (M <= 4) {
        if (add_residual)
          k_w8a8_gemv_dp4a<4, true><<<blocks, 128, 0, st>>>(x_i8, x_scale, w_i8, w_scale, out, M, N, K);
        else
          k_w8a8_gemv_dp4a<4, false><<<blocks, 128, 0, st>>>(x_i8, x_scale, w_i8, w_scale, out, M, N, K);
      } else {
        if (add_residual)
          k_w8a8_gemv_dp4a<8, true><<<blocks, 128, 0, st>>>(x_i8, x_scale, w_i8, w_scale, out, M, N, K);
        else
          k_w8a8_gemv_dp4a<8, false><<<blocks, 128, 0, st>>>(x_i8, x_scale, w_i8, w_scale, out, M, N, K);
      }
      return Status::Ok();
    }

    // M > 8: cuBLASLt INT8 Tensor Core IMMA (C_i32[M_pad, N] = X_i8[M_pad, K] @ W_i8[N, K]^T)
    int M_pad = (M + 3) & ~3;
    if (M_pad > M) {
      int rem = (M_pad - M) * K;
      k_q3_zero_tail_rows<<<(rem + 255) / 256, 256, 0, st>>>(const_cast<int8_t*>(x_i8), M, M_pad, K);
    }

    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasOperation_t transA = CUBLAS_OP_T;
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32I, CUDA_R_32I);
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    // Col-major: A = W^T (K x N, ld=K), B = X^T (K x M_pad, ld=K), C = C^T (N x M_pad, ld=N)
    cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8I, K, N, K);
    cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8I, K, M_pad, K);
    cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32I, N, M_pad, N);

    const uint64_t key = (static_cast<uint64_t>(M_pad) << 40) | (static_cast<uint64_t>(N) << 20) |
                         static_cast<uint64_t>(K);
    auto it = lt_algo_cache.find(key);
    if (it == lt_algo_cache.end()) {
      cublasLtMatmulPreference_t pref = nullptr;
      cublasLtMatmulPreferenceCreate(&pref);
      cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                           &lt_workspace_bytes, sizeof(lt_workspace_bytes));
      cublasLtMatmulHeuristicResult_t heur{};
      int returned = 0;
      cublasLtMatmulAlgoGetHeuristic(lt_handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned);
      cublasLtMatmulPreferenceDestroy(pref);
      LtAlgoEntry entry;
      entry.valid = (returned > 0);
      if (entry.valid) entry.algo = heur.algo;
      it = lt_algo_cache.emplace(key, entry).first;
    }

    int32_t alpha = 1, beta = 0;
    cublasStatus_t cst = cublasLtMatmul(lt_handle, op_desc, &alpha,
                                        w_i8, a_desc,
                                        x_i8, b_desc,
                                        &beta,
                                        d_gemm_i32, c_desc,
                                        d_gemm_i32, c_desc,
                                        it->second.valid ? &it->second.algo : nullptr,
                                        lt_workspace, lt_workspace_bytes, st);
    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(c_desc);
    cublasLtMatmulDescDestroy(op_desc);
    if (cst != CUBLAS_STATUS_SUCCESS) {
      return Status::Error(ErrorCode::IoError, "cublasLtMatmul INT8 failed: " + std::to_string(cst));
    }

    int total = M * N;
    if (add_residual) {
      k_dequant_i32_to_bf16<true><<<(total + 255) / 256, 256, 0, st>>>(d_gemm_i32, x_scale, w_scale, out, M, N);
    } else {
      k_dequant_i32_to_bf16<false><<<(total + 255) / 256, 256, 0, st>>>(d_gemm_i32, x_scale, w_scale, out, M, N);
    }
    return Status::Ok();
  }

  Status launch_decode_body(int B) {
    cudaStream_t st = stream();
    k_q3_embed_lookup<<<B, 128, 0, st>>>(d_tokens, embed_w, d_x, B, kH);

    for (int l = 0; l < kLayers; ++l) {
      const auto& lw = layers[l];
      k_q3_rmsnorm_quant_i8<<<B, 128, 0, st>>>(d_x, nullptr, lw.input_ln, d_act_i8, d_act_scale, B, kH, rms_eps);
      if (auto s = run_w8a8_linear(d_act_i8, d_act_scale, lw.qkv_w, lw.qkv_s, d_qkv, B, 4096, kH, false); !s.ok())
        return s;

      dim3 qkv_grid(B, kQHeads + kKvHeads);
      k_q3_qknorm_rope_r3_kv8_decode<<<qkv_grid, 32, 0, st>>>(
          d_qkv, lw.q_norm, lw.k_norm, d_q_buf, kv_data, kv_scales, d_slots, d_positions,
          d_page_tables, max_pages_per_slot, l, B, rms_eps, rope_theta, lw.has_r3, lw.r3_seed0);

      dim3 sp_grid(kDecodeSplits, kKvHeads, B);
      k_q3_split_kv_decode_s1<<<sp_grid, 32, 0, st>>>(
          d_q_buf, kv_data, kv_scales, d_slots, d_positions, d_page_tables, max_pages_per_slot,
          d_part_out, d_part_m, d_part_l, l, B);
      k_q3_split_kv_reduce_quant_i8<<<B, 256, 0, st>>>(d_part_out, d_part_m, d_part_l, d_act_i8, d_act_scale, B);

      if (auto s = run_w8a8_linear(d_act_i8, d_act_scale, lw.o_w, lw.o_s, d_x, B, kH, 2048, true); !s.ok())
        return s;

      k_q3_rmsnorm_quant_i8<<<B, 128, 0, st>>>(d_x, nullptr, lw.post_attn_ln, d_act_i8, d_act_scale, B, kH, rms_eps);
      if (auto s = run_w8a8_linear(d_act_i8, d_act_scale, lw.gate_up_w, lw.gate_up_s, d_gate_up, B, 6144, kH, false);
          !s.ok())
        return s;

      k_q3_swiglu_r4_quant_i8<<<B, 256, 0, st>>>(d_gate_up, d_act_i8, d_act_scale, B, kInter, lw.has_r4, lw.r4_seed0);
      if (auto s = run_w8a8_linear(d_act_i8, d_act_scale, lw.down_w, lw.down_s, d_x, B, kH, kInter, true); !s.ok())
        return s;
    }

    k_q3_rmsnorm_quant_i8<<<B, 128, 0, st>>>(d_x, nullptr, final_norm_w, d_act_i8, d_act_scale, B, kH, rms_eps);
    // Single W8A8 call for lm_head (for B > 8, uses cuBLASLt INT8 Tensor Core IMMA — reads 155MB weight 1x instead of 4x!)
    if (auto s = run_w8a8_linear(d_act_i8, d_act_scale, lm_head_w, lm_head_s, d_logits, B, kVocab, kH, false);
        !s.ok())
      return s;

    dim3 ag_grid(kArgmaxBlocks, B);
    k_q3_argmax_s1<<<ag_grid, 256, 0, st>>>(d_logits, d_argmax_v, d_argmax_i, B, kVocab);
    k_q3_argmax_s2<<<B, 64, 0, st>>>(d_argmax_v, d_argmax_i, d_out_ids, B);
    return Status::Ok();
  }
};

Qwen3W8A8CudaEngine::Qwen3W8A8CudaEngine(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)), ctx_(impl_->ctx.get()) {}
Qwen3W8A8CudaEngine::~Qwen3W8A8CudaEngine() = default;

int Qwen3W8A8CudaEngine::num_r3_layers() const {
  int c = 0;
  for (int l = 0; l < kLayers; ++l) c += impl_->layers[l].has_r3 ? 1 : 0;
  return c;
}

int Qwen3W8A8CudaEngine::num_r4_layers() const {
  int c = 0;
  for (int l = 0; l < kLayers; ++l) c += impl_->layers[l].has_r4 ? 1 : 0;
  return c;
}

Result<std::unique_ptr<Qwen3W8A8CudaEngine>> Qwen3W8A8CudaEngine::load(
    const std::string& model_dir, int device_id, int max_seqs, int max_ctx,
    PagedKvConfig paged_cfg, bool use_cuda_graph) {
  // 1. Parse config.json and verify QuanTools compressed-tensors W8A8 + KV8-block + R3/R4 metadata
  std::ifstream cfs(model_dir + "/config.json");
  if (!cfs) return Status::Error(ErrorCode::IoError, "failed to open config.json in " + model_dir);
  std::ostringstream css;
  css << cfs.rdbuf();
  auto cfg_res = parse_json(css.str());
  if (!cfg_res.ok()) return cfg_res.status();
  const auto& cfg = cfg_res.value();

  if (cfg["model_type"].as_string() != "qwen3") {
    return Status::Error(ErrorCode::NotSupported,
                         "Qwen3W8A8CudaEngine expects model_type=='qwen3', got: " + cfg["model_type"].as_string());
  }
  if (!cfg.contains("quantization_config") ||
      cfg["quantization_config"]["quant_method"].as_string() != "compressed-tensors") {
    return Status::Error(ErrorCode::InvalidArg, "missing compressed-tensors quantization_config in config.json");
  }

  auto ctx_res = CudaContext::create(device_id);
  if (!ctx_res.ok()) return ctx_res.status();

  auto impl = std::make_unique<Impl>();
  impl->ctx.reset(ctx_res.value());
  impl->max_seqs = max_seqs;
  impl->max_ctx = max_ctx;
  impl->max_chunk = std::max(64, paged_cfg.max_chunk);
  impl->use_cuda_graph = use_cuda_graph;
  if (cfg.contains("rms_norm_eps")) impl->rms_eps = static_cast<float>(cfg["rms_norm_eps"].as_double());
  if (cfg.contains("rope_theta")) impl->rope_theta = static_cast<float>(cfg["rope_theta"].as_double());

  // Parse kv_cache_scheme
  const auto& qcfg = cfg["quantization_config"];
  if (qcfg.contains("kv_cache_scheme") && qcfg["kv_cache_scheme"].is_object()) {
    const auto& kv = qcfg["kv_cache_scheme"];
    if (kv["strategy"].as_string() != "block" || kv["num_bits"].as_int() != 8 || kv["type"].as_string() != "int") {
      return Status::Error(ErrorCode::NotSupported, "expected INT8 per-block kv_cache_scheme");
    }
    const auto& bs = kv["block_shape"].as_array();
    if (bs.size() != 2 || bs[0].as_int() != kKvBlockT || bs[1].as_int() != kKvBlockD) {
      return Status::Error(ErrorCode::NotSupported, "expected kv_cache_scheme block_shape [16, 64]");
    }
  }

  // Parse online quantools_transforms (56 R3/R4 block-128 Hadamard transforms)
  if (qcfg.contains("quantools_transforms") && qcfg["quantools_transforms"].is_array()) {
    for (const auto& tr : qcfg["quantools_transforms"].as_array()) {
      const std::string target = tr["target"].as_string();
      const std::string loc = tr["location"].as_string();
      const std::string type = tr["type"].as_string();
      if (type != "hadamard" || tr["block_size"].as_int() != 128) {
        return Status::Error(ErrorCode::NotSupported, "unsupported online transform on " + target);
      }
      bool seed0 = tr.contains("sign_seed") && !tr["sign_seed"].is_null() && tr["sign_seed"].as_int() == 0;
      const std::string prefix = "model.layers.";
      if (target.rfind(prefix, 0) == 0) {
        size_t dot = target.find('.', prefix.size());
        int l = std::stoi(target.substr(prefix.size(), dot - prefix.size()));
        if (l >= 0 && l < kLayers) {
          if (loc == "post_rope_qk") {
            impl->layers[l].has_r3 = true;
            impl->layers[l].r3_seed0 = seed0;
          } else if (loc == "input" && target.find("down_proj") != std::string::npos) {
            impl->layers[l].has_r4 = true;
            impl->layers[l].r4_seed0 = seed0;
          }
        }
      }
    }
  }

  cublasLtCreate(&impl->lt_handle);
  Q3_CUDA_CHECK(cudaMalloc(&impl->lt_workspace, impl->lt_workspace_bytes));
  Q3_CUDA_CHECK(cudaFuncSetAttribute(k_q3_attn_prefill_kv8_tc,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(sizeof(TcAttnSmem))));

  // 2. Open sharded compressed-tensors checkpoint
  auto st_res = ShardedSafetensors::open(model_dir);
  if (!st_res.ok()) return st_res.status();
  const auto& st = st_res.value();

  auto upload_bf16 = [&](const std::string& key, size_t expected_elems) -> Result<bf16*> {
    const auto* info = st.info(key);
    const uint8_t* ptr = st.data_ptr(key);
    if (!info || !ptr) return Status::Error(ErrorCode::IoError, "missing tensor: " + key);
    if (info->numel() != expected_elems) {
      return Status::Error(ErrorCode::InvalidArg, "shape mismatch on " + key);
    }
    auto d = impl->alloc_dev<bf16>(expected_elems);
    if (!d.ok()) return d.status();
    if (info->dtype == DType::BF16) {
      Q3_CUDA_CHECK(cudaMemcpy(d.value(), ptr, expected_elems * sizeof(bf16), cudaMemcpyHostToDevice));
    } else if (info->dtype == DType::FP32) {
      std::vector<bf16> tmp(expected_elems);
      const float* fp = reinterpret_cast<const float*>(ptr);
      for (size_t i = 0; i < expected_elems; ++i) tmp[i] = __float2bfloat16(fp[i]);
      Q3_CUDA_CHECK(cudaMemcpy(d.value(), tmp.data(), expected_elems * sizeof(bf16), cudaMemcpyHostToDevice));
    } else {
      return Status::Error(ErrorCode::NotSupported, "unsupported norm/embed dtype for " + key);
    }
    return d.value();
  };

  auto upload_i8_concat = [&](const std::vector<std::string>& keys,
                              size_t expected_total) -> Result<int8_t*> {
    auto d = impl->alloc_dev<int8_t>(expected_total);
    if (!d.ok()) return d.status();
    size_t offset = 0;
    for (const auto& k : keys) {
      const auto* info = st.info(k);
      const uint8_t* ptr = st.data_ptr(k);
      if (!info || !ptr || info->dtype != DType::I8) {
        return Status::Error(ErrorCode::IoError, "missing or non-I8 weight tensor: " + k);
      }
      Q3_CUDA_CHECK(cudaMemcpy(d.value() + offset, ptr, info->numel(), cudaMemcpyHostToDevice));
      offset += info->numel();
    }
    if (offset != expected_total) {
      return Status::Error(ErrorCode::InvalidArg, "concat I8 size mismatch");
    }
    return d.value();
  };

  auto upload_scale_concat = [&](const std::vector<std::string>& keys,
                                 size_t expected_total) -> Result<float*> {
    auto d = impl->alloc_dev<float>(expected_total);
    if (!d.ok()) return d.status();
    size_t offset = 0;
    for (const auto& k : keys) {
      const auto* info = st.info(k);
      const uint8_t* ptr = st.data_ptr(k);
      if (!info || !ptr) return Status::Error(ErrorCode::IoError, "missing scale tensor: " + k);
      size_t n = info->numel();
      if (info->dtype == DType::FP32) {
        Q3_CUDA_CHECK(cudaMemcpy(d.value() + offset, ptr, n * sizeof(float), cudaMemcpyHostToDevice));
      } else if (info->dtype == DType::BF16) {
        std::vector<float> tmp(n);
        const bf16* bp = reinterpret_cast<const bf16*>(ptr);
        for (size_t i = 0; i < n; ++i) tmp[i] = __bfloat162float(bp[i]);
        Q3_CUDA_CHECK(cudaMemcpy(d.value() + offset, tmp.data(), n * sizeof(float), cudaMemcpyHostToDevice));
      } else {
        return Status::Error(ErrorCode::NotSupported, "unsupported scale dtype for " + k);
      }
      offset += n;
    }
    if (offset != expected_total) {
      return Status::Error(ErrorCode::InvalidArg, "concat scale size mismatch");
    }
    return d.value();
  };

  auto emb = upload_bf16("model.embed_tokens.weight", static_cast<size_t>(kVocab) * kH);
  if (!emb.ok()) return emb.status();
  impl->embed_w = emb.value();

  auto fn = upload_bf16("model.norm.weight", kH);
  if (!fn.ok()) return fn.status();
  impl->final_norm_w = fn.value();

  auto lmw = upload_i8_concat({"lm_head.weight"}, static_cast<size_t>(kVocab) * kH);
  if (!lmw.ok()) return lmw.status();
  impl->lm_head_w = lmw.value();

  auto lms = upload_scale_concat({"lm_head.weight_scale"}, kVocab);
  if (!lms.ok()) return lms.status();
  impl->lm_head_s = lms.value();

  for (int l = 0; l < kLayers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    auto& lw = impl->layers[l];

    auto iln = upload_bf16(p + "input_layernorm.weight", kH);
    if (!iln.ok()) return iln.status();
    lw.input_ln = iln.value();

    auto pln = upload_bf16(p + "post_attention_layernorm.weight", kH);
    if (!pln.ok()) return pln.status();
    lw.post_attn_ln = pln.value();

    auto qn = upload_bf16(p + "self_attn.q_norm.weight", kHeadDim);
    if (!qn.ok()) return qn.status();
    lw.q_norm = qn.value();

    auto kn = upload_bf16(p + "self_attn.k_norm.weight", kHeadDim);
    if (!kn.ok()) return kn.status();
    lw.k_norm = kn.value();

    auto qkv_w = upload_i8_concat(
        {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"},
        4096ull * kH);
    if (!qkv_w.ok()) return qkv_w.status();
    lw.qkv_w = qkv_w.value();

    auto qkv_s = upload_scale_concat(
        {p + "self_attn.q_proj.weight_scale", p + "self_attn.k_proj.weight_scale", p + "self_attn.v_proj.weight_scale"},
        4096ull);
    if (!qkv_s.ok()) return qkv_s.status();
    lw.qkv_s = qkv_s.value();

    auto ow = upload_i8_concat({p + "self_attn.o_proj.weight"}, static_cast<size_t>(kH) * 2048);
    if (!ow.ok()) return ow.status();
    lw.o_w = ow.value();

    auto os = upload_scale_concat({p + "self_attn.o_proj.weight_scale"}, kH);
    if (!os.ok()) return os.status();
    lw.o_s = os.value();

    auto guw = upload_i8_concat({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, 6144ull * kH);
    if (!guw.ok()) return guw.status();
    lw.gate_up_w = guw.value();

    auto gus = upload_scale_concat({p + "mlp.gate_proj.weight_scale", p + "mlp.up_proj.weight_scale"}, 6144ull);
    if (!gus.ok()) return gus.status();
    lw.gate_up_s = gus.value();

    auto dw = upload_i8_concat({p + "mlp.down_proj.weight"}, static_cast<size_t>(kH) * kInter);
    if (!dw.ok()) return dw.status();
    lw.down_w = dw.value();

    auto ds = upload_scale_concat({p + "mlp.down_proj.weight_scale"}, kH);
    if (!ds.ok()) return ds.status();
    lw.down_s = ds.value();
  }

  // 3. Allocate Paged 2D [16, 64] INT8 KV Cache pool
  impl->max_pages_per_slot = (max_ctx + kPageSize - 1) / kPageSize;
  impl->num_kv_pages = (paged_cfg.num_kv_pages > 0) ? paged_cfg.num_kv_pages
                                                    : (max_seqs * impl->max_pages_per_slot);
  size_t kv_elems = static_cast<size_t>(impl->num_kv_pages) * kLayers * 2 * kKvHeads * kPageSize * kHeadDim;
  size_t sc_elems = static_cast<size_t>(impl->num_kv_pages) * kLayers * 2 * kKvHeads * kKvBlocksPerPageT * kKvBlocksPerHeadD;

  auto kvd = impl->alloc_dev<int8_t>(kv_elems);
  if (!kvd.ok()) return kvd.status();
  impl->kv_data = kvd.value();
  Q3_CUDA_CHECK(cudaMemset(impl->kv_data, 0, kv_elems));

  auto kvs = impl->alloc_dev<float>(sc_elems);
  if (!kvs.ok()) return kvs.status();
  impl->kv_scales = kvs.value();
  Q3_CUDA_CHECK(cudaMemset(impl->kv_scales, 0, sc_elems * sizeof(float)));

  impl->h_page_tables.assign(static_cast<size_t>(max_seqs) * impl->max_pages_per_slot, 0);
  // Default 1-to-1 flat mapping when caller doesn't set explicit page tables
  for (int s = 0; s < max_seqs; ++s) {
    for (int p = 0; p < impl->max_pages_per_slot; ++p) {
      int phys = s * impl->max_pages_per_slot + p;
      impl->h_page_tables[static_cast<size_t>(s) * impl->max_pages_per_slot + p] = phys % impl->num_kv_pages;
    }
  }
  auto dpt = impl->alloc_dev<int32_t>(impl->h_page_tables.size());
  if (!dpt.ok()) return dpt.status();
  impl->d_page_tables = dpt.value();
  Q3_CUDA_CHECK(cudaMemcpy(impl->d_page_tables, impl->h_page_tables.data(),
                           impl->h_page_tables.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

  // 4. Allocate scratch buffers
  int max_t = std::max(impl->max_chunk, max_seqs);
  int max_t_pad = (max_t + 3) & ~3;

  auto alloc_checked = [&](auto& dst, size_t n) -> Status {
    using PtrT = std::remove_reference_t<decltype(dst)>;
    using ElemT = std::remove_pointer_t<PtrT>;
    auto r = impl->alloc_dev<ElemT>(n);
    if (!r.ok()) return r.status();
    dst = r.value();
    return Status::Ok();
  };
  if (auto s = alloc_checked(impl->d_tokens, max_t); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_slots, max_seqs); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_positions, max_seqs); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_x, static_cast<size_t>(max_t) * kH); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_last_x, kH); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_act_i8, static_cast<size_t>(max_t_pad) * kInter); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_act_scale, max_t_pad); !s.ok()) return s;
  const size_t gemm_i32_elems = std::max(
      static_cast<size_t>(max_t_pad) * 6144,
      static_cast<size_t>((max_seqs + 3) & ~3) * static_cast<size_t>(kVocab));
  if (auto s = alloc_checked(impl->d_gemm_i32, gemm_i32_elems); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_qkv, static_cast<size_t>(max_t) * 4096); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_q_buf, static_cast<size_t>(max_t) * 2048); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_k_tmp, static_cast<size_t>(max_t) * 1024); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_v_tmp, static_cast<size_t>(max_t) * 1024); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_attn_out, static_cast<size_t>(max_t) * 2048); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_gate_up, static_cast<size_t>(max_t) * 6144); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_logits, static_cast<size_t>(max_seqs) * kVocab); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_part_out, static_cast<size_t>(max_seqs) * kQHeads * kDecodeSplits * kHeadDim); !s.ok())
    return s;
  if (auto s = alloc_checked(impl->d_part_m, static_cast<size_t>(max_seqs) * kQHeads * kDecodeSplits); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_part_l, static_cast<size_t>(max_seqs) * kQHeads * kDecodeSplits); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_argmax_v, static_cast<size_t>(max_seqs) * kArgmaxBlocks); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_argmax_i, static_cast<size_t>(max_seqs) * kArgmaxBlocks); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_out_ids, max_seqs); !s.ok()) return s;

  return std::unique_ptr<Qwen3W8A8CudaEngine>(new Qwen3W8A8CudaEngine(std::move(impl)));
}

Status Qwen3W8A8CudaEngine::reset_slot(int /*slot_id*/) { return Status::Ok(); }
Status Qwen3W8A8CudaEngine::reset_slot_async(int /*slot_id*/) { return Status::Ok(); }

Status Qwen3W8A8CudaEngine::set_page_table(int slot_id, const std::vector<int32_t>& pages) {
  if (slot_id < 0 || slot_id >= impl_->max_seqs) return Status::Error(ErrorCode::InvalidArg, "bad slot_id");
  int n = std::min<int>(static_cast<int>(pages.size()), impl_->max_pages_per_slot);
  int32_t* dst_h = impl_->h_page_tables.data() + static_cast<size_t>(slot_id) * impl_->max_pages_per_slot;
  for (int i = 0; i < n; ++i) dst_h[i] = pages[i];
  int32_t* dst_d = impl_->d_page_tables + static_cast<size_t>(slot_id) * impl_->max_pages_per_slot;
  Q3_CUDA_CHECK(cudaMemcpyAsync(dst_d, dst_h, static_cast<size_t>(n) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, impl_->stream()));
  return Status::Ok();
}

Status Qwen3W8A8CudaEngine::set_page_entry(int slot_id, int logical_page, int32_t physical_page) {
  if (slot_id < 0 || slot_id >= impl_->max_seqs || logical_page < 0 || logical_page >= impl_->max_pages_per_slot) {
    return Status::Error(ErrorCode::InvalidArg, "bad page entry");
  }
  size_t idx = static_cast<size_t>(slot_id) * impl_->max_pages_per_slot + logical_page;
  impl_->h_page_tables[idx] = physical_page;
  Q3_CUDA_CHECK(cudaMemcpyAsync(impl_->d_page_tables + idx, &impl_->h_page_tables[idx], sizeof(int32_t),
                                cudaMemcpyHostToDevice, impl_->stream()));
  return Status::Ok();
}

Status Qwen3W8A8CudaEngine::prefill(int slot_id, const std::vector<int32_t>& token_ids,
                                    int start_pos, bool compute_logits) {
  if (token_ids.empty()) return Status::Ok();
  const int total_T = static_cast<int>(token_ids.size());
  if (start_pos + total_T > impl_->max_ctx) {
    return Status::Error(ErrorCode::InvalidArg, "prefill exceeds max_ctx");
  }
  cudaStream_t st = impl_->stream();
  const int32_t* pt_slot = impl_->d_page_tables + static_cast<size_t>(slot_id) * impl_->max_pages_per_slot;

  for (int off = 0; off < total_T; off += impl_->max_chunk) {
    int T = std::min(impl_->max_chunk, total_T - off);
    int cur_start = start_pos + off;
    bool is_last_chunk = (off + T == total_T);

    Q3_CUDA_CHECK(cudaMemcpyAsync(impl_->d_tokens, token_ids.data() + off,
                                  static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    k_q3_embed_lookup<<<T, 128, 0, st>>>(impl_->d_tokens, impl_->embed_w, impl_->d_x, T, kH);

    int first_tb = cur_start >> 4;
    int last_tb = (cur_start + T - 1) >> 4;
    int num_tb = last_tb - first_tb + 1;

    for (int l = 0; l < kLayers; ++l) {
      const auto& lw = impl_->layers[l];
      k_q3_rmsnorm_quant_i8<<<T, 128, 0, st>>>(impl_->d_x, nullptr, lw.input_ln, impl_->d_act_i8,
                                               impl_->d_act_scale, T, kH, impl_->rms_eps);
      if (auto s = impl_->run_w8a8_linear(impl_->d_act_i8, impl_->d_act_scale, lw.qkv_w, lw.qkv_s,
                                          impl_->d_qkv, T, 4096, kH, false);
          !s.ok())
        return s;

      dim3 qkv_grid(T, kQHeads + kKvHeads);
      k_q3_qknorm_rope_r3_prefill<<<qkv_grid, 32, 0, st>>>(
          impl_->d_qkv, lw.q_norm, lw.k_norm, impl_->d_q_buf, impl_->d_k_tmp, impl_->d_v_tmp,
          T, cur_start, impl_->rms_eps, impl_->rope_theta, lw.has_r3, lw.r3_seed0);

      dim3 kv_grid(num_tb, kKvHeads * 2 * kKvBlocksPerHeadD);
      k_q3_kv8_block_store_prefill<<<kv_grid, 64, 0, st>>>(
          impl_->d_k_tmp, impl_->d_v_tmp, impl_->kv_data, impl_->kv_scales, pt_slot, l, cur_start, T);

      if (T >= 16) {
        dim3 attn_grid((T + 31) / 32, kKvHeads);
        k_q3_attn_prefill_kv8_tc<<<attn_grid, 128, sizeof(TcAttnSmem), st>>>(
            impl_->d_q_buf, impl_->kv_data, impl_->kv_scales, pt_slot, impl_->d_attn_out, l, cur_start, T);
      } else {
        dim3 attn_grid((T + 3) / 4, kKvHeads);
        k_q3_attn_prefill_kv8<<<attn_grid, 256, 0, st>>>(
            impl_->d_q_buf, impl_->kv_data, impl_->kv_scales, pt_slot, impl_->d_attn_out, l, cur_start, T);
      }

      k_q3_quant_bf16_to_i8<<<T, 128, 0, st>>>(impl_->d_attn_out, impl_->d_act_i8, impl_->d_act_scale, T, 2048);
      if (auto s = impl_->run_w8a8_linear(impl_->d_act_i8, impl_->d_act_scale, lw.o_w, lw.o_s,
                                          impl_->d_x, T, kH, 2048, true);
          !s.ok())
        return s;

      k_q3_rmsnorm_quant_i8<<<T, 128, 0, st>>>(impl_->d_x, nullptr, lw.post_attn_ln, impl_->d_act_i8,
                                               impl_->d_act_scale, T, kH, impl_->rms_eps);
      if (auto s = impl_->run_w8a8_linear(impl_->d_act_i8, impl_->d_act_scale, lw.gate_up_w, lw.gate_up_s,
                                          impl_->d_gate_up, T, 6144, kH, false);
          !s.ok())
        return s;

      k_q3_swiglu_r4_quant_i8<<<T, 256, 0, st>>>(impl_->d_gate_up, impl_->d_act_i8, impl_->d_act_scale,
                                                 T, kInter, lw.has_r4, lw.r4_seed0);
      if (auto s = impl_->run_w8a8_linear(impl_->d_act_i8, impl_->d_act_scale, lw.down_w, lw.down_s,
                                          impl_->d_x, T, kH, kInter, true);
          !s.ok())
        return s;
    }

    if (is_last_chunk && compute_logits) {
      k_q3_extract_last_row<<<(kH + 255) / 256, 256, 0, st>>>(impl_->d_x, impl_->d_last_x, T, kH);
      k_q3_rmsnorm_quant_i8<<<1, 128, 0, st>>>(impl_->d_last_x, nullptr, impl_->final_norm_w,
                                               impl_->d_act_i8, impl_->d_act_scale, 1, kH, impl_->rms_eps);
      if (auto s = impl_->run_w8a8_linear(impl_->d_act_i8, impl_->d_act_scale, impl_->lm_head_w,
                                          impl_->lm_head_s, impl_->d_logits, 1, kVocab, kH, false);
          !s.ok())
        return s;
      dim3 ag_grid(kArgmaxBlocks, 1);
      k_q3_argmax_s1<<<ag_grid, 256, 0, st>>>(impl_->d_logits, impl_->d_argmax_v, impl_->d_argmax_i, 1, kVocab);
      k_q3_argmax_s2<<<1, 64, 0, st>>>(impl_->d_argmax_v, impl_->d_argmax_i, impl_->d_out_ids, 1);
    }
  }
  return Status::Ok();
}

Status Qwen3W8A8CudaEngine::decode_batch(const std::vector<int>& slots,
                                         const std::vector<int32_t>& token_ids,
                                         const std::vector<int>& positions) {
  const int B = static_cast<int>(slots.size());
  if (B <= 0 || B > impl_->max_seqs) return Status::Error(ErrorCode::InvalidArg, "bad decode batch size");
  cudaStream_t st = impl_->stream();

  Q3_CUDA_CHECK(cudaMemcpyAsync(impl_->d_slots, slots.data(), static_cast<size_t>(B) * sizeof(int),
                                cudaMemcpyHostToDevice, st));
  Q3_CUDA_CHECK(cudaMemcpyAsync(impl_->d_tokens, token_ids.data(), static_cast<size_t>(B) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st));
  Q3_CUDA_CHECK(cudaMemcpyAsync(impl_->d_positions, positions.data(), static_cast<size_t>(B) * sizeof(int),
                                cudaMemcpyHostToDevice, st));

  if (impl_->use_cuda_graph) {
    auto it = impl_->decode_graphs.find(B);
    if (it == impl_->decode_graphs.end()) {
      // Warmup once eagerly, then capture graph for batch size B
      if (auto s = impl_->launch_decode_body(B); !s.ok()) return s;
      Q3_CUDA_CHECK(cudaStreamSynchronize(st));
      cudaGraph_t graph = nullptr;
      Q3_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
      auto s = impl_->launch_decode_body(B);
      cudaError_t end_err = cudaStreamEndCapture(st, &graph);
      if (!s.ok() || end_err != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        return s.ok() ? Status::Error(ErrorCode::IoError, cudaGetErrorString(end_err)) : s;
      }
      cudaGraphExec_t exec = nullptr;
      Q3_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      cudaGraphDestroy(graph);
      impl_->decode_graphs[B] = exec;
      return Status::Ok();  // warmup run already produced valid outputs!
    }
    Q3_CUDA_CHECK(cudaGraphLaunch(it->second, st));
    return Status::Ok();
  }
  return impl_->launch_decode_body(B);
}

Result<std::vector<int32_t>> Qwen3W8A8CudaEngine::read_argmax_batch(int B) const {
  std::vector<int32_t> out(static_cast<size_t>(B));
  Q3_CUDA_CHECK(cudaMemcpyAsync(out.data(), impl_->d_out_ids, static_cast<size_t>(B) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, impl_->stream()));
  Q3_CUDA_CHECK(cudaStreamSynchronize(impl_->stream()));
  return out;
}

Result<std::vector<float>> Qwen3W8A8CudaEngine::read_logits_row(int row_idx) const {
  std::vector<bf16> h_bf16(kVocab);
  Q3_CUDA_CHECK(cudaMemcpyAsync(h_bf16.data(), impl_->d_logits + static_cast<size_t>(row_idx) * kVocab,
                                static_cast<size_t>(kVocab) * sizeof(bf16), cudaMemcpyDeviceToHost,
                                impl_->stream()));
  Q3_CUDA_CHECK(cudaStreamSynchronize(impl_->stream()));
  std::vector<float> out(kVocab);
  for (int i = 0; i < kVocab; ++i) out[i] = __bfloat162float(h_bf16[i]);
  return out;
}

Result<TopLogprobs> Qwen3W8A8CudaEngine::read_top_logprobs(int row_idx) const {
  auto lr = read_logits_row(row_idx);
  if (!lr.ok()) return lr.status();
  const auto& logits = lr.value();
  float max_v = -1e30f;
  for (float v : logits) max_v = std::max(max_v, v);
  double sum_e = 0.0;
  for (float v : logits) sum_e += std::exp(static_cast<double>(v - max_v));
  float lse = max_v + static_cast<float>(std::log(sum_e));

  std::vector<int32_t> idx(kVocab);
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + 20, idx.end(),
                    [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
  TopLogprobs res;
  res.next_token = idx[0];
  res.top_ids.assign(idx.begin(), idx.begin() + 20);
  res.top_logprobs.resize(20);
  for (int i = 0; i < 20; ++i) res.top_logprobs[i] = logits[idx[i]] - lse;
  return res;
}

double Qwen3W8A8CudaEngine::bench_decode_us(int B, int ctx_len, int iters, int warmup) {
  std::vector<int> slots(B), pos(B, ctx_len - 1);
  std::vector<int32_t> toks(B, 100);
  for (int i = 0; i < B; ++i) slots[i] = i;
  for (int i = 0; i < warmup; ++i) (void)decode_batch(slots, toks, pos);
  (void)impl_->ctx->synchronize();
  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  std::vector<double> times;
  for (int i = 0; i < iters; ++i) {
    cudaEventRecord(ev0, impl_->stream());
    (void)decode_batch(slots, toks, pos);
    cudaEventRecord(ev1, impl_->stream());
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    times.push_back(ms * 1000.0);
  }
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

double Qwen3W8A8CudaEngine::bench_prefill_us(int L, int iters, int warmup) {
  std::vector<int32_t> toks(L, 100);
  for (int i = 0; i < warmup; ++i) (void)prefill(0, toks, 0, true);
  (void)impl_->ctx->synchronize();
  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  std::vector<double> times;
  for (int i = 0; i < iters; ++i) {
    cudaEventRecord(ev0, impl_->stream());
    (void)prefill(0, toks, 0, true);
    cudaEventRecord(ev1, impl_->stream());
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    times.push_back(ms * 1000.0);
  }
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

OpBreakdown Qwen3W8A8CudaEngine::profile_decode_ops(int B, int ctx_len) {
  OpBreakdown bd;
  cudaStream_t st = impl_->stream();
  std::vector<int> slots(B), pos(B, std::max(0, ctx_len - 1));
  std::vector<int32_t> toks(B, 100);
  for (int i = 0; i < B; ++i) slots[i] = i;
  cudaMemcpyAsync(impl_->d_slots, slots.data(), static_cast<size_t>(B) * sizeof(int), cudaMemcpyHostToDevice, st);
  cudaMemcpyAsync(impl_->d_tokens, toks.data(), static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, st);
  cudaMemcpyAsync(impl_->d_positions, pos.data(), static_cast<size_t>(B) * sizeof(int), cudaMemcpyHostToDevice, st);

  // Warmup GPU clocks + cuBLASLt heuristics
  for (int w = 0; w < 5; ++w) (void)impl_->launch_decode_body(B);
  cudaStreamSynchronize(st);

  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  auto time_op = [&](const char* name, auto&& fn) {
    cudaEventRecord(ev0, st);
    fn();
    cudaEventRecord(ev1, st);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    bd.op_us[name] += static_cast<double>(ms) * 1000.0;
  };

  time_op("embed_lookup", [&]() { k_q3_embed_lookup<<<B, 128, 0, st>>>(impl_->d_tokens, impl_->embed_w, impl_->d_x, B, kH); });
  for (int l = 0; l < kLayers; ++l) {
    const auto& lw = impl_->layers[l];
    time_op("rmsnorm_quant_i8", [&]() {
      k_q3_rmsnorm_quant_i8<<<B, 128, 0, st>>>(impl_->d_x, nullptr, lw.input_ln, impl_->d_act_i8, impl_->d_act_scale, B, kH, impl_->rms_eps);
    });
    time_op("qkv_w8a8", [&]() {
      (void)impl_->run_w8a8_linear(impl_->d_act_i8, impl_->d_act_scale, lw.qkv_w, lw.qkv_s, impl_->d_qkv, B, 4096, kH, false);
    });
    time_op("qknorm_rope_r3_kv8", [&]() {
      dim3 qkv_grid(B, kQHeads + kKvHeads);
      k_q3_qknorm_rope_r3_kv8_decode<<<qkv_grid, 32, 0, st>>>(
          impl_->d_qkv, lw.q_norm, lw.k_norm, impl_->d_q_buf, impl_->kv_data, impl_->kv_scales,
          impl_->d_slots, impl_->d_positions, impl_->d_page_tables, impl_->max_pages_per_slot,
          l, B, impl_->rms_eps, impl_->rope_theta, lw.has_r3, lw.r3_seed0);
    });
    time_op("attn_split_kv8", [&]() {
      dim3 sp_grid(kDecodeSplits, kKvHeads, B);
      k_q3_split_kv_decode_s1<<<sp_grid, 32, 0, st>>>(
          impl_->d_q_buf, impl_->kv_data, impl_->kv_scales, impl_->d_slots, impl_->d_positions,
          impl_->d_page_tables, impl_->max_pages_per_slot, impl_->d_part_out, impl_->d_part_m,
          impl_->d_part_l, l, B);
      k_q3_split_kv_reduce_quant_i8<<<B, 256, 0, st>>>(
          impl_->d_part_out, impl_->d_part_m, impl_->d_part_l, impl_->d_act_i8, impl_->d_act_scale, B);
    });
    time_op("o_proj_w8a8", [&]() {
      (void)impl_->run_w8a8_linear(impl_->d_act_i8, impl_->d_act_scale, lw.o_w, lw.o_s, impl_->d_x, B, kH, 2048, true);
    });
    time_op("rmsnorm_quant_i8", [&]() {
      k_q3_rmsnorm_quant_i8<<<B, 128, 0, st>>>(impl_->d_x, nullptr, lw.post_attn_ln, impl_->d_act_i8, impl_->d_act_scale, B, kH, impl_->rms_eps);
    });
    time_op("gate_up_w8a8", [&]() {
      (void)impl_->run_w8a8_linear(impl_->d_act_i8, impl_->d_act_scale, lw.gate_up_w, lw.gate_up_s, impl_->d_gate_up, B, 6144, kH, false);
    });
    time_op("swiglu_r4_quant_i8", [&]() {
      k_q3_swiglu_r4_quant_i8<<<B, 256, 0, st>>>(impl_->d_gate_up, impl_->d_act_i8, impl_->d_act_scale, B, kInter, lw.has_r4, lw.r4_seed0);
    });
    time_op("down_proj_w8a8", [&]() {
      (void)impl_->run_w8a8_linear(impl_->d_act_i8, impl_->d_act_scale, lw.down_w, lw.down_s, impl_->d_x, B, kH, kInter, true);
    });
  }
  time_op("rmsnorm_quant_i8", [&]() {
    k_q3_rmsnorm_quant_i8<<<B, 128, 0, st>>>(impl_->d_x, nullptr, impl_->final_norm_w, impl_->d_act_i8, impl_->d_act_scale, B, kH, impl_->rms_eps);
  });
  time_op("lm_head_w8a8", [&]() {
    (void)impl_->run_w8a8_linear(impl_->d_act_i8, impl_->d_act_scale, impl_->lm_head_w, impl_->lm_head_s, impl_->d_logits, B, kVocab, kH, false);
  });
  time_op("argmax", [&]() {
    dim3 ag_grid(kArgmaxBlocks, B);
    k_q3_argmax_s1<<<ag_grid, 256, 0, st>>>(impl_->d_logits, impl_->d_argmax_v, impl_->d_argmax_i, B, kVocab);
    k_q3_argmax_s2<<<B, 64, 0, st>>>(impl_->d_argmax_v, impl_->d_argmax_i, impl_->d_out_ids, B);
  });

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  for (const auto& [_, u] : bd.op_us) bd.total_us += u;
  return bd;
}

OpBreakdown Qwen3W8A8CudaEngine::profile_prefill_ops(int L, int start_pos) {
  OpBreakdown bd;
  int T = std::min(L, impl_->max_chunk);
  cudaStream_t st = impl_->stream();
  std::vector<int32_t> toks(T, 100);
  const int32_t* pt_slot = impl_->d_page_tables;

  // Warmup
  for (int w = 0; w < 3; ++w) (void)prefill(0, toks, start_pos, true);
  cudaStreamSynchronize(st);

  cudaMemcpyAsync(impl_->d_tokens, toks.data(), static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, st);
  int first_tb = start_pos >> 4;
  int last_tb = (start_pos + T - 1) >> 4;
  int num_tb = last_tb - first_tb + 1;

  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  auto time_op = [&](const char* name, auto&& fn) {
    cudaEventRecord(ev0, st);
    fn();
    cudaEventRecord(ev1, st);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    bd.op_us[name] += static_cast<double>(ms) * 1000.0;
  };

  time_op("embed_lookup", [&]() { k_q3_embed_lookup<<<T, 128, 0, st>>>(impl_->d_tokens, impl_->embed_w, impl_->d_x, T, kH); });
  for (int l = 0; l < kLayers; ++l) {
    const auto& lw = impl_->layers[l];
    time_op("rmsnorm_quant_i8", [&]() {
      k_q3_rmsnorm_quant_i8<<<T, 128, 0, st>>>(impl_->d_x, nullptr, lw.input_ln, impl_->d_act_i8, impl_->d_act_scale, T, kH, impl_->rms_eps);
    });
    time_op("qkv_w8a8", [&]() {
      (void)impl_->run_w8a8_linear(impl_->d_act_i8, impl_->d_act_scale, lw.qkv_w, lw.qkv_s, impl_->d_qkv, T, 4096, kH, false);
    });
    time_op("qknorm_rope_r3", [&]() {
      dim3 qkv_grid(T, kQHeads + kKvHeads);
      k_q3_qknorm_rope_r3_prefill<<<qkv_grid, 32, 0, st>>>(
          impl_->d_qkv, lw.q_norm, lw.k_norm, impl_->d_q_buf, impl_->d_k_tmp, impl_->d_v_tmp,
          T, start_pos, impl_->rms_eps, impl_->rope_theta, lw.has_r3, lw.r3_seed0);
    });
    time_op("kv8_block_store", [&]() {
      dim3 kv_grid(num_tb, kKvHeads * 2 * kKvBlocksPerHeadD);
      k_q3_kv8_block_store_prefill<<<kv_grid, 64, 0, st>>>(
          impl_->d_k_tmp, impl_->d_v_tmp, impl_->kv_data, impl_->kv_scales, pt_slot, l, start_pos, T);
    });
    time_op("attn_prefill_kv8", [&]() {
      if (T >= 16) {
        dim3 attn_grid((T + 31) / 32, kKvHeads);
        k_q3_attn_prefill_kv8_tc<<<attn_grid, 128, sizeof(TcAttnSmem), st>>>(
            impl_->d_q_buf, impl_->kv_data, impl_->kv_scales, pt_slot, impl_->d_attn_out, l, start_pos, T);
      } else {
        dim3 attn_grid((T + 3) / 4, kKvHeads);
        k_q3_attn_prefill_kv8<<<attn_grid, 256, 0, st>>>(
            impl_->d_q_buf, impl_->kv_data, impl_->kv_scales, pt_slot, impl_->d_attn_out, l, start_pos, T);
      }
    });
    time_op("quant_attn_out", [&]() {
      k_q3_quant_bf16_to_i8<<<T, 128, 0, st>>>(impl_->d_attn_out, impl_->d_act_i8, impl_->d_act_scale, T, 2048);
    });
    time_op("o_proj_w8a8", [&]() {
      (void)impl_->run_w8a8_linear(impl_->d_act_i8, impl_->d_act_scale, lw.o_w, lw.o_s, impl_->d_x, T, kH, 2048, true);
    });
    time_op("rmsnorm_quant_i8", [&]() {
      k_q3_rmsnorm_quant_i8<<<T, 128, 0, st>>>(impl_->d_x, nullptr, lw.post_attn_ln, impl_->d_act_i8, impl_->d_act_scale, T, kH, impl_->rms_eps);
    });
    time_op("gate_up_w8a8", [&]() {
      (void)impl_->run_w8a8_linear(impl_->d_act_i8, impl_->d_act_scale, lw.gate_up_w, lw.gate_up_s, impl_->d_gate_up, T, 6144, kH, false);
    });
    time_op("swiglu_r4_quant_i8", [&]() {
      k_q3_swiglu_r4_quant_i8<<<T, 256, 0, st>>>(impl_->d_gate_up, impl_->d_act_i8, impl_->d_act_scale, T, kInter, lw.has_r4, lw.r4_seed0);
    });
    time_op("down_proj_w8a8", [&]() {
      (void)impl_->run_w8a8_linear(impl_->d_act_i8, impl_->d_act_scale, lw.down_w, lw.down_s, impl_->d_x, T, kH, kInter, true);
    });
  }
  time_op("lm_head_w8a8", [&]() {
    k_q3_extract_last_row<<<(kH + 255) / 256, 256, 0, st>>>(impl_->d_x, impl_->d_last_x, T, kH);
    k_q3_rmsnorm_quant_i8<<<1, 128, 0, st>>>(impl_->d_last_x, nullptr, impl_->final_norm_w, impl_->d_act_i8, impl_->d_act_scale, 1, kH, impl_->rms_eps);
    (void)impl_->run_w8a8_linear(impl_->d_act_i8, impl_->d_act_scale, impl_->lm_head_w, impl_->lm_head_s, impl_->d_logits, 1, kVocab, kH, false);
  });

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  for (const auto& [_, u] : bd.op_us) bd.total_us += u;
  return bd;
}

}  // namespace finfer::cuda
