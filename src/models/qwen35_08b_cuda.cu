#include "finfer/models/qwen35_08b_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <map>
#include <numeric>
#include <vector>

#include "finfer/runtime/safetensors.hpp"

namespace finfer::cuda {
namespace {

using bf16 = __nv_bfloat16;

// ============================================================================
// Baseline & Optimized CUDA Kernels for Qwen3.5-0.8B (sm_89)
// ============================================================================

__global__ void k_embed_lookup(const int32_t* token_ids, const bf16* embed_w, bf16* out, int T, int H) {
  int t = blockIdx.x;
  int tid = threadIdx.x;
  if (t >= T) return;
  int tok = token_ids[t];
  const bf16* src = embed_w + static_cast<size_t>(tok) * H;
  bf16* dst = out + static_cast<size_t>(t) * H;
  for (int i = tid; i < H; i += blockDim.x) dst[i] = src[i];
}

__global__ void k_residual_add(bf16* x, const bf16* delta, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(delta[i]));
  }
}

// Gemma-style RMSNorm: y = rmsnorm(x.float()) * (1.0f + w.float())
__global__ void k_rmsnorm_gemma(const bf16* x, const bf16* w, bf16* y, int T, int H, float eps) {
  int t = blockIdx.x;
  if (t >= T) return;
  const bf16* xr = x + static_cast<size_t>(t) * H;
  bf16* yr = y + static_cast<size_t>(t) * H;
  float sum_sq = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    sum_sq += v * v;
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
  float inv = smem[0];
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float v = __bfloat162float(xr[i]) * inv * (1.0f + __bfloat162float(w[i]));
    yr[i] = __float2bfloat16(v);
  }
}

// OPTIMIZED: Fused residual add + Gemma RMSNorm with 128-bit (uint4 = 8x bf16) vectorized memory traffic!
__global__ void k_fused_residual_rmsnorm_gemma(bf16* x, const bf16* delta, const bf16* w, bf16* y,
                                               int T, int H, float eps) {
  int t = blockIdx.x;
  if (t >= T) return;
  const int H8 = H / 8;
  uint4* xr8 = reinterpret_cast<uint4*>(x + static_cast<size_t>(t) * H);
  const uint4* dr8 = reinterpret_cast<const uint4*>(delta + static_cast<size_t>(t) * H);
  const uint4* w8 = reinterpret_cast<const uint4*>(w);
  uint4* yr8 = reinterpret_cast<uint4*>(y + static_cast<size_t>(t) * H);

  float sum_sq = 0.0f;
  for (int i = threadIdx.x; i < H8; i += blockDim.x) {
    uint4 xv = xr8[i], dv = dr8[i];
    bf16* xb = reinterpret_cast<bf16*>(&xv);
    const bf16* db = reinterpret_cast<const bf16*>(&dv);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float s = __bfloat162float(xb[k]) + __bfloat162float(db[k]);
      xb[k] = __float2bfloat16(s);
      sum_sq += s * s;
    }
    xr8[i] = xv;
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
  float inv = smem[0];
  for (int i = threadIdx.x; i < H8; i += blockDim.x) {
    uint4 xv = xr8[i], wv = w8[i], yv;
    const bf16* xb = reinterpret_cast<const bf16*>(&xv);
    const bf16* wb = reinterpret_cast<const bf16*>(&wv);
    bf16* yb = reinterpret_cast<bf16*>(&yv);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      yb[k] = __float2bfloat16(__bfloat162float(xb[k]) * inv * (1.0f + __bfloat162float(wb[k])));
    }
    yr8[i] = yv;
  }
}

__global__ void k_silu_mul(const bf16* gate_up, bf16* out, int T, int I) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = T * I;
  if (idx >= total) return;
  int t = idx / I;
  int i = idx % I;
  const bf16* row = gate_up + static_cast<size_t>(t) * (2 * I);
  float g = __bfloat162float(row[i]);
  float u = __bfloat162float(row[I + i]);
  float sg = g / (1.0f + expf(-g));
  out[idx] = __float2bfloat16(sg * u);
}

// Vectorized 64-bit (uint2 = 4x bf16) SwiGLU with 64-thread blocks for high SM utilization at B=1..16.
__global__ void k_silu_mul_vec8(const bf16* gate_up, bf16* out, int T, int I) {
  const int I4 = I / 4;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * I4) return;
  int t = idx / I4;
  int i4 = idx % I4;
  const uint2* row = reinterpret_cast<const uint2*>(gate_up + static_cast<size_t>(t) * (2 * I));
  uint2 gv = row[i4];
  uint2 uv = row[I4 + i4];
  const bf16* gb = reinterpret_cast<const bf16*>(&gv);
  const bf16* ub = reinterpret_cast<const bf16*>(&uv);
  uint2 ov;
  bf16* ob = reinterpret_cast<bf16*>(&ov);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float g = __bfloat162float(gb[k]);
    float u = __bfloat162float(ub[k]);
    ob[k] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
  }
  reinterpret_cast<uint2*>(out)[idx] = ov;
}

// 2D-parallel uint4 (8x bf16) 16-step register-tiled Causal Conv1d + SiLU for prefill:
// Each thread processes 16 consecutive timesteps in registers -> reads qkv_in & conv_w ONCE (zero 4x over-fetch!).
// Grid: ((C/8 + 31)/32, (T + 15)/16), Block: (32, 1) -> 24 * 32 = 768 blocks at L=512.
constexpr int kConvTileT = 16;
__global__ void k_conv1d_silu_prefill_2d(const bf16* qkv_in, const bf16* conv_w, bf16* conv_state_all,
                                         const int* slots, bf16* qkv_out, int T, int C, int in_stride) {
  const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
  const int t_start = blockIdx.y * kConvTileT;
  const int C8 = C >> 3;
  if (c8 >= C8 || t_start >= T) return;
  const int c0 = c8 << 3;
  const int t_end = min(T, t_start + kConvTileT);
  const int slot_id = slots[0];
  bf16* st_base = conv_state_all + (static_cast<size_t>(slot_id) * C + c0) * 4;

  // Load 4x8 conv weights ONCE into registers
  float w0[8], w1[8], w2[8], w3[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const bf16* cw = conv_w + (c0 + k) * 4;
    w0[k] = __bfloat162float(cw[0]);
    w1[k] = __bfloat162float(cw[1]);
    w2[k] = __bfloat162float(cw[2]);
    w3[k] = __bfloat162float(cw[3]);
  }

  auto load_tap = [&](int tt, int st_col, float dst[8]) {
    if (tt >= 0) {
      uint4 u = reinterpret_cast<const uint4*>(qkv_in + static_cast<size_t>(tt) * in_stride + c0)[0];
      const bf16* b = reinterpret_cast<const bf16*>(&u);
#pragma unroll
      for (int k = 0; k < 8; ++k) dst[k] = __bfloat162float(b[k]);
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) dst[k] = __bfloat162float(st_base[k * 4 + st_col]);
    }
  };

  float s0[8], s1[8], s2[8];
  load_tap(t_start - 3, 3 + (t_start - 3), s0);
  load_tap(t_start - 2, 3 + (t_start - 2), s1);
  load_tap(t_start - 1, 3 + (t_start - 1), s2);

  for (int t = t_start; t < t_end; ++t) {
    uint4 x_raw = reinterpret_cast<const uint4*>(qkv_in + static_cast<size_t>(t) * in_stride + c0)[0];
    const bf16* xb = reinterpret_cast<const bf16*>(&x_raw);
    uint4 out_u;
    bf16* ob = reinterpret_cast<bf16*>(&out_u);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float x = __bfloat162float(xb[k]);
      float acc = s0[k] * w0[k] + s1[k] * w1[k] + s2[k] * w2[k] + x * w3[k];
      ob[k] = __float2bfloat16(acc / (1.0f + expf(-acc)));
      s0[k] = s1[k];
      s1[k] = s2[k];
      s2[k] = x;
    }
    reinterpret_cast<uint4*>(qkv_out + static_cast<size_t>(t) * C + c0)[0] = out_u;
  }

  if (t_end == T) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      st_base[k * 4 + 0] = __float2bfloat16(0.0f);
      st_base[k * 4 + 1] = __float2bfloat16(s0[k]);
      st_base[k * 4 + 2] = __float2bfloat16(s1[k]);
      st_base[k * 4 + 3] = __float2bfloat16(s2[k]);
    }
  }
}

// Causal Conv1d (kernel=4, C=6144) for prefill of 1 sequence (slots[0]) of length T, updating conv_state[slot, C, 4].
__global__ void k_conv1d_silu_prefill(const bf16* qkv_in, const bf16* conv_w, bf16* conv_state_all,
                                      const int* slots, bf16* qkv_out, int T, int C, int in_stride) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  int slot_id = slots[0];
  bf16* st = conv_state_all + (static_cast<size_t>(slot_id) * C + c) * 4;
  float w0 = __bfloat162float(conv_w[c * 4 + 0]);
  float w1 = __bfloat162float(conv_w[c * 4 + 1]);
  float w2 = __bfloat162float(conv_w[c * 4 + 2]);
  float w3 = __bfloat162float(conv_w[c * 4 + 3]);
  float s0 = __bfloat162float(st[1]);
  float s1 = __bfloat162float(st[2]);
  float s2 = __bfloat162float(st[3]);
  for (int t = 0; t < T; ++t) {
    float x = __bfloat162float(qkv_in[static_cast<size_t>(t) * in_stride + c]);
    float acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
    float y = acc / (1.0f + expf(-acc));
    qkv_out[static_cast<size_t>(t) * C + c] = __float2bfloat16(y);
    s0 = s1;
    s1 = s2;
    s2 = x;
  }
  st[0] = __float2bfloat16(0.0f);
  st[1] = __float2bfloat16(s0);
  st[2] = __float2bfloat16(s1);
  st[3] = __float2bfloat16(s2);
}

// Causal Conv1d + SiLU for batched decode (B sequences, 1 token each).
__global__ void k_conv1d_silu_decode(const bf16* qkv_in, const bf16* conv_w, bf16* conv_state_all,
                                     const int* slots, bf16* qkv_out, int B, int C, int in_stride) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * C) return;
  int b = idx / C;
  int c = idx % C;
  int slot = slots[b];
  bf16* st = conv_state_all + (static_cast<size_t>(slot) * C + c) * 4;
  float s0 = __bfloat162float(st[1]);
  float s1 = __bfloat162float(st[2]);
  float s2 = __bfloat162float(st[3]);
  float x = __bfloat162float(qkv_in[static_cast<size_t>(b) * in_stride + c]);
  st[1] = __float2bfloat16(s1);
  st[2] = __float2bfloat16(s2);
  st[3] = __float2bfloat16(x);
  float acc = s0 * __bfloat162float(conv_w[c * 4 + 0]) + s1 * __bfloat162float(conv_w[c * 4 + 1]) +
              s2 * __bfloat162float(conv_w[c * 4 + 2]) + x * __bfloat162float(conv_w[c * 4 + 3]);
  qkv_out[idx] = __float2bfloat16(acc / (1.0f + expf(-acc)));
}

// Prepare decay g and beta from in_proj_ab [T, 32] (first 16 = a, next 16 = b).
__global__ void k_gdn_prep_ab(const bf16* ab, const float* A_log, const bf16* dt_bias,
                              float* decay_out, float* beta_out, int T, int H) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * H) return;
  int t = idx / H;
  int h = idx % H;
  float a = __bfloat162float(ab[t * 2 * H + h]);
  float b = __bfloat162float(ab[t * 2 * H + H + h]);
  float x = a + __bfloat162float(dt_bias[h]);
  float sp = (x > 20.0f) ? x : log1pf(expf(x));
  float g = -expf(A_log[h]) * sp;
  decay_out[idx] = expf(g);
  beta_out[idx] = 1.0f / (1.0f + expf(-b));
}

// Baseline GDN Recurrent Step: 1 block per (b, head), 128 threads (1 thread per V col).
// State layout: S[slot, head=16, k=128, v=128] in FP32.
__global__ void k_gdn_recurrent_baseline(const bf16* qkv, const float* decay, const float* beta,
                                         float* ssm_state_all, const int* slots, bf16* out,
                                         int B, int T, int H, int D) {
  // For prefill: B=1, T>=1; for decode: B>=1, T=1.
  int bh = blockIdx.x;
  int b = bh / H;
  int h = bh % H;
  int v_idx = threadIdx.x;  // 0..127
  int slot = slots[b];
  float* S = ssm_state_all + (static_cast<size_t>(slot) * H + h) * D * D;

  __shared__ float sq[128], sk[128], qn_buf[4], kn_buf[4];
  const float inv_sqrt_d = rsqrtf(static_cast<float>(D));

  for (int t = 0; t < T; ++t) {
    int seq_tok = b * T + t;
    const bf16* row = qkv + static_cast<size_t>(seq_tok) * (3 * H * D);
    float qv = __bfloat162float(row[h * D + v_idx]);
    float kv = __bfloat162float(row[H * D + h * D + v_idx]);
    float vv = __bfloat162float(row[2 * H * D + h * D + v_idx]);

    // L2 normalize q and k in FP32 (eps = 1e-6)
    float q2 = qv * qv, k2 = kv * kv;
    int lane = v_idx & 31, warp = v_idx >> 5;
    for (int off = 16; off > 0; off >>= 1) {
      q2 += __shfl_down_sync(0xffffffff, q2, off);
      k2 += __shfl_down_sync(0xffffffff, k2, off);
    }
    if (lane == 0) {
      qn_buf[warp] = q2;
      kn_buf[warp] = k2;
    }
    __syncthreads();
    if (warp == 0) {
      float qt = (lane < 4) ? qn_buf[lane] : 0.0f;
      float kt = (lane < 4) ? kn_buf[lane] : 0.0f;
      for (int off = 2; off > 0; off >>= 1) {
        qt += __shfl_down_sync(0xffffffff, qt, off);
        kt += __shfl_down_sync(0xffffffff, kt, off);
      }
      if (lane == 0) {
        qn_buf[0] = rsqrtf(qt + 1e-6f) * inv_sqrt_d;
        kn_buf[0] = rsqrtf(kt + 1e-6f);
      }
    }
    __syncthreads();
    sq[v_idx] = qv * qn_buf[0];
    sk[v_idx] = kv * kn_buf[0];
    __syncthreads();

    float dec = decay[seq_tok * H + h];
    float bet = beta[seq_tok * H + h];

    float kv_mem = 0.0f;
    for (int k = 0; k < D; ++k) {
      float s_val = S[k * D + v_idx] * dec;
      S[k * D + v_idx] = s_val;
      kv_mem += s_val * sk[k];
    }
    float delta = (vv - kv_mem) * bet;
    float o_val = 0.0f;
    for (int k = 0; k < D; ++k) {
      float s_new = S[k * D + v_idx] + sk[k] * delta;
      S[k * D + v_idx] = s_new;
      o_val += s_new * sq[k];
    }
    out[static_cast<size_t>(seq_tok) * (H * D) + h * D + v_idx] = __float2bfloat16(o_val);
    __syncthreads();
  }
}

// OPTIMIZED GDN Recurrent Step (Round 2):
// - 4-way Split-V across 4 blocks per (b, head) -> 64 blocks at B=1 (saturates all 24 SMs on sm_89)
// - 32 threads (1 warp) per block -> ZERO __syncthreads(), 100% coalesced 128B warp reads/writes of S
// - SMEM-resident s_tile[128][32] (16 KB, zero bank conflicts) -> 1 HBM read + 1 HBM write of S for ANY T (1 or 512!)
// - Fuses a/b decay & beta prep directly inside the warp.
__global__ void k_gdn_recurrent_smem_splitv(const bf16* qkv, const bf16* ab_in, const float* A_log,
                                            const bf16* dt_bias, float* ssm_state_all, const int* slots,
                                            bf16* out, int B, int T, int H, int D, int ab_stride) {
  const int blk = blockIdx.x;
  const int tile = blk & 3;
  const int bh = blk >> 2;
  const int b = bh / H;
  const int h = bh % H;
  const int lane = threadIdx.x;  // 0..31 (1 warp)
  const int v_global = tile * 32 + lane;
  const int slot = slots[b];
  float* S = ssm_state_all + (static_cast<size_t>(slot) * H + h) * D * D;

  __shared__ float s_tile[128][32];
  __shared__ float sq[128];
  __shared__ float sk[128];

  // Load S tile ONCE from HBM (100% coalesced across warp)
#pragma unroll 4
  for (int k = 0; k < 128; ++k) {
    s_tile[k][lane] = S[k * 128 + v_global];
  }

  const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
  const float neg_exp_a = -expf(A_log[h]);
  const float dtb = __bfloat162float(dt_bias[h]);

  for (int t = 0; t < T; ++t) {
    const int seq_tok = b * T + t;
    const bf16* row = qkv + static_cast<size_t>(seq_tok) * (3 * H * D);

    // Load 4 elements of q and k per lane -> warp L2 norm with zero __syncthreads()
    float q4[4], k4[4];
    float q2 = 0.0f, k2 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int idx = i * 32 + lane;
      q4[i] = __bfloat162float(row[h * D + idx]);
      k4[i] = __bfloat162float(row[H * D + h * D + idx]);
      q2 += q4[i] * q4[i];
      k2 += k4[i] * k4[i];
    }
    for (int off = 16; off > 0; off >>= 1) {
      q2 += __shfl_xor_sync(0xffffffff, q2, off);
      k2 += __shfl_xor_sync(0xffffffff, k2, off);
    }
    float q_scale = rsqrtf(q2 + 1e-6f) * inv_sqrt_d;
    float k_scale = rsqrtf(k2 + 1e-6f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int idx = i * 32 + lane;
      sq[idx] = q4[i] * q_scale;
      sk[idx] = k4[i] * k_scale;
    }
    __syncwarp();

    const bf16* ab_row = ab_in + static_cast<size_t>(seq_tok) * ab_stride;
    float a = __bfloat162float(ab_row[h]);
    float bv = __bfloat162float(ab_row[H + h]);
    float x = a + dtb;
    float sp = (x > 20.0f) ? x : log1pf(expf(x));
    float dec = expf(neg_exp_a * sp);
    float bet = 1.0f / (1.0f + expf(-bv));
    float vv = __bfloat162float(row[2 * H * D + h * D + v_global]);

    float kv_mem = 0.0f;
#pragma unroll 4
    for (int k = 0; k < 128; ++k) {
      kv_mem += s_tile[k][lane] * sk[k];
    }
    float delta = (vv - kv_mem * dec) * bet;

    float o_val = 0.0f;
#pragma unroll 4
    for (int k = 0; k < 128; ++k) {
      float s_new = s_tile[k][lane] * dec + sk[k] * delta;
      s_tile[k][lane] = s_new;
      o_val += s_new * sq[k];
    }
    out[static_cast<size_t>(seq_tok) * (H * D) + h * D + v_global] = __float2bfloat16(o_val);
  }

  // Write updated S tile ONCE back to HBM
#pragma unroll 4
  for (int k = 0; k < 128; ++k) {
    S[k * 128 + v_global] = s_tile[k][lane];
  }
}

// High-occupancy L2-resident GDN Decode (T == 1): 0 SMEM for S (only 1 KB for sq/sk -> 8x higher SM occupancy!).
// Grid: B * H * 4 blocks, Block: 32 threads (1 warp). Pass 1 streams S into 32 MiB L2; Pass 2 updates S from L2.
__global__ void k_gdn_decode_hiocc(const bf16* qkv, const bf16* ab_in, const float* A_log,
                                   const bf16* dt_bias, float* ssm_state_all, const int* slots,
                                   bf16* out, int B, int H, int D, int ab_stride) {
  const int blk = blockIdx.x;
  const int tile = blk & 3;
  const int bh = blk >> 2;
  const int b = bh / H;
  const int h = bh % H;
  const int lane = threadIdx.x;
  const int v_global = tile * 32 + lane;
  const int slot = slots[b];
  float* S = ssm_state_all + (static_cast<size_t>(slot) * H + h) * D * D;

  __shared__ float sq[128];
  __shared__ float sk[128];

  const bf16* row = qkv + static_cast<size_t>(b) * (3 * H * D);
  float q4[4], k4[4];
  float q2 = 0.0f, k2 = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int idx = i * 32 + lane;
    q4[i] = __bfloat162float(row[h * D + idx]);
    k4[i] = __bfloat162float(row[H * D + h * D + idx]);
    q2 += q4[i] * q4[i];
    k2 += k4[i] * k4[i];
  }
  for (int off = 16; off > 0; off >>= 1) {
    q2 += __shfl_xor_sync(0xffffffff, q2, off);
    k2 += __shfl_xor_sync(0xffffffff, k2, off);
  }
  float q_scale = rsqrtf(q2 + 1e-6f) * rsqrtf(static_cast<float>(D));
  float k_scale = rsqrtf(k2 + 1e-6f);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int idx = i * 32 + lane;
    sq[idx] = q4[i] * q_scale;
    sk[idx] = k4[i] * k_scale;
  }
  __syncwarp();

  const bf16* ab_row = ab_in + static_cast<size_t>(b) * ab_stride;
  float a = __bfloat162float(ab_row[h]);
  float bv = __bfloat162float(ab_row[H + h]);
  float x = a + __bfloat162float(dt_bias[h]);
  float sp = (x > 20.0f) ? x : log1pf(expf(x));
  float dec = expf(-expf(A_log[h]) * sp);
  float bet = 1.0f / (1.0f + expf(-bv));
  float vv = __bfloat162float(row[2 * H * D + h * D + v_global]);

  float kv_mem = 0.0f;
#pragma unroll 4
  for (int k = 0; k < 128; ++k) {
    kv_mem += S[k * 128 + v_global] * sk[k];
  }
  float delta = (vv - kv_mem * dec) * bet;

  float o_val = 0.0f;
#pragma unroll 4
  for (int k = 0; k < 128; ++k) {
    float s_new = S[k * 128 + v_global] * dec + sk[k] * delta;
    S[k * 128 + v_global] = s_new;
    o_val += s_new * sq[k];
  }
  out[static_cast<size_t>(b) * (H * D) + h * D + v_global] = __float2bfloat16(o_val);
}

// Fast 1-warp (32 threads x 4 elems = 128) GDN RMSNormGated: zero __syncthreads(), supports strided z.
__global__ void k_rmsnorm_gated_warp(const bf16* x, const bf16* z, const float* w, bf16* out,
                                     int T, int H, int z_stride, float eps) {
  int row = blockIdx.x;
  if (row >= T * H) return;
  int t = row / H;
  int h = row % H;
  int lane = threadIdx.x;  // 0..31
  const uint2* x4 = reinterpret_cast<const uint2*>(x + static_cast<size_t>(row) * 128);
  const uint2* z4 = reinterpret_cast<const uint2*>(z + static_cast<size_t>(t) * z_stride + h * 128);
  const float4* w4 = reinterpret_cast<const float4*>(w);
  uint2* o4 = reinterpret_cast<uint2*>(out + static_cast<size_t>(row) * 128);

  uint2 xv_raw = x4[lane];
  uint2 zv_raw = z4[lane];
  float4 wv = w4[lane];
  const bf16* xb = reinterpret_cast<const bf16*>(&xv_raw);
  const bf16* zb = reinterpret_cast<const bf16*>(&zv_raw);
  float xf[4] = {__bfloat162float(xb[0]), __bfloat162float(xb[1]),
                 __bfloat162float(xb[2]), __bfloat162float(xb[3])};
  float v2 = xf[0] * xf[0] + xf[1] * xf[1] + xf[2] * xf[2] + xf[3] * xf[3];
  for (int off = 16; off > 0; off >>= 1) v2 += __shfl_xor_sync(0xffffffff, v2, off);
  float inv = rsqrtf(v2 / 128.0f + eps);

  const float wf[4] = {wv.x, wv.y, wv.z, wv.w};
  uint2 out_raw;
  bf16* ob = reinterpret_cast<bf16*>(&out_raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float zv = __bfloat162float(zb[i]);
    float sz = zv / (1.0f + expf(-zv));
    float normed = __bfloat162float(__float2bfloat16(xf[i] * inv)) * wf[i] * sz;
    ob[i] = __float2bfloat16(normed);
  }
  o4[lane] = out_raw;
}

// ============================================================================
// FLA Chunkwise WY Parallel Gated Delta Rule (C=64) Kernels for Prefill
// (All matrix multiplies run on cuBLAS Tensor Cores via gemm_bf16_strided_batched)
// ============================================================================
constexpr int kGdnChunk = 64;

// Step 1a: Compute chunk-local cumsum of log-decay gc[H, Tp], beta[H, Tp], and chunk-end decay gclast[H, Nc].
// Grid: H * Nc blocks, Block: 64 threads (1 thread per token i in chunk).
__global__ void k_gdn_chunk_cumsum(const bf16* ab_in, const float* A_log, const bf16* dt_bias,
                                   float* gc_out, float* beta_out, float* gclast_out,
                                   int T, int Tp, int H, int Nc, int ab_stride) {
  const int blk = blockIdx.x;
  const int h = blk / Nc;
  const int c = blk % Nc;
  const int i = threadIdx.x;  // 0..63
  const int t = c * kGdnChunk + i;

  __shared__ float sg[kGdnChunk];
  float g_val = 0.0f;
  float bet = 0.0f;
  if (t < T) {
    const bf16* row = ab_in + static_cast<size_t>(t) * ab_stride;
    float a = __bfloat162float(row[h]);
    float bv = __bfloat162float(row[H + h]);
    float x = a + __bfloat162float(dt_bias[h]);
    float sp = (x > 20.0f) ? x : log1pf(expf(x));
    g_val = -expf(A_log[h]) * sp;
    bet = 1.0f / (1.0f + expf(-bv));
  }
  sg[i] = g_val;
  __syncthreads();

  // Inclusive prefix sum over 64 elements in SMEM (Hillis-Steele, 6 steps)
  for (int off = 1; off < kGdnChunk; off <<= 1) {
    float add = (i >= off) ? sg[i - off] : 0.0f;
    __syncthreads();
    sg[i] += add;
    __syncthreads();
  }
  const size_t idx = static_cast<size_t>(h) * Tp + t;
  gc_out[idx] = sg[i];
  beta_out[idx] = bet;
  if (i == kGdnChunk - 1) {
    gclast_out[h * Nc + c] = sg[kGdnChunk - 1];
  }
}

// Step 1b: L2-normalize q & k and pack head-first [H, Tp, 128] tensors for strided batched Tensor Core GEMMs.
// Grid: H * Tp blocks, Block: 32 threads (1 warp -> 4 dims/thread via float4/uint2).
__global__ void k_gdn_chunk_norm_pack(const bf16* qkv, const float* gc_in, const float* beta_in,
                                      const float* gclast_in, bf16* q_out, bf16* qg_out,
                                      bf16* k_out, bf16* kbeta_out, bf16* kbetag_out,
                                      bf16* kdecay_out, bf16* vbeta_out,
                                      int T, int Tp, int H, int Nc) {
  const int blk = blockIdx.x;
  const int h = blk / Tp;
  const int t = blk % Tp;
  const int lane = threadIdx.x;  // 0..31 -> dims [lane*4 .. lane*4+3]
  const size_t dst_off = (static_cast<size_t>(h) * Tp + t) * 128;

  if (t >= T) {
    uint2 z = make_uint2(0, 0);
    reinterpret_cast<uint2*>(q_out + dst_off)[lane] = z;
    reinterpret_cast<uint2*>(qg_out + dst_off)[lane] = z;
    reinterpret_cast<uint2*>(k_out + dst_off)[lane] = z;
    reinterpret_cast<uint2*>(kbeta_out + dst_off)[lane] = z;
    reinterpret_cast<uint2*>(kbetag_out + dst_off)[lane] = z;
    reinterpret_cast<uint2*>(kdecay_out + dst_off)[lane] = z;
    reinterpret_cast<uint2*>(vbeta_out + dst_off)[lane] = z;
    return;
  }

  const bf16* row = qkv + static_cast<size_t>(t) * (3 * H * 128);
  uint2 qr = reinterpret_cast<const uint2*>(row + h * 128)[lane];
  uint2 kr = reinterpret_cast<const uint2*>(row + H * 128 + h * 128)[lane];
  uint2 vr = reinterpret_cast<const uint2*>(row + 2 * H * 128 + h * 128)[lane];
  const bf16* qb = reinterpret_cast<const bf16*>(&qr);
  const bf16* kb = reinterpret_cast<const bf16*>(&kr);
  const bf16* vb = reinterpret_cast<const bf16*>(&vr);

  float qf[4], kf[4], vf[4];
  float q2 = 0.0f, k2 = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    qf[i] = __bfloat162float(qb[i]);
    kf[i] = __bfloat162float(kb[i]);
    vf[i] = __bfloat162float(vb[i]);
    q2 += qf[i] * qf[i];
    k2 += kf[i] * kf[i];
  }
  for (int off = 16; off > 0; off >>= 1) {
    q2 += __shfl_xor_sync(0xffffffff, q2, off);
    k2 += __shfl_xor_sync(0xffffffff, k2, off);
  }
  const float q_scale = rsqrtf(q2 + 1e-6f) * rsqrtf(128.0f);
  const float k_scale = rsqrtf(k2 + 1e-6f);
  const float gc = gc_in[static_cast<size_t>(h) * Tp + t];
  const float bet = beta_in[static_cast<size_t>(h) * Tp + t];
  const float gcl = gclast_in[h * Nc + (t / kGdnChunk)];
  const float egc = expf(gc);
  const float edec = expf(gcl - gc);

  auto pack4 = [](const float f[4]) {
    uint2 u;
    bf16* b = reinterpret_cast<bf16*>(&u);
    b[0] = __float2bfloat16(f[0]);
    b[1] = __float2bfloat16(f[1]);
    b[2] = __float2bfloat16(f[2]);
    b[3] = __float2bfloat16(f[3]);
    return u;
  };
  float oq[4], oqg[4], ok[4], okb[4], okbg[4], okd[4], ovb[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    oq[i] = qf[i] * q_scale;
    oqg[i] = oq[i] * egc;
    ok[i] = kf[i] * k_scale;
    okb[i] = ok[i] * bet;
    okbg[i] = okb[i] * egc;
    okd[i] = ok[i] * edec;
    ovb[i] = vf[i] * bet;
  }
  reinterpret_cast<uint2*>(q_out + dst_off)[lane] = pack4(oq);
  reinterpret_cast<uint2*>(qg_out + dst_off)[lane] = pack4(oqg);
  reinterpret_cast<uint2*>(k_out + dst_off)[lane] = pack4(ok);
  reinterpret_cast<uint2*>(kbeta_out + dst_off)[lane] = pack4(okb);
  reinterpret_cast<uint2*>(kbetag_out + dst_off)[lane] = pack4(okbg);
  reinterpret_cast<uint2*>(kdecay_out + dst_off)[lane] = pack4(okd);
  reinterpret_cast<uint2*>(vbeta_out + dst_off)[lane] = pack4(ovb);
}

// Step 2b: Strictly lower-triangular decay scaling + (I + M)^{-1} solve in SMEM (64x64).
// Grid: H * Nc blocks, Block: 64 threads.
__global__ void k_gdn_solve_tril_64(const float* kkt_f32, const float* gc_in, bf16* A_bf16,
                                    int Tp, int Nc) {
  const int blk = blockIdx.x;
  const int h = blk / Nc;
  const int c = blk % Nc;
  const int j = threadIdx.x;  // 0..63

  __shared__ float M[kGdnChunk][kGdnChunk + 1];
  __shared__ float A[kGdnChunk][kGdnChunk + 1];
  __shared__ float gc_s[kGdnChunk];

  gc_s[j] = gc_in[static_cast<size_t>(h) * Tp + c * kGdnChunk + j];
  __syncthreads();

  const float* src = kkt_f32 + static_cast<size_t>(blk) * (kGdnChunk * kGdnChunk);
  for (int i = 0; i < kGdnChunk; ++i) {
    M[i][j] = (j < i) ? (src[i * kGdnChunk + j] * expf(gc_s[i] - gc_s[j])) : 0.0f;
    A[i][j] = (j == i) ? 1.0f : 0.0f;
  }
  __syncthreads();

  // Forward substitution: A[i][j] = -sum_{m=j..i-1} M[i][m] * A[m][j]
  for (int i = 1; i < kGdnChunk; ++i) {
    if (j < i) {
      float acc = 0.0f;
      for (int m = j; m < i; ++m) acc += M[i][m] * A[m][j];
      A[i][j] = -acc;
    }
    __syncthreads();
  }

  bf16* dst = A_bf16 + static_cast<size_t>(blk) * (kGdnChunk * kGdnChunk);
  for (int i = 0; i < kGdnChunk; ++i) {
    dst[i * kGdnChunk + j] = __float2bfloat16(A[i][j]);
  }
}

// Step 3a: Snapshot FP32 S[slot, h] -> BF16 H_snap[h, c] AND decay S[slot, h] *= exp(gclast[h, c]) via float4/uint2!
// Grid: H * 16 blocks, Block: 256 threads (16384 floats / 4 = 4096 float4s per head = 16 * 256).
__global__ void k_gdn_snap_and_decay_S(float* S_slot, bf16* H_snap, const float* gclast_in,
                                       int c, int H, int Nc) {
  const int h = blockIdx.x / 16;
  const int idx4 = (blockIdx.x % 16) * 256 + threadIdx.x;  // 0..4095
  float4* s4 = reinterpret_cast<float4*>(S_slot + static_cast<size_t>(h) * 16384);
  uint2* h4 = reinterpret_cast<uint2*>(H_snap + (static_cast<size_t>(h) * Nc + c) * 16384);
  float4 v = s4[idx4];
  uint2 hb;
  bf16* b = reinterpret_cast<bf16*>(&hb);
  b[0] = __float2bfloat16(v.x);
  b[1] = __float2bfloat16(v.y);
  b[2] = __float2bfloat16(v.z);
  b[3] = __float2bfloat16(v.w);
  h4[idx4] = hb;
  float dec = expf(gclast_in[h * Nc + c]);
  s4[idx4] = make_float4(v.x * dec, v.y * dec, v.z * dec, v.w * dec);
}

// Step 4b: Apply causal lower-triangular mask (j <= i) and exp(gc[i] - gc[j]) decay to P = Q @ K^T.
// Grid: H * Nc blocks, Block: 64 threads.
__global__ void k_gdn_mask_decay_64(const float* P_f32, const float* gc_in, bf16* P_bf16,
                                    int Tp, int Nc) {
  const int blk = blockIdx.x;
  const int h = blk / Nc;
  const int c = blk % Nc;
  const int j = threadIdx.x;

  __shared__ float gc_s[kGdnChunk];
  gc_s[j] = gc_in[static_cast<size_t>(h) * Tp + c * kGdnChunk + j];
  __syncthreads();

  const float* src = P_f32 + static_cast<size_t>(blk) * (kGdnChunk * kGdnChunk);
  bf16* dst = P_bf16 + static_cast<size_t>(blk) * (kGdnChunk * kGdnChunk);
  for (int i = 0; i < kGdnChunk; ++i) {
    float v = (j <= i) ? (src[i * kGdnChunk + j] * expf(gc_s[i] - gc_s[j])) : 0.0f;
    dst[i * kGdnChunk + j] = __float2bfloat16(v);
  }
}

// Step 4d: Transpose O[H, Tp, 128] -> [T, H, 128] fused with RMSNormGated(O, z)!
// Grid: T * H blocks, Block: 32 threads (1 warp).
__global__ void k_rmsnorm_gated_from_chunk(const bf16* O_htd, const bf16* z, const float* w,
                                           bf16* out_thd, int T, int Tp, int H, int z_stride, float eps) {
  int row = blockIdx.x;
  if (row >= T * H) return;
  int t = row / H;
  int h = row % H;
  int lane = threadIdx.x;
  const uint2* x4 = reinterpret_cast<const uint2*>(O_htd + (static_cast<size_t>(h) * Tp + t) * 128);
  const uint2* z4 = reinterpret_cast<const uint2*>(z + static_cast<size_t>(t) * z_stride + h * 128);
  const float4* w4 = reinterpret_cast<const float4*>(w);
  uint2* o4 = reinterpret_cast<uint2*>(out_thd + static_cast<size_t>(row) * 128);

  uint2 xv_raw = x4[lane];
  uint2 zv_raw = z4[lane];
  float4 wv = w4[lane];
  const bf16* xb = reinterpret_cast<const bf16*>(&xv_raw);
  const bf16* zb = reinterpret_cast<const bf16*>(&zv_raw);
  float xf[4] = {__bfloat162float(xb[0]), __bfloat162float(xb[1]),
                 __bfloat162float(xb[2]), __bfloat162float(xb[3])};
  float v2 = xf[0] * xf[0] + xf[1] * xf[1] + xf[2] * xf[2] + xf[3] * xf[3];
  for (int off = 16; off > 0; off >>= 1) v2 += __shfl_xor_sync(0xffffffff, v2, off);
  float inv = rsqrtf(v2 / 128.0f + eps);

  const float wf[4] = {wv.x, wv.y, wv.z, wv.w};
  uint2 out_raw;
  bf16* ob = reinterpret_cast<bf16*>(&out_raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float zv = __bfloat162float(zb[i]);
    float sz = zv / (1.0f + expf(-zv));
    float normed = __bfloat162float(__float2bfloat16(xf[i] * inv)) * wf[i] * sz;
    ob[i] = __float2bfloat16(normed);
  }
  o4[lane] = out_raw;
}

// Baseline GDN RMSNormGated: plain weight * rmsnorm(x) * silu(z)
__global__ void k_rmsnorm_gated(const bf16* x, const bf16* z, const float* w, bf16* out,
                                int T_heads, int D, float eps) {
  int row = blockIdx.x;
  if (row >= T_heads) return;
  int d = threadIdx.x;
  float xv = __bfloat162float(x[static_cast<size_t>(row) * D + d]);
  float zv = __bfloat162float(z[static_cast<size_t>(row) * D + d]);
  float v2 = xv * xv;
  __shared__ float smem[4];
  int lane = d & 31, warp = d >> 5;
  for (int off = 16; off > 0; off >>= 1) v2 += __shfl_down_sync(0xffffffff, v2, off);
  if (lane == 0) smem[warp] = v2;
  __syncthreads();
  if (warp == 0) {
    float t = (lane < 4) ? smem[lane] : 0.0f;
    for (int off = 2; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffff, t, off);
    if (lane == 0) smem[0] = rsqrtf(t / static_cast<float>(D) + eps);
  }
  __syncthreads();
  float sz = zv / (1.0f + expf(-zv));
  float normed = __bfloat162float(__float2bfloat16(xv * smem[0])) * w[d] * sz;
  out[static_cast<size_t>(row) * D + d] = __float2bfloat16(normed);
}

// Full-Attn: Split q_proj [T, 8, 512] -> q [T, 8, 256] + gate [T, 8, 256], apply Gemma q_norm & k_norm,
// apply partial RoPE (first 64 of 256 dims, theta=1e7), and write K, V into flat or paged kv_cache.
__global__ void k_attn_prep_rope_kv(const bf16* qg_in, const bf16* kv_in, const bf16* q_norm_w,
                                    const bf16* k_norm_w, const int* slots, const int* positions,
                                    bf16* q_out, bf16* gate_out, bf16* k_cache, bf16* v_cache,
                                    int B, int T, int max_ctx, float eps, int qg_stride, int kv_stride,
                                    const int32_t* page_tables = nullptr, int max_pages_per_seq = 0) {
  // Grid: B * T * (8 + 2) = B * T * 10 blocks; blockDim = 256 (1 thread per head_dim).
  int blk = blockIdx.x;
  int seq_tok = blk / 10;
  int h_idx = blk % 10;
  int b = seq_tok / T;
  int t = seq_tok % T;
  int d = threadIdx.x;  // 0..255
  int pos = positions[b] + t;
  int slot = slots[b];

  __shared__ float smem[8];
  __shared__ float svec[256];

  if (h_idx < 8) {
    // Q head h_idx: qg_in layout [seq_tok, qg_stride] -> q is [h*512 .. +255], gate is [+256 .. +511]
    const bf16* src = qg_in + static_cast<size_t>(seq_tok) * qg_stride + h_idx * 512;
    float qv = __bfloat162float(src[d]);
    gate_out[(static_cast<size_t>(seq_tok) * 8 + h_idx) * 256 + d] = src[256 + d];

    float v2 = qv * qv;
    int lane = d & 31, warp = d >> 5;
    for (int off = 16; off > 0; off >>= 1) v2 += __shfl_down_sync(0xffffffff, v2, off);
    if (lane == 0) smem[warp] = v2;
    __syncthreads();
    if (warp == 0) {
      float sum = (lane < 8) ? smem[lane] : 0.0f;
      for (int off = 4; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
      if (lane == 0) smem[0] = rsqrtf(sum / 256.0f + eps);
    }
    __syncthreads();
    svec[d] = qv * smem[0] * (1.0f + __bfloat162float(q_norm_w[d]));
    __syncthreads();

    float res = svec[d];
    if (d < 64) {
      int j = d & 31;
      float freq = static_cast<float>(pos) * powf(10000000.0f, -2.0f * j / 64.0f);
      float c = cosf(freq), s = sinf(freq);
      if (d < 32) res = svec[j] * c - svec[j + 32] * s;
      else res = svec[j + 32] * c + svec[j] * s;
    }
    q_out[(static_cast<size_t>(seq_tok) * 8 + h_idx) * 256 + d] = __float2bfloat16(res);
  } else {
    // KV head kvh = h_idx - 8 in {0, 1}; kv_in is [seq_tok, kv_stride] = [K(512), V(512)]
    int kvh = h_idx - 8;
    const bf16* k_src = kv_in + static_cast<size_t>(seq_tok) * kv_stride + kvh * 256;
    const bf16* v_src = kv_in + static_cast<size_t>(seq_tok) * kv_stride + 512 + kvh * 256;
    float kv = __bfloat162float(k_src[d]);

    float v2 = kv * kv;
    int lane = d & 31, warp = d >> 5;
    for (int off = 16; off > 0; off >>= 1) v2 += __shfl_down_sync(0xffffffff, v2, off);
    if (lane == 0) smem[warp] = v2;
    __syncthreads();
    if (warp == 0) {
      float sum = (lane < 8) ? smem[lane] : 0.0f;
      for (int off = 4; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
      if (lane == 0) smem[0] = rsqrtf(sum / 256.0f + eps);
    }
    __syncthreads();
    svec[d] = kv * smem[0] * (1.0f + __bfloat162float(k_norm_w[d]));
    __syncthreads();

    float res = svec[d];
    if (d < 64) {
      int j = d & 31;
      float freq = static_cast<float>(pos) * powf(10000000.0f, -2.0f * j / 64.0f);
      float c = cosf(freq), s = sinf(freq);
      if (d < 32) res = svec[j] * c - svec[j + 32] * s;
      else res = svec[j + 32] * c + svec[j] * s;
    }
    size_t dst_off;
    if (page_tables != nullptr) {
      int phys_page = page_tables[slot * max_pages_per_seq + (pos >> 6)];
      dst_off = ((static_cast<size_t>(phys_page) * 64 + (pos & 63)) * 2 + kvh) * 256 + d;
    } else {
      dst_off = ((static_cast<size_t>(slot) * max_ctx + pos) * 2 + kvh) * 256 + d;
    }
    k_cache[dst_off] = __float2bfloat16(res);
    v_cache[dst_off] = v_src[d];
  }
}

// Causal GQA Attention (8 Q / 2 KV, head_dim=256) + fused output sigmoid gate!
// Grid: B * T * 8 blocks; blockDim = 256 (1 thread per head_dim). Online softmax in FP32.
__global__ void k_attn_gqa_gated(const bf16* q_in, const bf16* gate_in, const bf16* k_cache,
                                 const bf16* v_cache, const int* slots, const int* positions,
                                 bf16* out, int B, int T, int max_ctx) {
  int blk = blockIdx.x;
  int seq_tok = blk / 8;
  int qh = blk % 8;
  int kvh = qh / 4;  // 8 Q heads / 2 KV heads = 4x GQA
  int b = seq_tok / T;
  int t = seq_tok % T;
  int d = threadIdx.x;  // 0..255
  int slot = slots[b];
  int seq_len = positions[b] + t + 1;

  const float scale = rsqrtf(256.0f);
  float qv = __bfloat162float(q_in[(static_cast<size_t>(seq_tok) * 8 + qh) * 256 + d]) * scale;
  float gv = __bfloat162float(gate_in[(static_cast<size_t>(seq_tok) * 8 + qh) * 256 + d]);

  __shared__ float smem[8];
  float m_max = -1e30f;
  float l_sum = 0.0f;
  float acc = 0.0f;
  int lane = d & 31, warp = d >> 5;

  const bf16* k_base = k_cache + (static_cast<size_t>(slot) * max_ctx) * 512 + kvh * 256;
  const bf16* v_base = v_cache + (static_cast<size_t>(slot) * max_ctx) * 512 + kvh * 256;

  for (int p = 0; p < seq_len; ++p) {
    float kv = __bfloat162float(k_base[static_cast<size_t>(p) * 512 + d]);
    float dot = qv * kv;
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
    if (lane == 0) smem[warp] = dot;
    __syncthreads();
    if (warp == 0) {
      float sum = (lane < 8) ? smem[lane] : 0.0f;
      for (int off = 4; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
      if (lane == 0) smem[0] = sum;
    }
    __syncthreads();
    float score = smem[0];
    float new_max = fmaxf(m_max, score);
    float alpha = expf(m_max - new_max);
    float prob = expf(score - new_max);
    float vv = __bfloat162float(v_base[static_cast<size_t>(p) * 512 + d]);
    acc = acc * alpha + prob * vv;
    l_sum = l_sum * alpha + prob;
    m_max = new_max;
  }

  float o = (acc / fmaxf(l_sum, 1e-20f)) * (1.0f / (1.0f + expf(-gv)));
  out[(static_cast<size_t>(seq_tok) * 8 + qh) * 256 + d] = __float2bfloat16(o);
}

// OPTIMIZED Attention (Round 2): 1-warp (32 threads x 8 bf16 = 256 dims via uint4), ZERO __syncthreads()!
// Prefill / single-split direct path: Grid = B * T * 8 blocks, Block = 32 threads.
__global__ void k_attn_gqa_warp_direct(const bf16* q_in, const bf16* gate_in, const bf16* k_cache,
                                       const bf16* v_cache, const int* slots, const int* positions,
                                       bf16* out, int B, int T, int max_ctx) {
  const int blk = blockIdx.x;
  const int seq_tok = blk / 8;
  const int qh = blk % 8;
  const int kvh = qh / 4;
  const int b = seq_tok / T;
  const int t = seq_tok % T;
  const int lane = threadIdx.x;  // 0..31 -> 8 dims [lane*8 .. lane*8+7]
  const int slot = slots[b];
  const int seq_len = positions[b] + t + 1;

  const float scale = rsqrtf(256.0f);
  const size_t q_off = (static_cast<size_t>(seq_tok) * 8 + qh) * 256;
  const uint4 q_raw = reinterpret_cast<const uint4*>(q_in + q_off)[lane];
  const bf16* qb = reinterpret_cast<const bf16*>(&q_raw);
  float qv[8], acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    qv[i] = __bfloat162float(qb[i]) * scale;
    acc[i] = 0.0f;
  }

  float m_max = -1e30f;
  float l_sum = 0.0f;
  const bf16* k_base = k_cache + (static_cast<size_t>(slot) * max_ctx) * 512 + kvh * 256;
  const bf16* v_base = v_cache + (static_cast<size_t>(slot) * max_ctx) * 512 + kvh * 256;

  for (int p = 0; p < seq_len; ++p) {
    const uint4 k_raw = reinterpret_cast<const uint4*>(k_base + static_cast<size_t>(p) * 512)[lane];
    const bf16* kb = reinterpret_cast<const bf16*>(&k_raw);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) dot += qv[i] * __bfloat162float(kb[i]);
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);

    float new_max = fmaxf(m_max, dot);
    float alpha = expf(m_max - new_max);
    float prob = expf(dot - new_max);
    const uint4 v_raw = reinterpret_cast<const uint4*>(v_base + static_cast<size_t>(p) * 512)[lane];
    const bf16* vb = reinterpret_cast<const bf16*>(&v_raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = acc[i] * alpha + prob * __bfloat162float(vb[i]);
    l_sum = l_sum * alpha + prob;
    m_max = new_max;
  }

  const uint4 g_raw = reinterpret_cast<const uint4*>(gate_in + q_off)[lane];
  const bf16* gb = reinterpret_cast<const bf16*>(&g_raw);
  const float inv_l = 1.0f / fmaxf(l_sum, 1e-20f);
  uint4 o_raw;
  bf16* ob = reinterpret_cast<bf16*>(&o_raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float gv = __bfloat162float(gb[i]);
    ob[i] = __float2bfloat16((acc[i] * inv_l) * (1.0f / (1.0f + expf(-gv))));
  }
  reinterpret_cast<uint4*>(out + q_off)[lane] = o_raw;
}

// Split-KV Flash-Decoding Stage 1 (T == 1): Grid = B * 8 * num_splits blocks, Block = 32 threads.
__global__ void k_attn_gqa_splitkv_s1(const bf16* q_in, const bf16* k_cache, const bf16* v_cache,
                                      const int* slots, const int* positions, float* partial_o,
                                      float* partial_ml, int B, int num_splits, int max_ctx) {
  const int blk = blockIdx.x;
  const int s = blk % num_splits;
  const int bq = blk / num_splits;
  const int b = bq / 8;
  const int qh = bq % 8;
  const int kvh = qh / 4;
  const int lane = threadIdx.x;  // 0..31
  const int slot = slots[b];
  const int seq_len = positions[b] + 1;

  const int chunk = (seq_len + num_splits - 1) / num_splits;
  const int p_start = s * chunk;
  const int p_end = min(seq_len, p_start + chunk);

  if (p_start >= p_end) {
    if (lane == 0) {
      partial_ml[blk * 2 + 0] = -1e30f;
      partial_ml[blk * 2 + 1] = 0.0f;
    }
    return;
  }

  const float scale = rsqrtf(256.0f);
  const size_t q_off = (static_cast<size_t>(b) * 8 + qh) * 256;
  const uint4 q_raw = reinterpret_cast<const uint4*>(q_in + q_off)[lane];
  const bf16* qb = reinterpret_cast<const bf16*>(&q_raw);
  float qv[8], acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    qv[i] = __bfloat162float(qb[i]) * scale;
    acc[i] = 0.0f;
  }

  float m_max = -1e30f;
  float l_sum = 0.0f;
  const bf16* k_base = k_cache + (static_cast<size_t>(slot) * max_ctx) * 512 + kvh * 256;
  const bf16* v_base = v_cache + (static_cast<size_t>(slot) * max_ctx) * 512 + kvh * 256;

  for (int p = p_start; p < p_end; ++p) {
    const uint4 k_raw = reinterpret_cast<const uint4*>(k_base + static_cast<size_t>(p) * 512)[lane];
    const bf16* kb = reinterpret_cast<const bf16*>(&k_raw);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) dot += qv[i] * __bfloat162float(kb[i]);
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);

    float new_max = fmaxf(m_max, dot);
    float alpha = expf(m_max - new_max);
    float prob = expf(dot - new_max);
    const uint4 v_raw = reinterpret_cast<const uint4*>(v_base + static_cast<size_t>(p) * 512)[lane];
    const bf16* vb = reinterpret_cast<const bf16*>(&v_raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = acc[i] * alpha + prob * __bfloat162float(vb[i]);
    l_sum = l_sum * alpha + prob;
    m_max = new_max;
  }

  float4* dst = reinterpret_cast<float4*>(partial_o + static_cast<size_t>(blk) * 256);
  dst[lane * 2 + 0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  dst[lane * 2 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
  if (lane == 0) {
    partial_ml[blk * 2 + 0] = m_max;
    partial_ml[blk * 2 + 1] = l_sum;
  }
}

// Split-KV Flash-Decoding Stage 2: Merge splits + fused output sigmoid gate! Grid = B * 8, Block = 32.
__global__ void k_attn_gqa_splitkv_s2(const float* partial_o, const float* partial_ml,
                                      const bf16* gate_in, bf16* out, int B, int num_splits) {
  const int bq = blockIdx.x;
  const int lane = threadIdx.x;  // 0..31
  const int base_blk = bq * num_splits;

  float M = -1e30f;
  for (int s = 0; s < num_splits; ++s) {
    float l = partial_ml[(base_blk + s) * 2 + 1];
    if (l > 0.0f) M = fmaxf(M, partial_ml[(base_blk + s) * 2 + 0]);
  }

  float L = 0.0f;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int s = 0; s < num_splits; ++s) {
    int blk = base_blk + s;
    float l = partial_ml[blk * 2 + 1];
    if (l <= 0.0f) continue;
    float w = expf(partial_ml[blk * 2 + 0] - M);
    L += w * l;
    const float4* src = reinterpret_cast<const float4*>(partial_o + static_cast<size_t>(blk) * 256);
    float4 a0 = src[lane * 2 + 0];
    float4 a1 = src[lane * 2 + 1];
    acc[0] += w * a0.x; acc[1] += w * a0.y; acc[2] += w * a0.z; acc[3] += w * a0.w;
    acc[4] += w * a1.x; acc[5] += w * a1.y; acc[6] += w * a1.z; acc[7] += w * a1.w;
  }

  const size_t q_off = static_cast<size_t>(bq) * 256;
  const uint4 g_raw = reinterpret_cast<const uint4*>(gate_in + q_off)[lane];
  const bf16* gb = reinterpret_cast<const bf16*>(&g_raw);
  const float inv_l = 1.0f / fmaxf(L, 1e-20f);
  uint4 o_raw;
  bf16* ob = reinterpret_cast<bf16*>(&o_raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float gv = __bfloat162float(gb[i]);
    ob[i] = __float2bfloat16((acc[i] * inv_l) * (1.0f / (1.0f + expf(-gv))));
  }
  reinterpret_cast<uint4*>(out + q_off)[lane] = o_raw;
}

// ============================================================================
// Tensor Core Grouped-GQA Prefill Attention (for T >= 64, B == 1, start_pos == 0):
// Packs Q [T, 8, 256] -> [2, 4*T, 256], K/V -> [2, T, 256], runs Q@K^T & P@V on cuBLAS Tensor Cores!
// ============================================================================
__global__ void k_attn_pack_qkv_prefill(const bf16* q_in, const bf16* k_cache, const bf16* v_cache,
                                        int slot, int T, int max_ctx,
                                        bf16* q_grp, bf16* k_grp, bf16* v_grp) {
  // Grid: T * 10 blocks, Block: 32 threads (1 warp = 256 bf16 via uint4).
  const int blk = blockIdx.x;
  const int t = blk / 10;
  const int h_idx = blk % 10;
  const int lane = threadIdx.x;
  if (h_idx < 8) {
    const int kvh = h_idx >> 2;
    const int g = h_idx & 3;
    const size_t src = (static_cast<size_t>(t) * 8 + h_idx) * 256;
    const size_t dst = ((static_cast<size_t>(kvh) * 4 + g) * T + t) * 256;
    reinterpret_cast<uint4*>(q_grp + dst)[lane] = reinterpret_cast<const uint4*>(q_in + src)[lane];
  } else {
    const int kvh = h_idx - 8;
    const size_t src = ((static_cast<size_t>(slot) * max_ctx + t) * 2 + kvh) * 256;
    const size_t dst = (static_cast<size_t>(kvh) * T + t) * 256;
    reinterpret_cast<uint4*>(k_grp + dst)[lane] = reinterpret_cast<const uint4*>(k_cache + src)[lane];
    reinterpret_cast<uint4*>(v_grp + dst)[lane] = reinterpret_cast<const uint4*>(v_cache + src)[lane];
  }
}

// Causal softmax over scores [8, T, T] (FP32) -> probs [8, T, T] (BF16), scaled by rsqrt(256).
// Grid: 8 * T blocks, Block: 128 threads (4 warps).
__global__ void k_attn_causal_softmax_prefill(const float* scores, bf16* probs, int T) {
  const int row_idx = blockIdx.x;  // 0 .. 8*T-1
  const int t = row_idx % T;       // query position -> valid keys j in [0..t]
  const int tid = threadIdx.x;
  const float scale = rsqrtf(256.0f);
  const float* src = scores + static_cast<size_t>(row_idx) * T;
  bf16* dst = probs + static_cast<size_t>(row_idx) * T;

  float mx = -1e30f;
  for (int j = tid; j <= t; j += blockDim.x) {
    mx = fmaxf(mx, src[j] * scale);
  }
  __shared__ float smem[4];
  int lane = tid & 31, warp = tid >> 5;
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
  if (lane == 0) smem[warp] = mx;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 4) ? smem[lane] : -1e30f;
    for (int off = 2; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  mx = smem[0];

  float sum = 0.0f;
  for (int j = tid; j <= t; j += blockDim.x) {
    sum += expf(src[j] * scale - mx);
  }
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
  if (lane == 0) smem[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 4) ? smem[lane] : 0.0f;
    for (int off = 2; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    if (lane == 0) smem[0] = 1.0f / fmaxf(v, 1e-20f);
  }
  __syncthreads();
  float inv_sum = smem[0];

  for (int j = tid; j < T; j += blockDim.x) {
    float p = (j <= t) ? (expf(src[j] * scale - mx) * inv_sum) : 0.0f;
    dst[j] = __float2bfloat16(p);
  }
}

// Unpack O_grp [2, 4, T, 256] -> out [T, 8, 256] fused with * sigmoid(gate)!
// Grid: T * 8 blocks, Block: 32 threads (uint4).
__global__ void k_attn_unpack_gated_prefill(const bf16* o_grp, const bf16* gate_in, bf16* out, int T) {
  const int blk = blockIdx.x;
  const int t = blk / 8;
  const int qh = blk % 8;
  const int kvh = qh >> 2;
  const int g = qh & 3;
  const int lane = threadIdx.x;

  const size_t src = ((static_cast<size_t>(kvh) * 4 + g) * T + t) * 256;
  const size_t dst = (static_cast<size_t>(t) * 8 + qh) * 256;
  uint4 o_raw = reinterpret_cast<const uint4*>(o_grp + src)[lane];
  uint4 g_raw = reinterpret_cast<const uint4*>(gate_in + dst)[lane];
  const bf16* ob = reinterpret_cast<const bf16*>(&o_raw);
  const bf16* gb = reinterpret_cast<const bf16*>(&g_raw);
  uint4 y_raw;
  bf16* yb = reinterpret_cast<bf16*>(&y_raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float ov = __bfloat162float(ob[i]);
    float gv = __bfloat162float(gb[i]);
    yb[i] = __float2bfloat16(ov * (1.0f / (1.0f + expf(-gv))));
  }
  reinterpret_cast<uint4*>(out + dst)[lane] = y_raw;
}

// ============================================================================
// AgentX Long-Context Paged Attention Kernels (page_size = 64, ctx <= 32768):
// 1. 4x-GQA-Fused Paged Split-KV Flash-Decoding: 4 Q-head warps share 1x K/V HBM read via 4 KB SMEM!
// 2. Paged Tiled Tensor Core Grouped-GQA Prefill (tile_kv = 512, any start_pos >= 0, exact FP32 online softmax)
// ============================================================================

// Stage 1: Grid = B * 2 (KV heads) * num_splits blocks, Block = 128 threads (4 warps = 4 Q heads per KV head!).
// Outputs directly into partial_o[(b*8 + qh)*num_splits + s] so k_attn_gqa_splitkv_s2 merges with zero changes!
__global__ void k_attn_paged_gqa4_splitkv_s1(const bf16* q_in, const bf16* k_pool, const bf16* v_pool,
                                             const int* slots, const int* positions,
                                             const int32_t* page_tables, int max_pages_per_seq,
                                             float* partial_o, float* partial_ml, int B, int num_splits) {
  const int blk = blockIdx.x;
  const int s = blk % num_splits;
  const int bk = blk / num_splits;
  const int b = bk >> 1;
  const int kvh = bk & 1;
  const int w = threadIdx.x >> 5;     // 0..3 -> Q head within group
  const int lane = threadIdx.x & 31;  // 0..31 -> 8 dims [lane*8 .. lane*8+7]
  const int qh = kvh * 4 + w;
  const int slot = slots[b];
  const int seq_len = positions[b] + 1;
  const int out_blk = (b * 8 + qh) * num_splits + s;

  const int chunk = (seq_len + num_splits - 1) / num_splits;
  const int p_start = s * chunk;
  const int p_end = min(seq_len, p_start + chunk);

  if (p_start >= p_end) {
    if (lane == 0) {
      partial_ml[out_blk * 2 + 0] = -1e30f;
      partial_ml[out_blk * 2 + 1] = 0.0f;
    }
    return;
  }

  const float scale = rsqrtf(256.0f);
  const size_t q_off = (static_cast<size_t>(b) * 8 + qh) * 256;
  const uint4 q_raw = reinterpret_cast<const uint4*>(q_in + q_off)[lane];
  const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
  float2 qf0 = __bfloat1622float2(q2[0]);
  float2 qf1 = __bfloat1622float2(q2[1]);
  float2 qf2 = __bfloat1622float2(q2[2]);
  float2 qf3 = __bfloat1622float2(q2[3]);
  qf0.x *= scale; qf0.y *= scale;
  qf1.x *= scale; qf1.y *= scale;
  qf2.x *= scale; qf2.y *= scale;
  qf3.x *= scale; qf3.y *= scale;

  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  __shared__ uint4 sk_buf[8][32];
  __shared__ uint4 sv_buf[8][32];
  const int32_t* pt = page_tables + static_cast<size_t>(slot) * max_pages_per_seq;

  for (int p0 = p_start; p0 < p_end; p0 += 8) {
    const int cnt = min(8, p_end - p0);
    // All 4 warps collaboratively load up to 8 K + 8 V tokens ONCE from GDDR6 into 8 KB SMEM (2x MLP, 2x fewer barriers!)
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int idx = step * 4 + w;
      if (idx < cnt) {
        const int p = p0 + idx;
        const int phys = __ldg(pt + (p >> 6));
        const size_t kv_off = ((static_cast<size_t>(phys) * 64 + (p & 63)) * 2 + kvh) * 256;
        sk_buf[idx][lane] = __ldg(reinterpret_cast<const uint4*>(k_pool + kv_off) + lane);
        sv_buf[idx][lane] = __ldg(reinterpret_cast<const uint4*>(v_pool + kv_off) + lane);
      }
    }
    __syncthreads();

    for (int j = 0; j < cnt; ++j) {
      uint4 k_raw = sk_buf[j][lane];
      const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&k_raw);
      float2 kf0 = __bfloat1622float2(k2[0]);
      float2 kf1 = __bfloat1622float2(k2[1]);
      float2 kf2 = __bfloat1622float2(k2[2]);
      float2 kf3 = __bfloat1622float2(k2[3]);
      float dot = fmaf(qf0.x, kf0.x, fmaf(qf0.y, kf0.y,
                  fmaf(qf1.x, kf1.x, fmaf(qf1.y, kf1.y,
                  fmaf(qf2.x, kf2.x, fmaf(qf2.y, kf2.y,
                  fmaf(qf3.x, kf3.x, qf3.y * kf3.y)))))));
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);

      float new_max = fmaxf(m_max, dot);
      float alpha = expf(m_max - new_max);
      float prob = expf(dot - new_max);

      uint4 v_raw = sv_buf[j][lane];
      const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v_raw);
      float2 vf0 = __bfloat1622float2(v2[0]);
      float2 vf1 = __bfloat1622float2(v2[1]);
      float2 vf2 = __bfloat1622float2(v2[2]);
      float2 vf3 = __bfloat1622float2(v2[3]);
      acc[0] = fmaf(acc[0], alpha, prob * vf0.x);
      acc[1] = fmaf(acc[1], alpha, prob * vf0.y);
      acc[2] = fmaf(acc[2], alpha, prob * vf1.x);
      acc[3] = fmaf(acc[3], alpha, prob * vf1.y);
      acc[4] = fmaf(acc[4], alpha, prob * vf2.x);
      acc[5] = fmaf(acc[5], alpha, prob * vf2.y);
      acc[6] = fmaf(acc[6], alpha, prob * vf3.x);
      acc[7] = fmaf(acc[7], alpha, prob * vf3.y);
      l_sum = fmaf(l_sum, alpha, prob);
      m_max = new_max;
    }
    __syncthreads();
  }

  float4* dst = reinterpret_cast<float4*>(partial_o + static_cast<size_t>(out_blk) * 256);
  dst[lane * 2 + 0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  dst[lane * 2 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
  if (lane == 0) {
    partial_ml[out_blk * 2 + 0] = m_max;
    partial_ml[out_blk * 2 + 1] = l_sum;
  }
}

// Paged Tiled Tensor Core Prefill Helpers (tile_kv = 512 -> 2x fewer GEMM/rescale passes & higher Tensor Core eff!)
constexpr int kAttnKvTile = 512;
constexpr int kMaxDecodeSplits = 32;

__global__ void k_attn_pack_q_init(const bf16* q_in, bf16* q_grp, float* m_acc, float* l_acc,
                                   float* o_acc, int T) {
  // Grid: 8 * T blocks, Block: 32 threads (1 warp = 256 dims)
  const int blk = blockIdx.x;
  const int t = blk / 8;
  const int qh = blk % 8;
  const int kvh = qh >> 2;
  const int g = qh & 3;
  const int lane = threadIdx.x;
  const int row_idx = (kvh * 4 + g) * T + t;

  const size_t src = (static_cast<size_t>(t) * 8 + qh) * 256;
  const size_t dst = static_cast<size_t>(row_idx) * 256;
  reinterpret_cast<uint4*>(q_grp + dst)[lane] = reinterpret_cast<const uint4*>(q_in + src)[lane];
  float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4* o4 = reinterpret_cast<float4*>(o_acc + dst);
  o4[lane * 2 + 0] = z;
  o4[lane * 2 + 1] = z;
  if (lane == 0) {
    m_acc[row_idx] = -1e30f;
    l_acc[row_idx] = 0.0f;
  }
}

__global__ void k_attn_gather_kv_tile(const bf16* k_pool, const bf16* v_pool,
                                      const int32_t* page_tables, int slot, int max_pages_per_seq,
                                      int kv0, int tile_len, bf16* k_tile, bf16* v_tile) {
  // Grid: tile_len * 2 blocks, Block: 32 threads
  const int blk = blockIdx.x;
  const int j = blk >> 1;
  const int kvh = blk & 1;
  const int lane = threadIdx.x;
  const int pos = kv0 + j;
  const int phys = page_tables[slot * max_pages_per_seq + (pos >> 6)];
  const size_t src = ((static_cast<size_t>(phys) * 64 + (pos & 63)) * 2 + kvh) * 256;
  const size_t dst = (static_cast<size_t>(kvh) * tile_len + j) * 256;
  reinterpret_cast<uint4*>(k_tile + dst)[lane] = reinterpret_cast<const uint4*>(k_pool + src)[lane];
  reinterpret_cast<uint4*>(v_tile + dst)[lane] = reinterpret_cast<const uint4*>(v_pool + src)[lane];
}

// 1-warp (32 threads) zero-__syncthreads() online softmax + fused O_acc rescaling!
// Grid: 8 * T blocks, Block: 32 threads. Eliminates separate k_attn_rescale_o_tile launch & all block barriers!
__global__ void k_attn_tile_online_softmax_fused(const float* scores, bf16* probs,
                                                 float* m_acc, float* l_acc, float* o_acc,
                                                 int T, int start_pos, int kv0, int tile_len) {
  const int row_idx = blockIdx.x;
  const int t = row_idx % T;
  const int max_pos = start_pos + t;
  const int lane = threadIdx.x;  // 0..31
  const float scale = rsqrtf(256.0f);
  const float* src = scores + static_cast<size_t>(row_idx) * tile_len;
  bf16* dst = probs + static_cast<size_t>(row_idx) * tile_len;

  const int valid_end = min(tile_len, max(0, max_pos - kv0 + 1));
  if (valid_end <= 0) {
    for (int j = lane; j < tile_len; j += 32) dst[j] = __float2bfloat16(0.0f);
    return;
  }

  // Fast vectorized float4 max when full tile is valid (common case for 95%+ of prefix tiles!)
  float mx = -1e30f;
  if (valid_end == tile_len && (tile_len & 3) == 0) {
    const float4* src4 = reinterpret_cast<const float4*>(src);
    const int n4 = tile_len >> 2;
    for (int j = lane; j < n4; j += 32) {
      float4 v = src4[j];
      mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)) * scale);
    }
  } else {
    for (int j = lane; j < valid_end; j += 32) {
      mx = fmaxf(mx, src[j] * scale);
    }
  }
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));

  const float m_old = m_acc[row_idx];
  const float m_new = fmaxf(m_old, mx);
  const float alpha = expf(m_old - m_new);

  float sum = 0.0f;
  if (valid_end == tile_len && (tile_len & 3) == 0) {
    const float4* src4 = reinterpret_cast<const float4*>(src);
    uint2* dst4 = reinterpret_cast<uint2*>(dst);
    const int n4 = tile_len >> 2;
    for (int j = lane; j < n4; j += 32) {
      float4 v = src4[j];
      float p0 = expf(v.x * scale - m_new);
      float p1 = expf(v.y * scale - m_new);
      float p2 = expf(v.z * scale - m_new);
      float p3 = expf(v.w * scale - m_new);
      sum += p0 + p1 + p2 + p3;
      uint2 out4;
      bf16* ob = reinterpret_cast<bf16*>(&out4);
      ob[0] = __float2bfloat16(p0);
      ob[1] = __float2bfloat16(p1);
      ob[2] = __float2bfloat16(p2);
      ob[3] = __float2bfloat16(p3);
      dst4[j] = out4;
    }
  } else {
    for (int j = lane; j < tile_len; j += 32) {
      float p = (j < valid_end) ? expf(src[j] * scale - m_new) : 0.0f;
      dst[j] = __float2bfloat16(p);
      sum += p;
    }
  }
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);

  if (lane == 0) {
    m_acc[row_idx] = m_new;
    l_acc[row_idx] = l_acc[row_idx] * alpha + sum;
  }
  // Fused O_acc rescaling right inside the same warp (zero extra kernel launch!)
  if (kv0 > 0 && alpha != 1.0f) {
    float4* o4 = reinterpret_cast<float4*>(o_acc + static_cast<size_t>(row_idx) * 256);
    float4 a0 = o4[lane * 2 + 0];
    float4 a1 = o4[lane * 2 + 1];
    o4[lane * 2 + 0] = make_float4(a0.x * alpha, a0.y * alpha, a0.z * alpha, a0.w * alpha);
    o4[lane * 2 + 1] = make_float4(a1.x * alpha, a1.y * alpha, a1.z * alpha, a1.w * alpha);
  }
}

__global__ void k_attn_finalize_gated_prefill(const float* o_acc, const float* l_acc,
                                              const bf16* gate_in, bf16* out, int T) {
  // Grid: T * 8 blocks, Block: 32 threads
  const int blk = blockIdx.x;
  const int t = blk / 8;
  const int qh = blk % 8;
  const int kvh = qh >> 2;
  const int g = qh & 3;
  const int lane = threadIdx.x;
  const int row_idx = (kvh * 4 + g) * T + t;

  const float inv_l = 1.0f / fmaxf(l_acc[row_idx], 1e-20f);
  const float4* o4 = reinterpret_cast<const float4*>(o_acc + static_cast<size_t>(row_idx) * 256);
  float4 a0 = o4[lane * 2 + 0];
  float4 a1 = o4[lane * 2 + 1];
  const float of[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};

  const size_t dst = (static_cast<size_t>(t) * 8 + qh) * 256;
  uint4 g_raw = reinterpret_cast<const uint4*>(gate_in + dst)[lane];
  const bf16* gb = reinterpret_cast<const bf16*>(&g_raw);
  uint4 y_raw;
  bf16* yb = reinterpret_cast<bf16*>(&y_raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float gv = __bfloat162float(gb[i]);
    yb[i] = __float2bfloat16((of[i] * inv_l) * (1.0f / (1.0f + expf(-gv))));
  }
  reinterpret_cast<uint4*>(out + dst)[lane] = y_raw;
}

// OPTIMIZED weight-reuse multi-row BF16x8 GEMV for small-batch decode (B_ROWS in {1, 2, 4}, K % 256 == 0):
// 1 warp per output row, 4 warps = 128 threads = 4 rows/block; loads W ONCE via 128-bit uint4 and reuses across B_ROWS!
template <int B_ROWS>
__global__ void k_gemv_bf16_vec8(const bf16* x, const bf16* w, bf16* y, int N, int K) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (row >= N) return;

  const int K8 = K >> 3;
  const uint4* w8 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * K);
  float acc[B_ROWS];
#pragma unroll
  for (int b = 0; b < B_ROWS; ++b) acc[b] = 0.0f;

  for (int i = lane; i < K8; i += 32) {
    uint4 wv = w8[i];
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 wf0 = __bfloat1622float2(w2[0]);
    float2 wf1 = __bfloat1622float2(w2[1]);
    float2 wf2 = __bfloat1622float2(w2[2]);
    float2 wf3 = __bfloat1622float2(w2[3]);
#pragma unroll
    for (int b = 0; b < B_ROWS; ++b) {
      const uint4* x8 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(b) * K);
      uint4 xv = x8[i];
      const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
      float2 xf0 = __bfloat1622float2(x2[0]);
      float2 xf1 = __bfloat1622float2(x2[1]);
      float2 xf2 = __bfloat1622float2(x2[2]);
      float2 xf3 = __bfloat1622float2(x2[3]);
      acc[b] = fmaf(xf0.x, wf0.x, acc[b]);
      acc[b] = fmaf(xf0.y, wf0.y, acc[b]);
      acc[b] = fmaf(xf1.x, wf1.x, acc[b]);
      acc[b] = fmaf(xf1.y, wf1.y, acc[b]);
      acc[b] = fmaf(xf2.x, wf2.x, acc[b]);
      acc[b] = fmaf(xf2.y, wf2.y, acc[b]);
      acc[b] = fmaf(xf3.x, wf3.x, acc[b]);
      acc[b] = fmaf(xf3.y, wf3.y, acc[b]);
    }
  }
#pragma unroll
  for (int b = 0; b < B_ROWS; ++b) {
    for (int off = 16; off > 0; off >>= 1) acc[b] += __shfl_down_sync(0xffffffff, acc[b], off);
    if (lane == 0) y[static_cast<size_t>(b) * N + row] = __float2bfloat16(acc[b]);
  }
}

// Device argmax over logits [B, V] -> out_ids [B]
__global__ void k_argmax(const bf16* logits, int32_t* out_ids, int B, int V) {
  int b = blockIdx.x;
  if (b >= B) return;
  const bf16* row = logits + static_cast<size_t>(b) * V;
  float best_v = -1e30f;
  int best_i = 0;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    float v = __bfloat162float(row[i]);
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  __shared__ float sv[32];
  __shared__ int si[32];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffff, best_v, off);
    int oi = __shfl_down_sync(0xffffffff, best_i, off);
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
    float v = (lane < (blockDim.x >> 5)) ? sv[lane] : -1e30f;
    int idx = (lane < (blockDim.x >> 5)) ? si[lane] : 0;
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffff, v, off);
      int oi = __shfl_down_sync(0xffffffff, idx, off);
      if (ov > v) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0) out_ids[b] = idx;
  }
}

// OPTIMIZED 2-stage multi-block uint4 argmax over logits [B, V] (V divisible by 8).
constexpr int kArgmaxBlocks = 64;

__global__ void k_argmax_s1(const bf16* logits, float* block_vals, int32_t* block_idxs, int B, int V) {
  const int b = blockIdx.x / kArgmaxBlocks;
  const int blk = blockIdx.x % kArgmaxBlocks;
  if (b >= B) return;
  const int V8 = V / 8;
  const uint4* row8 = reinterpret_cast<const uint4*>(logits + static_cast<size_t>(b) * V);

  float best_v = -1e30f;
  int best_i = 0;
  for (int i = blk * blockDim.x + threadIdx.x; i < V8; i += kArgmaxBlocks * blockDim.x) {
    uint4 raw = row8[i];
    const bf16* bv = reinterpret_cast<const bf16*>(&raw);
    int base = i * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float v = __bfloat162float(bv[k]);
      if (v > best_v) {
        best_v = v;
        best_i = base + k;
      }
    }
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffff, best_v, off);
    int oi = __shfl_down_sync(0xffffffff, best_i, off);
    if (ov > best_v) { best_v = ov; best_i = oi; }
  }
  if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? sv[lane] : -1e30f;
    int idx = (lane < 8) ? si[lane] : 0;
    for (int off = 4; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffff, v, off);
      int oi = __shfl_down_sync(0xffffffff, idx, off);
      if (ov > v) { v = ov; idx = oi; }
    }
    if (lane == 0) {
      block_vals[b * kArgmaxBlocks + blk] = v;
      block_idxs[b * kArgmaxBlocks + blk] = idx;
    }
  }
}

__global__ void k_argmax_s2(const float* block_vals, const int32_t* block_idxs, int32_t* out_ids, int B) {
  int b = blockIdx.x;
  if (b >= B) return;
  int tid = threadIdx.x;  // 0..63
  float v = block_vals[b * kArgmaxBlocks + tid];
  int idx = block_idxs[b * kArgmaxBlocks + tid];
  __shared__ float sv[2];
  __shared__ int si[2];
  int lane = tid & 31, warp = tid >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffff, v, off);
    int oi = __shfl_down_sync(0xffffffff, idx, off);
    if (ov > v) { v = ov; idx = oi; }
  }
  if (lane == 0) { sv[warp] = v; si[warp] = idx; }
  __syncthreads();
  if (tid == 0) {
    out_ids[b] = (sv[1] > sv[0]) ? si[1] : si[0];
  }
}

Status upload_tensor(const SafetensorsFile& sf, const std::string& name, CudaBuffer& dst) {
  const auto* ti = sf.info(name);
  if (!ti) return Status::Error(ErrorCode::IoError, "missing tensor: " + name);
  auto b = CudaBuffer::alloc(ti->byte_size);
  if (!b.ok()) return b.status();
  if (auto s = b.value().copy_from_host(sf.data_ptr(name), ti->byte_size); !s.ok()) return s;
  dst = std::move(b.value());
  return Status::Ok();
}

Status upload_concat2(const SafetensorsFile& sf, const std::string& n1, const std::string& n2,
                      CudaBuffer& dst) {
  const auto* t1 = sf.info(n1);
  const auto* t2 = sf.info(n2);
  if (!t1 || !t2) return Status::Error(ErrorCode::IoError, "missing concat tensors: " + n1 + ", " + n2);
  auto b = CudaBuffer::alloc(t1->byte_size + t2->byte_size);
  if (!b.ok()) return b.status();
  if (cudaMemcpy(b.value().ptr, sf.data_ptr(n1), t1->byte_size, cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(static_cast<uint8_t*>(b.value().ptr) + t1->byte_size, sf.data_ptr(n2), t2->byte_size,
                 cudaMemcpyHostToDevice) != cudaSuccess) {
    return Status::Error(ErrorCode::IoError, "cudaMemcpy concat failed");
  }
  dst = std::move(b.value());
  return Status::Ok();
}

Status upload_concat_vec(const SafetensorsFile& sf, const std::vector<std::string>& names,
                         CudaBuffer& dst, std::vector<size_t>* offsets = nullptr) {
  size_t total = 0;
  std::vector<size_t> sizes;
  sizes.reserve(names.size());
  for (const auto& n : names) {
    const auto* ti = sf.info(n);
    if (!ti) return Status::Error(ErrorCode::IoError, "missing concat tensor: " + n);
    if (offsets) offsets->push_back(total);
    total += ti->byte_size;
    sizes.push_back(ti->byte_size);
  }
  auto b = CudaBuffer::alloc(total);
  if (!b.ok()) return b.status();
  size_t cur = 0;
  for (size_t i = 0; i < names.size(); ++i) {
    if (cudaMemcpy(static_cast<uint8_t*>(b.value().ptr) + cur, sf.data_ptr(names[i]),
                   sizes[i], cudaMemcpyHostToDevice) != cudaSuccess) {
      return Status::Error(ErrorCode::IoError, "cudaMemcpy concat failed");
    }
    cur += sizes[i];
  }
  dst = std::move(b.value());
  return Status::Ok();
}

}  // namespace

struct Qwen35CudaEngine::Impl {
  struct LayerWeights {
    bool is_full = false;
    CudaBuffer in_norm, post_norm, gate_up, down;
    // Full attn: qkv_proj holds contiguous [q_proj(4096), k_proj(512), v_proj(512)] -> ZERO extra VRAM!
    CudaBuffer qkv_proj, o_proj, q_norm, k_norm;
    const void* q_proj_ptr = nullptr;
    const void* kv_proj_ptr = nullptr;
    // GDN: in_proj_all holds contiguous [in_proj_qkv(6144), in_proj_z(2048), in_proj_a(16), in_proj_b(16)]!
    CudaBuffer in_proj_all, conv_w, A_log, dt_bias, gdn_norm, out_proj;
    const void* in_qkv_ptr = nullptr;
    const void* in_z_ptr = nullptr;
    const void* in_ab_ptr = nullptr;
  };

  std::unique_ptr<CudaContext> ctx;
  int max_seqs = 32;
  int max_ctx = 4096;
  int max_prefill_tokens = 2048;
  bool is_paged = false;
  int num_kv_pages = 0;
  int max_pages_per_seq = 0;
  int num_gdn_ckpts = 0;

  CudaBuffer embed_w, final_norm_w;
  std::vector<LayerWeights> layers;

  // Persistent state pools (flat: [max_seqs, max_ctx, 2, 256]; paged: [num_kv_pages, 64, 2, 256])
  std::vector<CudaBuffer> k_caches;
  std::vector<CudaBuffer> v_caches;
  std::vector<CudaBuffer> gdn_states;   // [18][max_seqs, 16, 128, 128] fp32
  std::vector<CudaBuffer> conv_states;  // [18][max_seqs, 6144, 4] bf16
  // Paged KV page tables & GPU Hybrid GDN Checkpoint Pool
  CudaBuffer d_page_tables;             // [max_seqs, max_pages_per_seq] int32
  std::vector<CudaBuffer> gdn_ckpts;    // [18][num_gdn_ckpts, 16, 128, 128] fp32
  std::vector<CudaBuffer> conv_ckpts;   // [18][num_gdn_ckpts, 6144, 4] bf16

  // Fixed workspaces & device step inputs (stable addresses for CUDA Graph capture!)
  CudaBuffer d_tokens, d_slots, d_positions, d_argmax;
  CudaBuffer d_x, d_h, d_qkv, d_qkv_conv, d_z, d_ab, d_decay, d_beta, d_attn_out, d_attn_proj;
  CudaBuffer d_qg, d_kv, d_q_rope, d_gate, d_gu, d_silu, d_mlp_out, d_logits;
  CudaBuffer d_attn_partial_o, d_attn_partial_ml, d_argmax_val, d_argmax_idx;
  // Fused projection outputs (zero copy for fused_qkv_proj)
  CudaBuffer d_gdn_in_all, d_attn_qkv_all;
  // FLA Chunkwise WY GDN prefill workspaces
  CudaBuffer d_cw_q, d_cw_qg, d_cw_k, d_cw_kbeta, d_cw_kbetag, d_cw_kdecay, d_cw_vbeta;
  CudaBuffer d_cw_gc, d_cw_beta, d_cw_gclast, d_cw_A_f32, d_cw_A_bf16;
  CudaBuffer d_cw_W, d_cw_U, d_cw_H_snap, d_cw_O;
  // Tensor Core Grouped-GQA prefill attention workspaces (tiled for paged up to 32k!)
  CudaBuffer d_attn_q_grp, d_attn_k_grp, d_attn_v_grp, d_attn_o_grp, d_attn_scores_f32, d_attn_probs_bf16;
  CudaBuffer d_attn_o_acc_f32, d_attn_m_acc, d_attn_l_acc, d_attn_alpha;

  std::map<int, CudaGraphExec> decode_graphs;

  void linear_proj(const void* A, const void* B, void* C, int M, int N, int K,
                   const Qwen35KernelConfig& cfg, bool is_lm_head = false) {
    auto cs = static_cast<cudaStream_t>(ctx->stream());
    const bool use_gemv =
        (cfg.small_batch_gemv_max_b > 0 && M <= cfg.small_batch_gemv_max_b && (K % 256 == 0)) ||
        (is_lm_head && cfg.lm_head_vec_gemv && M == 1);
    if (use_gemv) {
      int blocks = (N + 3) / 4;
      if (M == 1) {
        k_gemv_bf16_vec8<1><<<blocks, 128, 0, cs>>>(
            static_cast<const bf16*>(A), static_cast<const bf16*>(B), static_cast<bf16*>(C), N, K);
        return;
      } else if (M == 2) {
        k_gemv_bf16_vec8<2><<<blocks, 128, 0, cs>>>(
            static_cast<const bf16*>(A), static_cast<const bf16*>(B), static_cast<bf16*>(C), N, K);
        return;
      } else if (M == 4) {
        k_gemv_bf16_vec8<4><<<blocks, 128, 0, cs>>>(
            static_cast<const bf16*>(A), static_cast<const bf16*>(B), static_cast<bf16*>(C), N, K);
        return;
      } else if (M == 8) {
        k_gemv_bf16_vec8<8><<<blocks, 128, 0, cs>>>(
            static_cast<const bf16*>(A), static_cast<const bf16*>(B), static_cast<bf16*>(C), N, K);
        return;
      }
    }
    if (cfg.use_cublas_lt) {
      ctx->gemm_bf16_tn_lt(A, B, C, M, N, K);
    } else {
      ctx->gemm_bf16_tn(A, B, C, M, N, K);
    }
  }

  void run_forward_impl(int B, int T, bool is_prefill, bool compute_logits,
                        const Qwen35KernelConfig& cfg, OpBreakdown* prof = nullptr,
                        int prefill_slot = 0, int prefill_start_pos = 0) {
    auto cs = static_cast<cudaStream_t>(ctx->stream());
    const int BT = B * T;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (prof) {
      cudaEventCreate(&ev0);
      cudaEventCreate(&ev1);
    }
    auto timed = [&](const char* name, auto&& fn) {
      if (!prof) {
        fn();
        return;
      }
      cudaEventRecord(ev0, cs);
      fn();
      cudaEventRecord(ev1, cs);
      cudaEventSynchronize(ev1);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, ev0, ev1);
      prof->op_us[name] += static_cast<double>(ms) * 1000.0;
      prof->total_us += static_cast<double>(ms) * 1000.0;
    };

    timed("embed", [&]() {
      k_embed_lookup<<<BT, 256, 0, cs>>>(static_cast<const int32_t*>(d_tokens.ptr),
                                         static_cast<const bf16*>(embed_w.ptr),
                                         static_cast<bf16*>(d_x.ptr), BT, kH);
    });

    int fi = 0, gi = 0;
    for (int li = 0; li < kLayers; ++li) {
      const auto& lw = layers[li];
      if (li == 0 || !cfg.fuse_residual_rmsnorm) {
        timed("rmsnorm", [&]() {
          k_rmsnorm_gemma<<<BT, 256, 0, cs>>>(static_cast<const bf16*>(d_x.ptr),
                                              static_cast<const bf16*>(lw.in_norm.ptr),
                                              static_cast<bf16*>(d_h.ptr), BT, kH, 1e-6f);
        });
      } else {
        timed("fused_res_rmsnorm", [&]() {
          k_fused_residual_rmsnorm_gemma<<<BT, 128, 0, cs>>>(
              static_cast<bf16*>(d_x.ptr), static_cast<const bf16*>(d_mlp_out.ptr),
              static_cast<const bf16*>(lw.in_norm.ptr), static_cast<bf16*>(d_h.ptr), BT, kH, 1e-6f);
        });
      }

      if (lw.is_full) {
        const bf16* qg_ptr = static_cast<const bf16*>(d_qg.ptr);
        const bf16* kv_ptr = static_cast<const bf16*>(d_kv.ptr);
        int qg_stride = 4096, kv_stride = 1024;
        if (cfg.fuse_qkv_proj) {
          timed("attn_qkv_fused", [&]() {
            linear_proj(d_h.ptr, lw.qkv_proj.ptr, d_attn_qkv_all.ptr, BT, 5120, kH, cfg);
          });
          qg_ptr = static_cast<const bf16*>(d_attn_qkv_all.ptr);
          kv_ptr = qg_ptr + 4096;
          qg_stride = 5120;
          kv_stride = 5120;
        } else {
          timed("attn_q_proj", [&]() {
            linear_proj(d_h.ptr, lw.q_proj_ptr, d_qg.ptr, BT, 4096, kH, cfg);
          });
          timed("attn_kv_proj", [&]() {
            linear_proj(d_h.ptr, lw.kv_proj_ptr, d_kv.ptr, BT, 1024, kH, cfg);
          });
        }
        timed("attn_prep_rope_kv", [&]() {
          k_attn_prep_rope_kv<<<BT * 10, 256, 0, cs>>>(
              qg_ptr, kv_ptr,
              static_cast<const bf16*>(lw.q_norm.ptr), static_cast<const bf16*>(lw.k_norm.ptr),
              static_cast<const int*>(d_slots.ptr), static_cast<const int*>(d_positions.ptr),
              static_cast<bf16*>(d_q_rope.ptr), static_cast<bf16*>(d_gate.ptr),
              static_cast<bf16*>(k_caches[fi].ptr), static_cast<bf16*>(v_caches[fi].ptr),
              B, T, max_ctx, 1e-6f, qg_stride, kv_stride,
              is_paged ? static_cast<const int32_t*>(d_page_tables.ptr) : nullptr, max_pages_per_seq);
        });
        if (is_paged) {
          timed("attn_gqa_paged", [&]() {
            if (is_prefill) {
              // Paged Tiled Tensor Core Grouped-GQA Prefill (supports ANY start_pos >= 0 and ctx <= 32768!)
              k_attn_pack_q_init<<<8 * T, 32, 0, cs>>>(
                  static_cast<const bf16*>(d_q_rope.ptr), static_cast<bf16*>(d_attn_q_grp.ptr),
                  static_cast<float*>(d_attn_m_acc.ptr), static_cast<float*>(d_attn_l_acc.ptr),
                  static_cast<float*>(d_attn_o_acc_f32.ptr), T);
              const int total_kv = prefill_start_pos + T;
              const int64_t str_q = static_cast<int64_t>(4 * T) * kHeadDim;
              for (int kv0 = 0; kv0 < total_kv; kv0 += kAttnKvTile) {
                const int tile = std::min(kAttnKvTile, total_kv - kv0);
                k_attn_gather_kv_tile<<<tile * 2, 32, 0, cs>>>(
                    static_cast<const bf16*>(k_caches[fi].ptr), static_cast<const bf16*>(v_caches[fi].ptr),
                    static_cast<const int32_t*>(d_page_tables.ptr), prefill_slot, max_pages_per_seq,
                    kv0, tile, static_cast<bf16*>(d_attn_k_grp.ptr), static_cast<bf16*>(d_attn_v_grp.ptr));
                const int64_t str_kv = static_cast<int64_t>(tile) * kHeadDim;
                const int64_t str_s = static_cast<int64_t>(4 * T) * tile;
                ctx->gemm_bf16_strided_batched(d_attn_q_grp.ptr, false, str_q,
                                               d_attn_k_grp.ptr, true, str_kv,
                                               d_attn_scores_f32.ptr, str_s, /*out_fp32=*/true,
                                               4 * T, tile, kHeadDim, kKvHeads);
                k_attn_tile_online_softmax_fused<<<8 * T, 32, 0, cs>>>(
                    static_cast<const float*>(d_attn_scores_f32.ptr),
                    static_cast<bf16*>(d_attn_probs_bf16.ptr),
                    static_cast<float*>(d_attn_m_acc.ptr), static_cast<float*>(d_attn_l_acc.ptr),
                    static_cast<float*>(d_attn_o_acc_f32.ptr), T, prefill_start_pos, kv0, tile);
                ctx->gemm_bf16_strided_batched(d_attn_probs_bf16.ptr, false, str_s,
                                               d_attn_v_grp.ptr, false, str_kv,
                                               d_attn_o_acc_f32.ptr, str_q, /*out_fp32=*/true,
                                               4 * T, kHeadDim, tile, kKvHeads, 1.0f, 1.0f);
              }
              k_attn_finalize_gated_prefill<<<8 * T, 32, 0, cs>>>(
                  static_cast<const float*>(d_attn_o_acc_f32.ptr),
                  static_cast<const float*>(d_attn_l_acc.ptr),
                  static_cast<const bf16*>(d_gate.ptr), static_cast<bf16*>(d_attn_out.ptr), T);
            } else {
              // 4x-GQA-Fused Paged Split-KV Flash-Decoding (1x HBM KV read shared across 4 Q heads, high SM fill!)
              const int splits = (B == 1) ? 32 : (B == 2 ? 16 : (B <= 4 ? 12 : (B <= 8 ? 8 : (B <= 16 ? 4 : 3))));
              k_attn_paged_gqa4_splitkv_s1<<<B * 2 * splits, 128, 0, cs>>>(
                  static_cast<const bf16*>(d_q_rope.ptr), static_cast<const bf16*>(k_caches[fi].ptr),
                  static_cast<const bf16*>(v_caches[fi].ptr), static_cast<const int*>(d_slots.ptr),
                  static_cast<const int*>(d_positions.ptr),
                  static_cast<const int32_t*>(d_page_tables.ptr), max_pages_per_seq,
                  static_cast<float*>(d_attn_partial_o.ptr),
                  static_cast<float*>(d_attn_partial_ml.ptr), B, splits);
              k_attn_gqa_splitkv_s2<<<B * 8, 32, 0, cs>>>(
                  static_cast<const float*>(d_attn_partial_o.ptr),
                  static_cast<const float*>(d_attn_partial_ml.ptr),
                  static_cast<const bf16*>(d_gate.ptr), static_cast<bf16*>(d_attn_out.ptr), B, splits);
            }
          });
        } else if (cfg.attn_split_kv) {
          timed("attn_gqa_splitkv", [&]() {
            if (is_prefill && cfg.gdn_chunk_wy && T >= 64 && T <= 1024 && prefill_start_pos == 0) {
              // Tensor Core Grouped-GQA Prefill Attention: Q_grp[2, 4T, 256] @ K_grp[2, T, 256]^T -> softmax -> @ V_grp!
              k_attn_pack_qkv_prefill<<<T * 10, 32, 0, cs>>>(
                  static_cast<const bf16*>(d_q_rope.ptr), static_cast<const bf16*>(k_caches[fi].ptr),
                  static_cast<const bf16*>(v_caches[fi].ptr), prefill_slot, T, max_ctx,
                  static_cast<bf16*>(d_attn_q_grp.ptr), static_cast<bf16*>(d_attn_k_grp.ptr),
                  static_cast<bf16*>(d_attn_v_grp.ptr));
              const int64_t str_q = static_cast<int64_t>(4 * T) * kHeadDim;
              const int64_t str_kv = static_cast<int64_t>(T) * kHeadDim;
              const int64_t str_s = static_cast<int64_t>(4 * T) * T;
              ctx->gemm_bf16_strided_batched(d_attn_q_grp.ptr, false, str_q,
                                             d_attn_k_grp.ptr, true, str_kv,
                                             d_attn_scores_f32.ptr, str_s, /*out_fp32=*/true,
                                             4 * T, T, kHeadDim, kKvHeads);
              k_attn_causal_softmax_prefill<<<8 * T, 128, 0, cs>>>(
                  static_cast<const float*>(d_attn_scores_f32.ptr),
                  static_cast<bf16*>(d_attn_probs_bf16.ptr), T);
              ctx->gemm_bf16_strided_batched(d_attn_probs_bf16.ptr, false, str_s,
                                             d_attn_v_grp.ptr, false, str_kv,
                                             d_attn_o_grp.ptr, str_q, /*out_fp32=*/false,
                                             4 * T, kHeadDim, T, kKvHeads);
              k_attn_unpack_gated_prefill<<<T * 8, 32, 0, cs>>>(
                  static_cast<const bf16*>(d_attn_o_grp.ptr), static_cast<const bf16*>(d_gate.ptr),
                  static_cast<bf16*>(d_attn_out.ptr), T);
            } else if (is_prefill) {
              k_attn_gqa_warp_direct<<<BT * 8, 32, 0, cs>>>(
                  static_cast<const bf16*>(d_q_rope.ptr), static_cast<const bf16*>(d_gate.ptr),
                  static_cast<const bf16*>(k_caches[fi].ptr), static_cast<const bf16*>(v_caches[fi].ptr),
                  static_cast<const int*>(d_slots.ptr), static_cast<const int*>(d_positions.ptr),
                  static_cast<bf16*>(d_attn_out.ptr), B, T, max_ctx);
            } else {
              const int splits = (B <= 4) ? 8 : (B <= 8 ? 4 : 2);
              k_attn_gqa_splitkv_s1<<<B * 8 * splits, 32, 0, cs>>>(
                  static_cast<const bf16*>(d_q_rope.ptr), static_cast<const bf16*>(k_caches[fi].ptr),
                  static_cast<const bf16*>(v_caches[fi].ptr), static_cast<const int*>(d_slots.ptr),
                  static_cast<const int*>(d_positions.ptr), static_cast<float*>(d_attn_partial_o.ptr),
                  static_cast<float*>(d_attn_partial_ml.ptr), B, splits, max_ctx);
              k_attn_gqa_splitkv_s2<<<B * 8, 32, 0, cs>>>(
                  static_cast<const float*>(d_attn_partial_o.ptr),
                  static_cast<const float*>(d_attn_partial_ml.ptr),
                  static_cast<const bf16*>(d_gate.ptr), static_cast<bf16*>(d_attn_out.ptr), B, splits);
            }
          });
        } else {
          timed("attn_gqa_gated", [&]() {
            k_attn_gqa_gated<<<BT * 8, 256, 0, cs>>>(
                static_cast<const bf16*>(d_q_rope.ptr), static_cast<const bf16*>(d_gate.ptr),
                static_cast<const bf16*>(k_caches[fi].ptr), static_cast<const bf16*>(v_caches[fi].ptr),
                static_cast<const int*>(d_slots.ptr), static_cast<const int*>(d_positions.ptr),
                static_cast<bf16*>(d_attn_out.ptr), B, T, max_ctx);
          });
        }
        timed("attn_o_proj", [&]() {
          linear_proj(d_attn_out.ptr, lw.o_proj.ptr, d_attn_proj.ptr, BT, kH, 2048, cfg);
        });
        ++fi;
      } else {
        const bf16* qkv_in_ptr = static_cast<const bf16*>(d_qkv.ptr);
        const bf16* z_in_ptr = static_cast<const bf16*>(d_z.ptr);
        const bf16* ab_in_ptr = static_cast<const bf16*>(d_ab.ptr);
        int qkv_stride = 6144, z_stride = 2048, ab_stride = 32;
        if (cfg.fuse_qkv_proj) {
          timed("gdn_in_all_fused", [&]() {
            linear_proj(d_h.ptr, lw.in_proj_all.ptr, d_gdn_in_all.ptr, BT, 8224, kH, cfg);
          });
          qkv_in_ptr = static_cast<const bf16*>(d_gdn_in_all.ptr);
          z_in_ptr = qkv_in_ptr + 6144;
          ab_in_ptr = qkv_in_ptr + 8192;
          qkv_stride = 8224;
          z_stride = 8224;
          ab_stride = 8224;
        } else {
          timed("gdn_in_qkv", [&]() {
            linear_proj(d_h.ptr, lw.in_qkv_ptr, d_qkv.ptr, BT, 6144, kH, cfg);
          });
          timed("gdn_in_z", [&]() {
            linear_proj(d_h.ptr, lw.in_z_ptr, d_z.ptr, BT, 2048, kH, cfg);
          });
          timed("gdn_in_ab", [&]() {
            linear_proj(d_h.ptr, lw.in_ab_ptr, d_ab.ptr, BT, 32, kH, cfg);
          });
        }
        timed("gdn_conv1d", [&]() {
          if (is_prefill && cfg.gdn_chunk_wy) {
            dim3 blk(32, 1);
            dim3 grd(((6144 / 8) + 31) / 32, (T + kConvTileT - 1) / kConvTileT);
            k_conv1d_silu_prefill_2d<<<grd, blk, 0, cs>>>(
                qkv_in_ptr, static_cast<const bf16*>(lw.conv_w.ptr),
                static_cast<bf16*>(conv_states[gi].ptr), static_cast<const int*>(d_slots.ptr),
                static_cast<bf16*>(d_qkv_conv.ptr), T, 6144, qkv_stride);
          } else if (is_prefill) {
            k_conv1d_silu_prefill<<<(6144 + 255) / 256, 256, 0, cs>>>(
                qkv_in_ptr, static_cast<const bf16*>(lw.conv_w.ptr),
                static_cast<bf16*>(conv_states[gi].ptr), static_cast<const int*>(d_slots.ptr),
                static_cast<bf16*>(d_qkv_conv.ptr), T, 6144, qkv_stride);
          } else {
            k_conv1d_silu_decode<<<(B * 6144 + 255) / 256, 256, 0, cs>>>(
                qkv_in_ptr, static_cast<const bf16*>(lw.conv_w.ptr),
                static_cast<bf16*>(conv_states[gi].ptr), static_cast<const int*>(d_slots.ptr),
                static_cast<bf16*>(d_qkv_conv.ptr), B, 6144, qkv_stride);
          }
        });
        if (is_prefill && cfg.gdn_chunk_wy && T >= kGdnChunk) {
          timed("gdn_chunk_wy", [&]() {
            const int Nc = (T + kGdnChunk - 1) / kGdnChunk;
            const int Tp = Nc * kGdnChunk;
            const int H = kLinHeads;
            const int batch_all = H * Nc;
            const int64_t str_cD = kGdnChunk * kLinDim;      // 8192
            const int64_t str_c64 = kGdnChunk * kGdnChunk;   // 4096
            const int64_t str_S = kLinDim * kLinDim;         // 16384
            const int64_t str_hT = static_cast<int64_t>(Tp) * kLinDim;
            float* S_slot = static_cast<float*>(gdn_states[gi].ptr) +
                            static_cast<size_t>(prefill_slot) * H * str_S;

            // Step 1: cumsum + L2-norm + head-first pack
            k_gdn_chunk_cumsum<<<batch_all, kGdnChunk, 0, cs>>>(
                ab_in_ptr, static_cast<const float*>(lw.A_log.ptr),
                static_cast<const bf16*>(lw.dt_bias.ptr),
                static_cast<float*>(d_cw_gc.ptr), static_cast<float*>(d_cw_beta.ptr),
                static_cast<float*>(d_cw_gclast.ptr), T, Tp, H, Nc, ab_stride);
            k_gdn_chunk_norm_pack<<<H * Tp, 32, 0, cs>>>(
                static_cast<const bf16*>(d_qkv_conv.ptr),
                static_cast<const float*>(d_cw_gc.ptr), static_cast<const float*>(d_cw_beta.ptr),
                static_cast<const float*>(d_cw_gclast.ptr),
                static_cast<bf16*>(d_cw_q.ptr), static_cast<bf16*>(d_cw_qg.ptr),
                static_cast<bf16*>(d_cw_k.ptr), static_cast<bf16*>(d_cw_kbeta.ptr),
                static_cast<bf16*>(d_cw_kbetag.ptr), static_cast<bf16*>(d_cw_kdecay.ptr),
                static_cast<bf16*>(d_cw_vbeta.ptr), T, Tp, H, Nc);

            // Step 2: WY factor A = (I + M)^{-1}, W = A @ K_beta_g, U = A @ V_beta (all H*Nc chunks in parallel!)
            ctx->gemm_bf16_strided_batched(d_cw_kbeta.ptr, false, str_cD,
                                           d_cw_k.ptr, true, str_cD,
                                           d_cw_A_f32.ptr, str_c64, /*out_fp32=*/true,
                                           kGdnChunk, kGdnChunk, kLinDim, batch_all);
            k_gdn_solve_tril_64<<<batch_all, kGdnChunk, 0, cs>>>(
                static_cast<const float*>(d_cw_A_f32.ptr), static_cast<const float*>(d_cw_gc.ptr),
                static_cast<bf16*>(d_cw_A_bf16.ptr), Tp, Nc);
            ctx->gemm_bf16_strided_batched(d_cw_A_bf16.ptr, false, str_c64,
                                           d_cw_kbetag.ptr, false, str_cD,
                                           d_cw_W.ptr, str_cD, /*out_fp32=*/false,
                                           kGdnChunk, kLinDim, kGdnChunk, batch_all);
            ctx->gemm_bf16_strided_batched(d_cw_A_bf16.ptr, false, str_c64,
                                           d_cw_vbeta.ptr, false, str_cD,
                                           d_cw_U.ptr, str_cD, /*out_fp32=*/false,
                                           kGdnChunk, kLinDim, kGdnChunk, batch_all);

            // Step 3: Inter-chunk state recurrence (ONLY Nc=2..8 Tensor Core steps!)
            const bf16* W_base = static_cast<const bf16*>(d_cw_W.ptr);
            const bf16* kd_base = static_cast<const bf16*>(d_cw_kdecay.ptr);
            bf16* U_base = static_cast<bf16*>(d_cw_U.ptr);
            bf16* H_base = static_cast<bf16*>(d_cw_H_snap.ptr);
            for (int c = 0; c < Nc; ++c) {
              k_gdn_snap_and_decay_S<<<H * 16, 256, 0, cs>>>(
                  S_slot, H_base, static_cast<const float*>(d_cw_gclast.ptr), c, H, Nc);
              // v_new[h, c] = U[h, c] - W[h, c] @ H_snap[h, c] (in-place in U)
              ctx->gemm_bf16_strided_batched(W_base + c * str_cD, false, str_hT,
                                             H_base + c * str_S, false, static_cast<int64_t>(Nc) * str_S,
                                             U_base + c * str_cD, str_hT, /*out_fp32=*/false,
                                             kGdnChunk, kLinDim, kLinDim, H, /*alpha=*/-1.0f, /*beta=*/1.0f);
              // S[h] += K_decay[h, c]^T @ v_new[h, c] (FP32 accumulate directly into S_slot!)
              ctx->gemm_bf16_strided_batched(kd_base + c * str_cD, true, str_hT,
                                             U_base + c * str_cD, false, str_hT,
                                             S_slot, str_S, /*out_fp32=*/true,
                                             kLinDim, kLinDim, kGdnChunk, H, /*alpha=*/1.0f, /*beta=*/1.0f);
            }

            // Step 4: Output O = Q_g @ H_snap + mask(Q @ K^T * exp(gc_i - gc_j)) @ v_new (ALL chunks parallel!)
            ctx->gemm_bf16_strided_batched(d_cw_q.ptr, false, str_cD,
                                           d_cw_k.ptr, true, str_cD,
                                           d_cw_A_f32.ptr, str_c64, /*out_fp32=*/true,
                                           kGdnChunk, kGdnChunk, kLinDim, batch_all);
            k_gdn_mask_decay_64<<<batch_all, kGdnChunk, 0, cs>>>(
                static_cast<const float*>(d_cw_A_f32.ptr), static_cast<const float*>(d_cw_gc.ptr),
                static_cast<bf16*>(d_cw_A_bf16.ptr), Tp, Nc);
            ctx->gemm_bf16_strided_batched(d_cw_qg.ptr, false, str_cD,
                                           d_cw_H_snap.ptr, false, str_S,
                                           d_cw_O.ptr, str_cD, /*out_fp32=*/false,
                                           kGdnChunk, kLinDim, kLinDim, batch_all, 1.0f, 0.0f);
            ctx->gemm_bf16_strided_batched(d_cw_A_bf16.ptr, false, str_c64,
                                           d_cw_U.ptr, false, str_cD,
                                           d_cw_O.ptr, str_cD, /*out_fp32=*/false,
                                           kGdnChunk, kLinDim, kGdnChunk, batch_all, 1.0f, 1.0f);
            k_rmsnorm_gated_from_chunk<<<T * H, 32, 0, cs>>>(
                static_cast<const bf16*>(d_cw_O.ptr), z_in_ptr,
                static_cast<const float*>(lw.gdn_norm.ptr), static_cast<bf16*>(d_attn_out.ptr),
                T, Tp, H, z_stride, 1e-6f);
          });
        } else if (cfg.gdn_smem_splitv) {
          timed("gdn_smem_splitv", [&]() {
            if (!is_prefill && cfg.gdn_chunk_wy) {
              k_gdn_decode_hiocc<<<B * kLinHeads * 4, 32, 0, cs>>>(
                  static_cast<const bf16*>(d_qkv_conv.ptr), ab_in_ptr,
                  static_cast<const float*>(lw.A_log.ptr), static_cast<const bf16*>(lw.dt_bias.ptr),
                  static_cast<float*>(gdn_states[gi].ptr), static_cast<const int*>(d_slots.ptr),
                  static_cast<bf16*>(d_attn_out.ptr), B, kLinHeads, kLinDim, ab_stride);
            } else {
              k_gdn_recurrent_smem_splitv<<<B * kLinHeads * 4, 32, 0, cs>>>(
                  static_cast<const bf16*>(d_qkv_conv.ptr), ab_in_ptr,
                  static_cast<const float*>(lw.A_log.ptr), static_cast<const bf16*>(lw.dt_bias.ptr),
                  static_cast<float*>(gdn_states[gi].ptr), static_cast<const int*>(d_slots.ptr),
                  static_cast<bf16*>(d_attn_out.ptr), B, T, kLinHeads, kLinDim, ab_stride);
            }
          });
          timed("gdn_norm_warp", [&]() {
            k_rmsnorm_gated_warp<<<BT * kLinHeads, 32, 0, cs>>>(
                static_cast<const bf16*>(d_attn_out.ptr), z_in_ptr,
                static_cast<const float*>(lw.gdn_norm.ptr), static_cast<bf16*>(d_attn_out.ptr),
                BT, kLinHeads, z_stride, 1e-6f);
          });
        } else {
          timed("gdn_prep_ab", [&]() {
            k_gdn_prep_ab<<<(BT * kLinHeads + 127) / 128, 128, 0, cs>>>(
                static_cast<const bf16*>(d_ab.ptr), static_cast<const float*>(lw.A_log.ptr),
                static_cast<const bf16*>(lw.dt_bias.ptr), static_cast<float*>(d_decay.ptr),
                static_cast<float*>(d_beta.ptr), BT, kLinHeads);
          });
          timed("gdn_recurrent", [&]() {
            k_gdn_recurrent_baseline<<<B * kLinHeads, kLinDim, 0, cs>>>(
                static_cast<const bf16*>(d_qkv_conv.ptr), static_cast<const float*>(d_decay.ptr),
                static_cast<const float*>(d_beta.ptr), static_cast<float*>(gdn_states[gi].ptr),
                static_cast<const int*>(d_slots.ptr), static_cast<bf16*>(d_attn_out.ptr),
                B, T, kLinHeads, kLinDim);
          });
          timed("gdn_norm_gated", [&]() {
            k_rmsnorm_gated<<<BT * kLinHeads, kLinDim, 0, cs>>>(
                static_cast<const bf16*>(d_attn_out.ptr), static_cast<const bf16*>(d_z.ptr),
                static_cast<const float*>(lw.gdn_norm.ptr), static_cast<bf16*>(d_attn_out.ptr),
                BT * kLinHeads, kLinDim, 1e-6f);
          });
        }
        timed("gdn_out_proj", [&]() {
          linear_proj(d_attn_out.ptr, lw.out_proj.ptr, d_attn_proj.ptr, BT, kH, 2048, cfg);
        });
        ++gi;
      }

      if (cfg.fuse_residual_rmsnorm) {
        timed("fused_res_rmsnorm", [&]() {
          k_fused_residual_rmsnorm_gemma<<<BT, 128, 0, cs>>>(
              static_cast<bf16*>(d_x.ptr), static_cast<const bf16*>(d_attn_proj.ptr),
              static_cast<const bf16*>(lw.post_norm.ptr), static_cast<bf16*>(d_h.ptr), BT, kH, 1e-6f);
        });
      } else {
        timed("residual_add", [&]() {
          k_residual_add<<<(BT * kH + 255) / 256, 256, 0, cs>>>(
              static_cast<bf16*>(d_x.ptr), static_cast<const bf16*>(d_attn_proj.ptr), BT * kH);
        });
        timed("rmsnorm", [&]() {
          k_rmsnorm_gemma<<<BT, 256, 0, cs>>>(static_cast<const bf16*>(d_x.ptr),
                                              static_cast<const bf16*>(lw.post_norm.ptr),
                                              static_cast<bf16*>(d_h.ptr), BT, kH, 1e-6f);
        });
      }

      timed("mlp_gate_up", [&]() {
        linear_proj(d_h.ptr, lw.gate_up.ptr, d_gu.ptr, BT, kInter * 2, kH, cfg);
      });
      timed("mlp_silu_mul", [&]() {
        if (cfg.fuse_residual_rmsnorm) {
          int total4 = BT * (kInter / 4);
          k_silu_mul_vec8<<<(total4 + 63) / 64, 64, 0, cs>>>(
              static_cast<const bf16*>(d_gu.ptr), static_cast<bf16*>(d_silu.ptr), BT, kInter);
        } else {
          k_silu_mul<<<(BT * kInter + 255) / 256, 256, 0, cs>>>(
              static_cast<const bf16*>(d_gu.ptr), static_cast<bf16*>(d_silu.ptr), BT, kInter);
        }
      });
      timed("mlp_down", [&]() {
        linear_proj(d_silu.ptr, lw.down.ptr, d_mlp_out.ptr, BT, kH, kInter, cfg);
      });
      if (!cfg.fuse_residual_rmsnorm) {
        timed("residual_add", [&]() {
          k_residual_add<<<(BT * kH + 255) / 256, 256, 0, cs>>>(
              static_cast<bf16*>(d_x.ptr), static_cast<const bf16*>(d_mlp_out.ptr), BT * kH);
        });
      }
    }

    // Final residual (if fused mode deferred last layer's residual) + final norm + lm_head
    if (cfg.fuse_residual_rmsnorm) {
      timed("fused_res_rmsnorm", [&]() {
        k_fused_residual_rmsnorm_gemma<<<BT, 128, 0, cs>>>(
            static_cast<bf16*>(d_x.ptr), static_cast<const bf16*>(d_mlp_out.ptr),
            static_cast<const bf16*>(final_norm_w.ptr), static_cast<bf16*>(d_h.ptr), BT, kH, 1e-6f);
      });
    } else {
      timed("rmsnorm", [&]() {
        k_rmsnorm_gemma<<<BT, 256, 0, cs>>>(static_cast<const bf16*>(d_x.ptr),
                                            static_cast<const bf16*>(final_norm_w.ptr),
                                            static_cast<bf16*>(d_h.ptr), BT, kH, 1e-6f);
      });
    }

    if (compute_logits) {
      const bf16* last_h = static_cast<const bf16*>(d_h.ptr) + (is_prefill ? static_cast<size_t>(T - 1) * kH : 0);
      const int rows_out = is_prefill ? 1 : B;
      timed("lm_head", [&]() {
        linear_proj(last_h, embed_w.ptr, d_logits.ptr, rows_out, kVocab, kH, cfg, /*is_lm_head=*/true);
      });
      timed("argmax", [&]() {
        if (cfg.argmax_fast) {
          k_argmax_s1<<<rows_out * kArgmaxBlocks, 256, 0, cs>>>(
              static_cast<const bf16*>(d_logits.ptr), static_cast<float*>(d_argmax_val.ptr),
              static_cast<int32_t*>(d_argmax_idx.ptr), rows_out, kVocab);
          k_argmax_s2<<<rows_out, kArgmaxBlocks, 0, cs>>>(
              static_cast<const float*>(d_argmax_val.ptr), static_cast<const int32_t*>(d_argmax_idx.ptr),
              static_cast<int32_t*>(d_argmax.ptr), rows_out);
        } else {
          k_argmax<<<rows_out, 256, 0, cs>>>(static_cast<const bf16*>(d_logits.ptr),
                                             static_cast<int32_t*>(d_argmax.ptr), rows_out, kVocab);
        }
      });
    }

    if (prof) {
      cudaEventDestroy(ev0);
      cudaEventDestroy(ev1);
    }
  }
};

Qwen35CudaEngine::Qwen35CudaEngine(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)), ctx_(impl_->ctx.get()) {}

Qwen35CudaEngine::~Qwen35CudaEngine() = default;

void Qwen35CudaEngine::set_kernel_config(Qwen35KernelConfig cfg) {
  kcfg_ = cfg;
  impl_->decode_graphs.clear();  // invalidate captured graphs so new kernels take effect
}

Result<std::unique_ptr<Qwen35CudaEngine>> Qwen35CudaEngine::load(
    const std::string& safetensors_path, int device_id, int max_seqs, int max_ctx,
    Qwen35KernelConfig kcfg, PagedKvConfig paged_cfg) {
  auto ctx_res = CudaContext::create(device_id);
  if (!ctx_res.ok()) return ctx_res.status();
  auto sf_res = SafetensorsFile::open(safetensors_path);
  if (!sf_res.ok()) {
    delete ctx_res.value();
    return sf_res.status();
  }
  const auto& sf = sf_res.value();

  auto impl = std::make_unique<Impl>();
  impl->ctx.reset(ctx_res.value());
  impl->max_seqs = max_seqs;
  impl->max_ctx = max_ctx;
  if (paged_cfg.num_kv_pages > 0) {
    impl->is_paged = true;
    impl->num_kv_pages = paged_cfg.num_kv_pages;
    impl->max_pages_per_seq = (max_ctx + kPageSize - 1) / kPageSize;
    impl->num_gdn_ckpts = paged_cfg.num_gdn_ckpts;
    impl->max_prefill_tokens = std::max(64, paged_cfg.max_chunk);
  }

  if (auto s = upload_tensor(sf, "model.language_model.embed_tokens.weight", impl->embed_w); !s.ok()) return s;
  if (auto s = upload_tensor(sf, "model.language_model.norm.weight", impl->final_norm_w); !s.ok()) return s;

  impl->layers.resize(kLayers);
  for (int i = 0; i < kLayers; ++i) {
    auto& lw = impl->layers[i];
    std::string p = "model.language_model.layers." + std::to_string(i) + ".";
    lw.is_full = ((i + 1) % 4 == 0);
    if (auto s = upload_tensor(sf, p + "input_layernorm.weight", lw.in_norm); !s.ok()) return s;
    if (auto s = upload_tensor(sf, p + "post_attention_layernorm.weight", lw.post_norm); !s.ok()) return s;
    if (auto s = upload_concat2(sf, p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight", lw.gate_up); !s.ok()) return s;
    if (auto s = upload_tensor(sf, p + "mlp.down_proj.weight", lw.down); !s.ok()) return s;
    if (lw.is_full) {
      std::vector<size_t> offs;
      if (auto s = upload_concat_vec(sf, {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight",
                                          p + "self_attn.v_proj.weight"},
                                     lw.qkv_proj, &offs);
          !s.ok()) return s;
      lw.q_proj_ptr = static_cast<const uint8_t*>(lw.qkv_proj.ptr) + offs[0];
      lw.kv_proj_ptr = static_cast<const uint8_t*>(lw.qkv_proj.ptr) + offs[1];
      if (auto s = upload_tensor(sf, p + "self_attn.o_proj.weight", lw.o_proj); !s.ok()) return s;
      if (auto s = upload_tensor(sf, p + "self_attn.q_norm.weight", lw.q_norm); !s.ok()) return s;
      if (auto s = upload_tensor(sf, p + "self_attn.k_norm.weight", lw.k_norm); !s.ok()) return s;
    } else {
      std::vector<size_t> offs;
      if (auto s = upload_concat_vec(sf, {p + "linear_attn.in_proj_qkv.weight", p + "linear_attn.in_proj_z.weight",
                                          p + "linear_attn.in_proj_a.weight", p + "linear_attn.in_proj_b.weight"},
                                     lw.in_proj_all, &offs);
          !s.ok()) return s;
      lw.in_qkv_ptr = static_cast<const uint8_t*>(lw.in_proj_all.ptr) + offs[0];
      lw.in_z_ptr = static_cast<const uint8_t*>(lw.in_proj_all.ptr) + offs[1];
      lw.in_ab_ptr = static_cast<const uint8_t*>(lw.in_proj_all.ptr) + offs[2];
      if (auto s = upload_tensor(sf, p + "linear_attn.conv1d.weight", lw.conv_w); !s.ok()) return s;
      if (auto s = upload_tensor(sf, p + "linear_attn.A_log", lw.A_log); !s.ok()) return s;
      if (auto s = upload_tensor(sf, p + "linear_attn.dt_bias", lw.dt_bias); !s.ok()) return s;
      if (auto s = upload_tensor(sf, p + "linear_attn.norm.weight", lw.gdn_norm); !s.ok()) return s;
      if (auto s = upload_tensor(sf, p + "linear_attn.out_proj.weight", lw.out_proj); !s.ok()) return s;
    }
  }

  // Allocate state arenas (fixed at load time — no VMM remap).
  impl->k_caches.resize(kFullLayers);
  impl->v_caches.resize(kFullLayers);
  for (int i = 0; i < kFullLayers; ++i) {
    size_t kv_bytes = impl->is_paged
                          ? (static_cast<size_t>(impl->num_kv_pages) * kPageSize * kKvHeads * kHeadDim * 2)
                          : (static_cast<size_t>(max_seqs) * max_ctx * kKvHeads * kHeadDim * 2);
    auto kb = CudaBuffer::alloc_zeroed(kv_bytes);
    auto vb = CudaBuffer::alloc_zeroed(kv_bytes);
    if (!kb.ok()) return kb.status();
    if (!vb.ok()) return vb.status();
    impl->k_caches[i] = std::move(kb.value());
    impl->v_caches[i] = std::move(vb.value());
  }
  impl->gdn_states.resize(kGdnLayers);
  impl->conv_states.resize(kGdnLayers);
  for (int i = 0; i < kGdnLayers; ++i) {
    auto sb = CudaBuffer::alloc_zeroed(static_cast<size_t>(max_seqs) * kLinHeads * kLinDim * kLinDim * 4);
    auto cb = CudaBuffer::alloc_zeroed(static_cast<size_t>(max_seqs) * 6144 * 4 * 2);
    if (!sb.ok()) return sb.status();
    if (!cb.ok()) return cb.status();
    impl->gdn_states[i] = std::move(sb.value());
    impl->conv_states[i] = std::move(cb.value());
  }
  if (impl->is_paged) {
    auto pt = CudaBuffer::alloc_zeroed(static_cast<size_t>(max_seqs) * impl->max_pages_per_seq * 4);
    if (!pt.ok()) return pt.status();
    impl->d_page_tables = std::move(pt.value());
    if (impl->num_gdn_ckpts > 0) {
      impl->gdn_ckpts.resize(kGdnLayers);
      impl->conv_ckpts.resize(kGdnLayers);
      for (int i = 0; i < kGdnLayers; ++i) {
        auto sb = CudaBuffer::alloc_zeroed(static_cast<size_t>(impl->num_gdn_ckpts) * kLinHeads * kLinDim * kLinDim * 4);
        auto cb = CudaBuffer::alloc_zeroed(static_cast<size_t>(impl->num_gdn_ckpts) * 6144 * 4 * 2);
        if (!sb.ok()) return sb.status();
        if (!cb.ok()) return cb.status();
        impl->gdn_ckpts[i] = std::move(sb.value());
        impl->conv_ckpts[i] = std::move(cb.value());
      }
    }
  }

  // Allocate reusable workspaces (sized for max_prefill_tokens = 2048).
  const size_t MT = static_cast<size_t>(impl->max_prefill_tokens);
  auto alloc_into = [](CudaBuffer& b, size_t n) -> Status {
    auto r = CudaBuffer::alloc_zeroed(n);
    if (!r.ok()) return r.status();
    b = std::move(r.value());
    return Status::Ok();
  };
  if (auto s = alloc_into(impl->d_tokens, MT * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_slots, static_cast<size_t>(max_seqs) * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_positions, static_cast<size_t>(max_seqs) * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_argmax, static_cast<size_t>(max_seqs) * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_x, MT * kH * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_h, MT * kH * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_qkv, MT * 6144 * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_qkv_conv, MT * 6144 * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_z, MT * 2048 * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_ab, MT * 32 * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_decay, MT * kLinHeads * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_beta, MT * kLinHeads * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_attn_out, MT * 2048 * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_attn_proj, MT * kH * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_qg, MT * 4096 * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_kv, MT * 1024 * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_q_rope, MT * 2048 * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_gate, MT * 2048 * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_gu, MT * kInter * 2 * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_silu, MT * kInter * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_mlp_out, MT * kH * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_logits, static_cast<size_t>(max_seqs) * kVocab * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_attn_partial_o, static_cast<size_t>(max_seqs) * kQHeads * kMaxDecodeSplits * kHeadDim * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_attn_partial_ml, static_cast<size_t>(max_seqs) * kQHeads * kMaxDecodeSplits * 2 * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_argmax_val, static_cast<size_t>(max_seqs) * kArgmaxBlocks * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_argmax_idx, static_cast<size_t>(max_seqs) * kArgmaxBlocks * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_gdn_in_all, MT * 8224 * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_attn_qkv_all, MT * 5120 * 2); !s.ok()) return s;
  // FLA Chunkwise WY GDN prefill workspaces
  const size_t max_nc = (MT + kGdnChunk - 1) / kGdnChunk;
  const size_t max_tp = max_nc * kGdnChunk;
  const size_t cw_htd_bf16 = static_cast<size_t>(kLinHeads) * max_tp * kLinDim * 2;
  if (auto s = alloc_into(impl->d_cw_q, cw_htd_bf16); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_cw_qg, cw_htd_bf16); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_cw_k, cw_htd_bf16); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_cw_kbeta, cw_htd_bf16); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_cw_kbetag, cw_htd_bf16); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_cw_kdecay, cw_htd_bf16); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_cw_vbeta, cw_htd_bf16); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_cw_gc, static_cast<size_t>(kLinHeads) * max_tp * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_cw_beta, static_cast<size_t>(kLinHeads) * max_tp * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_cw_gclast, static_cast<size_t>(kLinHeads) * max_nc * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_cw_A_f32, static_cast<size_t>(kLinHeads) * max_nc * kGdnChunk * kGdnChunk * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_cw_A_bf16, static_cast<size_t>(kLinHeads) * max_nc * kGdnChunk * kGdnChunk * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_cw_W, cw_htd_bf16); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_cw_U, cw_htd_bf16); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_cw_H_snap, static_cast<size_t>(kLinHeads) * max_nc * kLinDim * kLinDim * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_cw_O, cw_htd_bf16); !s.ok()) return s;
  // Tensor Core Grouped-GQA prefill attention workspaces
  const size_t max_attn_q = impl->is_paged ? MT : 1024ull;
  const size_t max_attn_kv = impl->is_paged ? static_cast<size_t>(kAttnKvTile) : 1024ull;
  if (auto s = alloc_into(impl->d_attn_q_grp, static_cast<size_t>(kQHeads) * max_attn_q * kHeadDim * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_attn_k_grp, static_cast<size_t>(kKvHeads) * max_attn_kv * kHeadDim * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_attn_v_grp, static_cast<size_t>(kKvHeads) * max_attn_kv * kHeadDim * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_attn_o_grp, static_cast<size_t>(kQHeads) * max_attn_q * kHeadDim * 2); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_attn_scores_f32, static_cast<size_t>(kQHeads) * max_attn_q * max_attn_kv * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_attn_probs_bf16, static_cast<size_t>(kQHeads) * max_attn_q * max_attn_kv * 2); !s.ok()) return s;
  if (impl->is_paged) {
    if (auto s = alloc_into(impl->d_attn_o_acc_f32, static_cast<size_t>(kQHeads) * max_attn_q * kHeadDim * 4); !s.ok()) return s;
    if (auto s = alloc_into(impl->d_attn_m_acc, static_cast<size_t>(kQHeads) * max_attn_q * 4); !s.ok()) return s;
    if (auto s = alloc_into(impl->d_attn_l_acc, static_cast<size_t>(kQHeads) * max_attn_q * 4); !s.ok()) return s;
    if (auto s = alloc_into(impl->d_attn_alpha, static_cast<size_t>(kQHeads) * max_attn_q * 4); !s.ok()) return s;
  }

  std::unique_ptr<Qwen35CudaEngine> eng(new Qwen35CudaEngine(std::move(impl)));
  eng->kcfg_ = kcfg;
  return Result<std::unique_ptr<Qwen35CudaEngine>>(std::move(eng));
}

Status Qwen35CudaEngine::reset_slot_async(int slot_id) {
  if (slot_id < 0 || slot_id >= impl_->max_seqs) {
    return Status::Error(ErrorCode::InvalidArg, "slot_id out of range");
  }
  auto cs = static_cast<cudaStream_t>(ctx_->stream());
  const size_t gdn_stride = static_cast<size_t>(kLinHeads) * kLinDim * kLinDim * 4;
  const size_t conv_stride = static_cast<size_t>(6144) * 4 * 2;
  for (int i = 0; i < kGdnLayers; ++i) {
    cudaMemsetAsync(static_cast<uint8_t*>(impl_->gdn_states[i].ptr) + slot_id * gdn_stride, 0, gdn_stride, cs);
    cudaMemsetAsync(static_cast<uint8_t*>(impl_->conv_states[i].ptr) + slot_id * conv_stride, 0, conv_stride, cs);
  }
  return Status::Ok();
}

Status Qwen35CudaEngine::reset_slot(int slot_id) {
  if (auto s = reset_slot_async(slot_id); !s.ok()) return s;
  return ctx_->synchronize();
}

Status Qwen35CudaEngine::save_gdn_checkpoint(int slot_id, int ckpt_id) {
  if (slot_id < 0 || slot_id >= impl_->max_seqs || ckpt_id < 0 || ckpt_id >= impl_->num_gdn_ckpts) {
    return Status::Error(ErrorCode::InvalidArg, "save_gdn_checkpoint index out of range");
  }
  auto cs = static_cast<cudaStream_t>(ctx_->stream());
  const size_t gdn_stride = static_cast<size_t>(kLinHeads) * kLinDim * kLinDim * 4;
  const size_t conv_stride = static_cast<size_t>(6144) * 4 * 2;
  for (int i = 0; i < kGdnLayers; ++i) {
    cudaMemcpyAsync(static_cast<uint8_t*>(impl_->gdn_ckpts[i].ptr) + ckpt_id * gdn_stride,
                    static_cast<const uint8_t*>(impl_->gdn_states[i].ptr) + slot_id * gdn_stride,
                    gdn_stride, cudaMemcpyDeviceToDevice, cs);
    cudaMemcpyAsync(static_cast<uint8_t*>(impl_->conv_ckpts[i].ptr) + ckpt_id * conv_stride,
                    static_cast<const uint8_t*>(impl_->conv_states[i].ptr) + slot_id * conv_stride,
                    conv_stride, cudaMemcpyDeviceToDevice, cs);
  }
  return Status::Ok();
}

Status Qwen35CudaEngine::restore_gdn_checkpoint(int slot_id, int ckpt_id) {
  if (slot_id < 0 || slot_id >= impl_->max_seqs || ckpt_id < 0 || ckpt_id >= impl_->num_gdn_ckpts) {
    return Status::Error(ErrorCode::InvalidArg, "restore_gdn_checkpoint index out of range");
  }
  auto cs = static_cast<cudaStream_t>(ctx_->stream());
  const size_t gdn_stride = static_cast<size_t>(kLinHeads) * kLinDim * kLinDim * 4;
  const size_t conv_stride = static_cast<size_t>(6144) * 4 * 2;
  for (int i = 0; i < kGdnLayers; ++i) {
    cudaMemcpyAsync(static_cast<uint8_t*>(impl_->gdn_states[i].ptr) + slot_id * gdn_stride,
                    static_cast<const uint8_t*>(impl_->gdn_ckpts[i].ptr) + ckpt_id * gdn_stride,
                    gdn_stride, cudaMemcpyDeviceToDevice, cs);
    cudaMemcpyAsync(static_cast<uint8_t*>(impl_->conv_states[i].ptr) + slot_id * conv_stride,
                    static_cast<const uint8_t*>(impl_->conv_ckpts[i].ptr) + ckpt_id * conv_stride,
                    conv_stride, cudaMemcpyDeviceToDevice, cs);
  }
  return Status::Ok();
}

Status Qwen35CudaEngine::set_page_table(int slot_id, const std::vector<int32_t>& pages) {
  if (!impl_->is_paged || slot_id < 0 || slot_id >= impl_->max_seqs ||
      static_cast<int>(pages.size()) > impl_->max_pages_per_seq) {
    return Status::Error(ErrorCode::InvalidArg, "set_page_table out of range");
  }
  if (pages.empty()) return Status::Ok();
  auto cs = static_cast<cudaStream_t>(ctx_->stream());
  auto* dst = static_cast<int32_t*>(impl_->d_page_tables.ptr) + static_cast<size_t>(slot_id) * impl_->max_pages_per_seq;
  if (cudaMemcpyAsync(dst, pages.data(), pages.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cs) != cudaSuccess) {
    return Status::Error(ErrorCode::IoError, "cudaMemcpyAsync page_table failed");
  }
  return Status::Ok();
}

Status Qwen35CudaEngine::set_page_entry(int slot_id, int logical_page, int32_t physical_page) {
  if (!impl_->is_paged || slot_id < 0 || slot_id >= impl_->max_seqs ||
      logical_page < 0 || logical_page >= impl_->max_pages_per_seq) {
    return Status::Error(ErrorCode::InvalidArg, "set_page_entry out of range");
  }
  auto cs = static_cast<cudaStream_t>(ctx_->stream());
  auto* dst = static_cast<int32_t*>(impl_->d_page_tables.ptr) +
              static_cast<size_t>(slot_id) * impl_->max_pages_per_seq + logical_page;
  if (cudaMemcpyAsync(dst, &physical_page, sizeof(int32_t), cudaMemcpyHostToDevice, cs) != cudaSuccess) {
    return Status::Error(ErrorCode::IoError, "cudaMemcpyAsync page_entry failed");
  }
  return Status::Ok();
}

Status Qwen35CudaEngine::prefill(int slot_id, const std::vector<int32_t>& token_ids, int start_pos,
                                 bool compute_logits) {
  const int T = static_cast<int>(token_ids.size());
  if (T <= 0 || T > impl_->max_prefill_tokens) {
    return Status::Error(ErrorCode::InvalidArg, "prefill length out of bounds");
  }
  auto cs = static_cast<cudaStream_t>(ctx_->stream());
  cudaMemcpyAsync(impl_->d_tokens.ptr, token_ids.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
  cudaMemcpyAsync(impl_->d_slots.ptr, &slot_id, sizeof(int), cudaMemcpyHostToDevice, cs);
  cudaMemcpyAsync(impl_->d_positions.ptr, &start_pos, sizeof(int), cudaMemcpyHostToDevice, cs);
  impl_->run_forward_impl(1, T, /*is_prefill=*/true, compute_logits, kcfg_, nullptr, slot_id, start_pos);
  return ctx_->synchronize();
}

Status Qwen35CudaEngine::decode_batch(const std::vector<int>& slots,
                                      const std::vector<int32_t>& token_ids,
                                      const std::vector<int>& positions) {
  const int B = static_cast<int>(slots.size());
  if (B <= 0 || B > impl_->max_seqs) return Status::Error(ErrorCode::InvalidArg, "decode batch out of bounds");
  auto cs = static_cast<cudaStream_t>(ctx_->stream());
  cudaMemcpyAsync(impl_->d_tokens.ptr, token_ids.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
  cudaMemcpyAsync(impl_->d_slots.ptr, slots.data(), B * sizeof(int), cudaMemcpyHostToDevice, cs);
  cudaMemcpyAsync(impl_->d_positions.ptr, positions.data(), B * sizeof(int), cudaMemcpyHostToDevice, cs);

  if (kcfg_.use_cuda_graph) {
    auto it = impl_->decode_graphs.find(B);
    if (it == impl_->decode_graphs.end()) {
      // Warmup once eagerly before capture (required by cuBLASLt lazy workspace init).
      impl_->run_forward_impl(B, 1, /*is_prefill=*/false, /*compute_logits=*/true, kcfg_);
      ctx_->synchronize();
      CudaGraphExec g;
      auto st = g.capture(ctx_->stream(), [&]() {
        impl_->run_forward_impl(B, 1, /*is_prefill=*/false, /*compute_logits=*/true, kcfg_);
      });
      if (!st.ok()) return st;
      it = impl_->decode_graphs.emplace(B, std::move(g)).first;
      return Status::Ok();  // warmup already computed this step!
    }
    if (auto s = it->second.replay(ctx_->stream()); !s.ok()) return s;
  } else {
    impl_->run_forward_impl(B, 1, /*is_prefill=*/false, /*compute_logits=*/true, kcfg_);
  }
  return ctx_->synchronize();
}

Result<TopLogprobs> Qwen35CudaEngine::read_top_logprobs(int row_idx) const {
  std::vector<uint16_t> raw(kVocab);
  if (cudaMemcpy(raw.data(), static_cast<const uint8_t*>(impl_->d_logits.ptr) + static_cast<size_t>(row_idx) * kVocab * 2,
                 kVocab * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
    return Status::Error(ErrorCode::IoError, "cudaMemcpy logits failed");
  }
  std::vector<float> logits(kVocab);
  float max_v = -1e30f;
  for (int i = 0; i < kVocab; ++i) {
    bf16 bv;
    std::memcpy(&bv, &raw[i], 2);
    float v = __bfloat162float(bv);
    logits[i] = v;
    if (v > max_v) max_v = v;
  }
  double sum_exp = 0.0;
  for (int i = 0; i < kVocab; ++i) sum_exp += std::exp(static_cast<double>(logits[i] - max_v));
  const float lse = max_v + static_cast<float>(std::log(sum_exp));

  std::vector<int32_t> idx(kVocab);
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + 20, idx.end(),
                    [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });

  TopLogprobs out;
  out.next_token = idx[0];
  out.top_ids.assign(idx.begin(), idx.begin() + 20);
  out.top_logprobs.resize(20);
  for (int i = 0; i < 20; ++i) out.top_logprobs[i] = logits[idx[i]] - lse;
  return out;
}

Result<std::vector<int32_t>> Qwen35CudaEngine::read_argmax_batch(int B) const {
  std::vector<int32_t> ids(B);
  if (cudaMemcpy(ids.data(), impl_->d_argmax.ptr, B * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
    return Status::Error(ErrorCode::IoError, "cudaMemcpy argmax failed");
  }
  return ids;
}

double Qwen35CudaEngine::bench_decode_us(int B, int ctx_len, int iters, int warmup) {
  std::vector<int> slots(B), positions(B, ctx_len - 1);
  std::vector<int32_t> toks(B, 760);
  std::iota(slots.begin(), slots.end(), 0);
  // Ensure graph is captured before timing
  decode_batch(slots, toks, positions);
  auto cs = static_cast<cudaStream_t>(ctx_->stream());
  cudaMemcpyAsync(impl_->d_tokens.ptr, toks.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
  cudaMemcpyAsync(impl_->d_slots.ptr, slots.data(), B * sizeof(int), cudaMemcpyHostToDevice, cs);
  cudaMemcpyAsync(impl_->d_positions.ptr, positions.data(), B * sizeof(int), cudaMemcpyHostToDevice, cs);
  cudaStreamSynchronize(cs);

  if (kcfg_.use_cuda_graph) {
    const auto& g = impl_->decode_graphs.at(B);
    return ctx_->bench_us([&]() { g.replay(ctx_->stream()); }, iters, warmup, /*cold_l2=*/true);
  }
  return ctx_->bench_us(
      [&]() { impl_->run_forward_impl(B, 1, false, true, kcfg_); }, iters, warmup, /*cold_l2=*/true);
}

double Qwen35CudaEngine::bench_prefill_us(int L, int iters, int warmup) {
  std::vector<int32_t> toks(L, 760);
  int slot = 0, pos = 0;
  auto cs = static_cast<cudaStream_t>(ctx_->stream());
  cudaMemcpyAsync(impl_->d_tokens.ptr, toks.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
  cudaMemcpyAsync(impl_->d_slots.ptr, &slot, sizeof(int), cudaMemcpyHostToDevice, cs);
  cudaMemcpyAsync(impl_->d_positions.ptr, &pos, sizeof(int), cudaMemcpyHostToDevice, cs);
  cudaStreamSynchronize(cs);
  return ctx_->bench_us(
      [&]() { impl_->run_forward_impl(1, L, true, true, kcfg_); }, iters, warmup, /*cold_l2=*/true);
}

OpBreakdown Qwen35CudaEngine::profile_decode_ops(int B, int ctx_len) {
  std::vector<int> slots(B), positions(B, ctx_len - 1);
  std::vector<int32_t> toks(B, 760);
  std::iota(slots.begin(), slots.end(), 0);
  auto cs = static_cast<cudaStream_t>(ctx_->stream());
  cudaMemcpyAsync(impl_->d_tokens.ptr, toks.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
  cudaMemcpyAsync(impl_->d_slots.ptr, slots.data(), B * sizeof(int), cudaMemcpyHostToDevice, cs);
  cudaMemcpyAsync(impl_->d_positions.ptr, positions.data(), B * sizeof(int), cudaMemcpyHostToDevice, cs);
  // Warmup
  impl_->run_forward_impl(B, 1, false, true, kcfg_);
  ctx_->synchronize();
  ctx_->flush_l2();
  OpBreakdown out;
  impl_->run_forward_impl(B, 1, false, true, kcfg_, &out);
  return out;
}

OpBreakdown Qwen35CudaEngine::profile_prefill_ops(int L) {
  std::vector<int32_t> toks(L, 760);
  int slot = 0, pos = 0;
  auto cs = static_cast<cudaStream_t>(ctx_->stream());
  cudaMemcpyAsync(impl_->d_tokens.ptr, toks.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
  cudaMemcpyAsync(impl_->d_slots.ptr, &slot, sizeof(int), cudaMemcpyHostToDevice, cs);
  cudaMemcpyAsync(impl_->d_positions.ptr, &pos, sizeof(int), cudaMemcpyHostToDevice, cs);
  impl_->run_forward_impl(1, L, true, true, kcfg_, nullptr, 0);
  ctx_->synchronize();
  ctx_->flush_l2();
  OpBreakdown out;
  impl_->run_forward_impl(1, L, true, true, kcfg_, &out, 0);
  return out;
}

}  // namespace finfer::cuda
