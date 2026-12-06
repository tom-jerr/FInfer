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

// Causal Conv1d (kernel=4, C=6144) for prefill of 1 sequence (slots[0]) of length T, updating conv_state[slot, C, 4].
__global__ void k_conv1d_silu_prefill(const bf16* qkv_in, const bf16* conv_w, bf16* conv_state_all,
                                      const int* slots, bf16* qkv_out, int T, int C) {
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
    float x = __bfloat162float(qkv_in[static_cast<size_t>(t) * C + c]);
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
                                     const int* slots, bf16* qkv_out, int B, int C) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * C) return;
  int b = idx / C;
  int c = idx % C;
  int slot = slots[b];
  bf16* st = conv_state_all + (static_cast<size_t>(slot) * C + c) * 4;
  float s0 = __bfloat162float(st[1]);
  float s1 = __bfloat162float(st[2]);
  float s2 = __bfloat162float(st[3]);
  float x = __bfloat162float(qkv_in[idx]);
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
                                            bf16* out, int B, int T, int H, int D) {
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

    float a = __bfloat162float(ab_in[seq_tok * 2 * H + h]);
    float bv = __bfloat162float(ab_in[seq_tok * 2 * H + H + h]);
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

// Fast 1-warp (32 threads x 4 elems = 128) GDN RMSNormGated: zero __syncthreads(), float4/uint2 loads.
__global__ void k_rmsnorm_gated_warp(const bf16* x, const bf16* z, const float* w, bf16* out,
                                     int T_heads, float eps) {
  int row = blockIdx.x;
  if (row >= T_heads) return;
  int lane = threadIdx.x;  // 0..31
  const uint2* x4 = reinterpret_cast<const uint2*>(x + static_cast<size_t>(row) * 128);
  const uint2* z4 = reinterpret_cast<const uint2*>(z + static_cast<size_t>(row) * 128);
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
// apply partial RoPE (first 64 of 256 dims, theta=1e7), and write K, V into kv_cache[slot, max_ctx, 2, 256].
__global__ void k_attn_prep_rope_kv(const bf16* qg_in, const bf16* kv_in, const bf16* q_norm_w,
                                    const bf16* k_norm_w, const int* slots, const int* positions,
                                    bf16* q_out, bf16* gate_out, bf16* k_cache, bf16* v_cache,
                                    int B, int T, int max_ctx, float eps) {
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
    // Q head h_idx: qg_in layout [seq_tok, 8, 512] -> q is [0..255], gate is [256..511]
    const bf16* src = qg_in + (static_cast<size_t>(seq_tok) * 8 + h_idx) * 512;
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
    // KV head kvh = h_idx - 8 in {0, 1}; kv_in is [seq_tok, 1024] = [K(512), V(512)]
    int kvh = h_idx - 8;
    const bf16* k_src = kv_in + static_cast<size_t>(seq_tok) * 1024 + kvh * 256;
    const bf16* v_src = kv_in + static_cast<size_t>(seq_tok) * 1024 + 512 + kvh * 256;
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
    size_t dst_off = ((static_cast<size_t>(slot) * max_ctx + pos) * 2 + kvh) * 256 + d;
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

// OPTIMIZED vectorized BF16x8 GEMV for small-batch lm_head (B <= 4, N = 248320, K = 1024):
// 1 warp per output row, 4 warps per block = 4 rows/block; coalesced 128-bit (uint4) weight loads!
__global__ void k_lm_head_vec_gemv(const bf16* x, const bf16* w, bf16* y, int B, int N, int K) {
  int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  int row = warp_global % N;
  int b = warp_global / N;
  if (b >= B || row >= N) return;

  const uint4* x8 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(b) * K);
  const uint4* w8 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * K);
  // K = 1024 -> 128 uint4 loads -> 4 uint4 loads per lane!
  const int K8 = K / 8;
  float acc = 0.0f;
#pragma unroll
  for (int i = lane; i < K8; i += 32) {
    uint4 xv = x8[i], wv = w8[i];
    const bf16* xb = reinterpret_cast<const bf16*>(&xv);
    const bf16* wb = reinterpret_cast<const bf16*>(&wv);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      acc += __bfloat162float(xb[k]) * __bfloat162float(wb[k]);
    }
  }
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
  if (lane == 0) y[static_cast<size_t>(b) * N + row] = __float2bfloat16(acc);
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

}  // namespace

struct Qwen35CudaEngine::Impl {
  struct LayerWeights {
    bool is_full = false;
    CudaBuffer in_norm, post_norm, gate_up, down;
    // Full attn
    CudaBuffer q_proj, kv_proj, o_proj, q_norm, k_norm;
    // GDN
    CudaBuffer in_qkv, in_z, in_ab, conv_w, A_log, dt_bias, gdn_norm, out_proj;
  };

  std::unique_ptr<CudaContext> ctx;
  int max_seqs = 32;
  int max_ctx = 4096;
  int max_prefill_tokens = 2048;

  CudaBuffer embed_w, final_norm_w;
  std::vector<LayerWeights> layers;

  // Persistent state pools
  std::vector<CudaBuffer> k_caches;     // [6][max_seqs, max_ctx, 2, 256] bf16
  std::vector<CudaBuffer> v_caches;     // [6][max_seqs, max_ctx, 2, 256] bf16
  std::vector<CudaBuffer> gdn_states;   // [18][max_seqs, 16, 128, 128] fp32
  std::vector<CudaBuffer> conv_states;  // [18][max_seqs, 6144, 4] bf16

  // Fixed workspaces & device step inputs (stable addresses for CUDA Graph capture!)
  CudaBuffer d_tokens, d_slots, d_positions, d_argmax;
  CudaBuffer d_x, d_h, d_qkv, d_qkv_conv, d_z, d_ab, d_decay, d_beta, d_attn_out, d_attn_proj;
  CudaBuffer d_qg, d_kv, d_q_rope, d_gate, d_gu, d_silu, d_mlp_out, d_logits;
  CudaBuffer d_attn_partial_o, d_attn_partial_ml, d_argmax_val, d_argmax_idx;

  std::map<int, CudaGraphExec> decode_graphs;

  void run_forward_impl(int B, int T, bool is_prefill, bool compute_logits,
                        const Qwen35KernelConfig& cfg, OpBreakdown* prof = nullptr) {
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
        timed("attn_q_proj", [&]() {
          ctx->gemm_bf16_tn(d_h.ptr, lw.q_proj.ptr, d_qg.ptr, BT, 4096, kH);
        });
        timed("attn_kv_proj", [&]() {
          ctx->gemm_bf16_tn(d_h.ptr, lw.kv_proj.ptr, d_kv.ptr, BT, 1024, kH);
        });
        timed("attn_prep_rope_kv", [&]() {
          k_attn_prep_rope_kv<<<BT * 10, 256, 0, cs>>>(
              static_cast<const bf16*>(d_qg.ptr), static_cast<const bf16*>(d_kv.ptr),
              static_cast<const bf16*>(lw.q_norm.ptr), static_cast<const bf16*>(lw.k_norm.ptr),
              static_cast<const int*>(d_slots.ptr), static_cast<const int*>(d_positions.ptr),
              static_cast<bf16*>(d_q_rope.ptr), static_cast<bf16*>(d_gate.ptr),
              static_cast<bf16*>(k_caches[fi].ptr), static_cast<bf16*>(v_caches[fi].ptr),
              B, T, max_ctx, 1e-6f);
        });
        if (cfg.attn_split_kv) {
          timed("attn_gqa_splitkv", [&]() {
            if (is_prefill) {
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
          ctx->gemm_bf16_tn(d_attn_out.ptr, lw.o_proj.ptr, d_attn_proj.ptr, BT, kH, 2048);
        });
        ++fi;
      } else {
        timed("gdn_in_qkv", [&]() {
          ctx->gemm_bf16_tn(d_h.ptr, lw.in_qkv.ptr, d_qkv.ptr, BT, 6144, kH);
        });
        timed("gdn_in_z", [&]() {
          ctx->gemm_bf16_tn(d_h.ptr, lw.in_z.ptr, d_z.ptr, BT, 2048, kH);
        });
        timed("gdn_in_ab", [&]() {
          ctx->gemm_bf16_tn(d_h.ptr, lw.in_ab.ptr, d_ab.ptr, BT, 32, kH);
        });
        timed("gdn_conv1d", [&]() {
          if (is_prefill) {
            k_conv1d_silu_prefill<<<(6144 + 255) / 256, 256, 0, cs>>>(
                static_cast<const bf16*>(d_qkv.ptr), static_cast<const bf16*>(lw.conv_w.ptr),
                static_cast<bf16*>(conv_states[gi].ptr), static_cast<const int*>(d_slots.ptr),
                static_cast<bf16*>(d_qkv_conv.ptr), T, 6144);
          } else {
            k_conv1d_silu_decode<<<(B * 6144 + 255) / 256, 256, 0, cs>>>(
                static_cast<const bf16*>(d_qkv.ptr), static_cast<const bf16*>(lw.conv_w.ptr),
                static_cast<bf16*>(conv_states[gi].ptr), static_cast<const int*>(d_slots.ptr),
                static_cast<bf16*>(d_qkv_conv.ptr), B, 6144);
          }
        });
        if (cfg.gdn_smem_splitv) {
          timed("gdn_smem_splitv", [&]() {
            k_gdn_recurrent_smem_splitv<<<B * kLinHeads * 4, 32, 0, cs>>>(
                static_cast<const bf16*>(d_qkv_conv.ptr), static_cast<const bf16*>(d_ab.ptr),
                static_cast<const float*>(lw.A_log.ptr), static_cast<const bf16*>(lw.dt_bias.ptr),
                static_cast<float*>(gdn_states[gi].ptr), static_cast<const int*>(d_slots.ptr),
                static_cast<bf16*>(d_attn_out.ptr), B, T, kLinHeads, kLinDim);
          });
          timed("gdn_norm_warp", [&]() {
            k_rmsnorm_gated_warp<<<BT * kLinHeads, 32, 0, cs>>>(
                static_cast<const bf16*>(d_attn_out.ptr), static_cast<const bf16*>(d_z.ptr),
                static_cast<const float*>(lw.gdn_norm.ptr), static_cast<bf16*>(d_attn_out.ptr),
                BT * kLinHeads, 1e-6f);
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
          ctx->gemm_bf16_tn(d_attn_out.ptr, lw.out_proj.ptr, d_attn_proj.ptr, BT, kH, 2048);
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
        ctx->gemm_bf16_tn(d_h.ptr, lw.gate_up.ptr, d_gu.ptr, BT, kInter * 2, kH);
      });
      timed("mlp_silu_mul", [&]() {
        k_silu_mul<<<(BT * kInter + 255) / 256, 256, 0, cs>>>(
            static_cast<const bf16*>(d_gu.ptr), static_cast<bf16*>(d_silu.ptr), BT, kInter);
      });
      timed("mlp_down", [&]() {
        ctx->gemm_bf16_tn(d_silu.ptr, lw.down.ptr, d_mlp_out.ptr, BT, kH, kInter);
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
        // When-bucket dispatch: custom uint4 GEMV wins at rows_out==1; cuBLAS Tensor Cores win for rows_out>=2.
        if (cfg.lm_head_vec_gemv && rows_out == 1) {
          k_lm_head_vec_gemv<<<(kVocab + 3) / 4, 128, 0, cs>>>(
              last_h, static_cast<const bf16*>(embed_w.ptr), static_cast<bf16*>(d_logits.ptr),
              1, kVocab, kH);
        } else {
          ctx->gemm_bf16_tn(last_h, embed_w.ptr, d_logits.ptr, rows_out, kVocab, kH);
        }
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
    Qwen35KernelConfig kcfg) {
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
      if (auto s = upload_tensor(sf, p + "self_attn.q_proj.weight", lw.q_proj); !s.ok()) return s;
      if (auto s = upload_concat2(sf, p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight", lw.kv_proj); !s.ok()) return s;
      if (auto s = upload_tensor(sf, p + "self_attn.o_proj.weight", lw.o_proj); !s.ok()) return s;
      if (auto s = upload_tensor(sf, p + "self_attn.q_norm.weight", lw.q_norm); !s.ok()) return s;
      if (auto s = upload_tensor(sf, p + "self_attn.k_norm.weight", lw.k_norm); !s.ok()) return s;
    } else {
      if (auto s = upload_tensor(sf, p + "linear_attn.in_proj_qkv.weight", lw.in_qkv); !s.ok()) return s;
      if (auto s = upload_tensor(sf, p + "linear_attn.in_proj_z.weight", lw.in_z); !s.ok()) return s;
      if (auto s = upload_concat2(sf, p + "linear_attn.in_proj_a.weight", p + "linear_attn.in_proj_b.weight", lw.in_ab); !s.ok()) return s;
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
    size_t kv_bytes = static_cast<size_t>(max_seqs) * max_ctx * kKvHeads * kHeadDim * 2;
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
  if (auto s = alloc_into(impl->d_attn_partial_o, static_cast<size_t>(max_seqs) * kQHeads * 8 * kHeadDim * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_attn_partial_ml, static_cast<size_t>(max_seqs) * kQHeads * 8 * 2 * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_argmax_val, static_cast<size_t>(max_seqs) * kArgmaxBlocks * 4); !s.ok()) return s;
  if (auto s = alloc_into(impl->d_argmax_idx, static_cast<size_t>(max_seqs) * kArgmaxBlocks * 4); !s.ok()) return s;

  std::unique_ptr<Qwen35CudaEngine> eng(new Qwen35CudaEngine(std::move(impl)));
  eng->kcfg_ = kcfg;
  return Result<std::unique_ptr<Qwen35CudaEngine>>(std::move(eng));
}

Status Qwen35CudaEngine::reset_slot(int slot_id) {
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
  return ctx_->synchronize();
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
  impl_->run_forward_impl(1, T, /*is_prefill=*/true, compute_logits, kcfg_);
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

}  // namespace finfer::cuda
