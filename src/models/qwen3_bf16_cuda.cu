#include "finfer/models/qwen3_bf16_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fstream>
#include <limits>
#include <mma.h>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <vector>

#include "finfer/core/json.hpp"
#include "finfer/runtime/safetensors.hpp"

namespace finfer::cuda {
namespace {

using bf16 = __nv_bfloat16;

#define Q3BF_CUDA_CHECK(call)                                                              \
  do {                                                                                     \
    cudaError_t err__ = (call);                                                            \
    if (err__ != cudaSuccess) {                                                            \
      return Status::Error(ErrorCode::IoError,                                             \
                           std::string(#call) + ": " + cudaGetErrorString(err__));         \
    }                                                                                      \
  } while (0)

// ============================================================================
// Core Elementwise / Norm / RoPE / SwiGLU Kernels (Pure BF16)
// ============================================================================

__global__ void k_q3bf16_embed_lookup(const int32_t* token_ids, const bf16* embed_w,
                                      bf16* out, int T, int H) {
  int t = blockIdx.x;
  if (t >= T) return;
  int tid = token_ids[t];
  const uint4* src = reinterpret_cast<const uint4*>(embed_w + static_cast<size_t>(tid) * H);
  uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * H);
  int vecs = H / 8;
  for (int i = threadIdx.x; i < vecs; i += blockDim.x) dst[i] = src[i];
}

__global__ void k_q3bf16_extract_last_row(const bf16* x, bf16* last_x, int T, int H) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < H) last_x[i] = x[static_cast<size_t>(T - 1) * H + i];
}

// Vectorized RMSNorm: out[t, i] = x[t, i] * rsqrt(mean(x^2) + eps) * w[i]
// Grid: (T,), Block: (128,)
__global__ void k_q3bf16_rmsnorm(const bf16* x, const bf16* norm_w, bf16* out,
                                 int T, int H, float eps) {
  int t = blockIdx.x;
  if (t >= T) return;
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int num_warps = blockDim.x >> 5;
  const bf16* row = x + static_cast<size_t>(t) * H;
  bf16* dst = out + static_cast<size_t>(t) * H;

  float sum_sq = 0.0f;
  for (int i = threadIdx.x * 2; i < H; i += blockDim.x * 2) {
    float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + i));
    sum_sq += v.x * v.x + v.y * v.y;
  }
  __shared__ float smem[16];
  for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
  if (lane == 0) smem[warp] = sum_sq;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < num_warps) ? smem[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  float inv_rms = smem[0];

  for (int i = threadIdx.x * 2; i < H; i += blockDim.x * 2) {
    float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + i));
    float2 w = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm_w + i));
    *reinterpret_cast<__nv_bfloat162*>(dst + i) = __floats2bfloat162_rn(v.x * inv_rms * w.x, v.y * inv_rms * w.y);
  }
}

// Vectorized SwiGLU: out[t, i] = silu(gate[t, i]) * up[t, i]
// gate_up is [T, 2 * Inter]. Grid: (T,), Block: (256,)
__global__ void k_q3bf16_swiglu(const bf16* gate_up, bf16* out, int T, int Inter) {
  int t = blockIdx.x;
  if (t >= T) return;
  const bf16* gate = gate_up + static_cast<size_t>(t) * (2 * Inter);
  const bf16* up = gate + Inter;
  bf16* dst = out + static_cast<size_t>(t) * Inter;

  for (int i = threadIdx.x * 2; i < Inter; i += blockDim.x * 2) {
    float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + i));
    float2 u = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(up + i));
    float y0 = (g.x / (1.0f + expf(-g.x))) * u.x;
    float y1 = (g.y / (1.0f + expf(-g.y))) * u.y;
    *reinterpret_cast<__nv_bfloat162*>(dst + i) = __floats2bfloat162_rn(y0, y1);
  }
}

// In-warp NeoX RoPE for head_dim = 128 (4 consecutive dims/lane)
__device__ __forceinline__ void apply_neox_rope_warp(float& v0, float& v1, float& v2, float& v3,
                                                     int lane, int pos, float rope_theta) {
  int partner = lane ^ 16;
  float p0 = __shfl_sync(0xffffffff, v0, partner);
  float p1 = __shfl_sync(0xffffffff, v1, partner);
  float p2 = __shfl_sync(0xffffffff, v2, partner);
  float p3 = __shfl_sync(0xffffffff, v3, partner);

  bool is_second = (lane >= 16);
  int base_pair = (lane & 15) * 4;
  float x[4] = {v0, v1, v2, v3};
  float p[4] = {p0, p1, p2, p3};
  float y[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    int idx = base_pair + k;
    float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(idx) / 128.0f);
    float ang = static_cast<float>(pos) * inv_freq;
    float c = cosf(ang);
    float s = sinf(ang);
    y[k] = is_second ? (x[k] * c + p[k] * s) : (x[k] * c - p[k] * s);
  }
  v0 = y[0]; v1 = y[1]; v2 = y[2]; v3 = y[3];
}

// ============================================================================
// Paged BF16 KV Cache Layout:
// kv_data: [num_pages, kLayers=28, 2 (K=0,V=1), kKvHeads=8, kPageSize=64, 128]
// ============================================================================
__device__ __forceinline__ size_t bf16_kv_offset(int phys_page, int layer, int kv_kind, int head,
                                                 int tok_in_page, int dim) {
  return (((((static_cast<size_t>(phys_page) * 28 + layer) * 2 + kv_kind) * 8 + head) * 64 +
           tok_in_page) *
          128) +
         dim;
}

// Prefill fused QK-Norm + RoPE + Direct Paged BF16 KV Store!
// Grid: (T, 16 Q heads + 8 KV heads = 24), Block: (32,)
__global__ void k_q3bf16_qknorm_rope_kv_prefill(const bf16* qkv, const bf16* q_norm_w, const bf16* k_norm_w,
                                                bf16* q_out, bf16* kv_data,
                                                const int32_t* page_table_slot,
                                                int layer, int start_pos, int T,
                                                float eps, float rope_theta) {
  int t = blockIdx.x;
  int h_all = blockIdx.y;
  int lane = threadIdx.x;
  if (t >= T) return;

  constexpr int kQDim = 2048;
  constexpr int kKvDim = 1024;
  constexpr int kQkvDim = 4096;
  const bf16* row = qkv + static_cast<size_t>(t) * kQkvDim;
  int pos = start_pos + t;
  int d0 = lane * 4;

  if (h_all < 16) {
    int h = h_all;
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

    bf16* dst = q_out + (static_cast<size_t>(t) * 16 + h) * 128 + d0;
    dst[0] = __float2bfloat16(v0);
    dst[1] = __float2bfloat16(v1);
    dst[2] = __float2bfloat16(v2);
    dst[3] = __float2bfloat16(v3);
  } else {
    int h = h_all - 16;
    int log_page = pos >> 6;
    int phys_page = page_table_slot[log_page];
    int tok_in_page = pos & 63;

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

    bf16* k_dst = kv_data + bf16_kv_offset(phys_page, layer, 0, h, tok_in_page, d0);
    k_dst[0] = __float2bfloat16(k0);
    k_dst[1] = __float2bfloat16(k1);
    k_dst[2] = __float2bfloat16(k2);
    k_dst[3] = __float2bfloat16(k3);

    const uint2* v_src = reinterpret_cast<const uint2*>(row + kQDim + kKvDim + h * 128 + d0);
    uint2* v_dst = reinterpret_cast<uint2*>(kv_data + bf16_kv_offset(phys_page, layer, 1, h, tok_in_page, d0));
    *v_dst = *v_src;
  }
}

// Batched decode fused QK-Norm + RoPE + Direct Paged BF16 KV Store!
// Grid: (B, 24), Block: (32,)
__global__ void k_q3bf16_qknorm_rope_kv_decode(const bf16* qkv, const bf16* q_norm_w, const bf16* k_norm_w,
                                               bf16* q_out, bf16* kv_data,
                                               const int* slots, const int* positions,
                                               const int32_t* page_tables, int max_pages_per_slot,
                                               int layer, int B, float eps, float rope_theta) {
  int b = blockIdx.x;
  int h_all = blockIdx.y;
  int lane = threadIdx.x;
  if (b >= B) return;

  constexpr int kQDim = 2048;
  constexpr int kKvDim = 1024;
  constexpr int kQkvDim = 4096;
  const bf16* row = qkv + static_cast<size_t>(b) * kQkvDim;
  int pos = positions[b];
  int d0 = lane * 4;

  if (h_all < 16) {
    int h = h_all;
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

    bf16* k_dst = kv_data + bf16_kv_offset(phys_page, layer, 0, h, tok_in_page, d0);
    k_dst[0] = __float2bfloat16(k0);
    k_dst[1] = __float2bfloat16(k1);
    k_dst[2] = __float2bfloat16(k2);
    k_dst[3] = __float2bfloat16(k3);

    const uint2* v_src = reinterpret_cast<const uint2*>(row + kQDim + kKvDim + h * 128 + d0);
    uint2* v_dst = reinterpret_cast<uint2*>(kv_data + bf16_kv_offset(phys_page, layer, 1, h, tok_in_page, d0));
    *v_dst = *v_src;
  }
}

// ============================================================================
// SM89 Tensor Core FlashAttention for Paged BF16 KV Cache!
// Tile: 32 query tokens x 2 GQA heads = 64 queries (4 warps x 16), Bc = 16 KV tokens.
// O[8] and Q[8] stay permanently in registers; SMEM = 30.2 KiB -> 3 blocks/SM!
// ============================================================================
struct alignas(16) Bf16TcAttnSmem {
  union {
    half s_q_h[4][16][128];    // 16384 B (only used during Step 1 to load qa_reg!)
    struct {
      half s_k_h[16][128];     // 4096 B
      half s_v_h[16][128];     // 4096 B
      float s_tmp[4][16][16];  // 4096 B
      half s_p_h[4][16][16];   // 2048 B
    } loop;                    // 14336 B (reuses s_q_h storage -> drops SMEM from 30.8 KiB to 16.8 KiB!)
  } u;
  float s_m[4][16];            // 256 B
  float s_l[4][16];            // 256 B
  float s_alpha[4][16];        // 256 B
};

__global__ void k_q3bf16_attn_prefill_tc(const bf16* q_buf, const bf16* kv_data,
                                         const int32_t* page_table_slot, bf16* out_buf,
                                         int layer, int start_pos, int T) {
  namespace wmma = nvcuda::wmma;
  extern __shared__ uint8_t smem_raw[];
  Bf16TcAttnSmem& sm = *reinterpret_cast<Bf16TcAttnSmem*>(smem_raw);

  const int t_base = blockIdx.x * 32;
  const int kvh = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int gqa_sub = warp >> 1;
  const int q_half = warp & 1;
  const int qh = kvh * 2 + gqa_sub;
  const int warp_t_base = t_base + q_half * 16;
  const int max_kv_len = start_pos + min(t_base + 32, T);
  constexpr float kAttnScale = 0.08838834764831845f;

  // Step 1: Load 16x128 BF16 Q -> FP16 into SMEM, then pin into WMMA register fragments qa_reg[0..7]
  const int d0 = lane * 4;
  for (int r = 0; r < 16; ++r) {
    int t = warp_t_base + r;
    if (t < T) {
      const bf16* qp = q_buf + (static_cast<size_t>(t) * 16 + qh) * 128 + d0;
      half2* hdst = reinterpret_cast<half2*>(&sm.u.s_q_h[warp][r][d0]);
      hdst[0] = __floats2half2_rn(__bfloat162float(qp[0]) * kAttnScale, __bfloat162float(qp[1]) * kAttnScale);
      hdst[1] = __floats2half2_rn(__bfloat162float(qp[2]) * kAttnScale, __bfloat162float(qp[3]) * kAttnScale);
    } else {
      uint2* hdst = reinterpret_cast<uint2*>(&sm.u.s_q_h[warp][r][d0]);
      *hdst = make_uint2(0, 0);
    }
  }
  if (lane < 16) {
    sm.s_m[warp][lane] = -1e30f;
    sm.s_l[warp][lane] = 0.0f;
  }

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc[8];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) wmma::fill_fragment(o_acc[nt], 0.0f);

  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa_reg[8];
  __syncwarp();
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    wmma::load_matrix_sync(qa_reg[kt], &sm.u.s_q_h[warp][0][kt * 16], 128);
  }
  __syncthreads();

  const int r0_acc = lane >> 2;
  const int r1_acc = r0_acc + 8;
  const int warp_max_kv_len = start_pos + min(warp_t_base + 16, T);
  const bool warp_active = (warp_t_base < T);

  // Step 2: Stream over 16-token KV blocks
  for (int blk_base = 0; blk_base < max_kv_len; blk_base += 16) {
    const int log_page = blk_base >> 6;
    const int phys_page = page_table_slot[log_page];
    const int page_tok0 = blk_base & 63;
    const int blk_end = min(blk_base + 16, max_kv_len);
    const int blk_cnt = blk_end - blk_base;

    // 128 threads cooperatively load 16 x 128 BF16 K & V (16 elements = 2 uint4s per thread!)
    const int kv_tok = tid >> 3;         // 0..15
    const int kv_d0 = (tid & 7) * 16;    // 0, 16, ..., 112
    if (kv_tok < blk_cnt) {
      const bf16* k_src = kv_data + bf16_kv_offset(phys_page, layer, 0, kvh, page_tok0 + kv_tok, kv_d0);
      const bf16* v_src = kv_data + bf16_kv_offset(phys_page, layer, 1, kvh, page_tok0 + kv_tok, kv_d0);
      const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(k_src);
      const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(v_src);
      half2* kdst = reinterpret_cast<half2*>(&sm.u.loop.s_k_h[kv_tok][kv_d0]);
      half2* vdst = reinterpret_cast<half2*>(&sm.u.loop.s_v_h[kv_tok][kv_d0]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float2 kf = __bfloat1622float2(k2[i]);
        kdst[i] = __floats2half2_rn(kf.x, kf.y);
        float2 vf = __bfloat1622float2(v2[i]);
        vdst[i] = __floats2half2_rn(vf.x, vf.y);
      }
    } else {
      int4* kdst4 = reinterpret_cast<int4*>(&sm.u.loop.s_k_h[kv_tok][kv_d0]);
      int4* vdst4 = reinterpret_cast<int4*>(&sm.u.loop.s_v_h[kv_tok][kv_d0]);
      kdst4[0] = make_int4(0, 0, 0, 0); kdst4[1] = make_int4(0, 0, 0, 0);
      vdst4[0] = make_int4(0, 0, 0, 0); vdst4[1] = make_int4(0, 0, 0, 0);
    }
    __syncthreads();

    if (warp_active && blk_base < warp_max_kv_len) {
      // 2a. FP16 Tensor Core Q @ K^T -> FP32 scores
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
      wmma::fill_fragment(s_acc, 0.0f);
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        wmma::load_matrix_sync(kb, &sm.u.loop.s_k_h[0][kt * 16], 128);
        wmma::mma_sync(s_acc, qa_reg[kt], kb, s_acc);
      }
      wmma::store_matrix_sync(&sm.u.loop.s_tmp[warp][0][0], s_acc, 16, wmma::mem_row_major);
      __syncwarp();

      // 2b. Full-warp (32-lane) non-divergent online softmax
      const int r = lane >> 1;
      const int half_c = lane & 1;
      const int c_off = half_c * 8;
      const int t = warp_t_base + r;
      const int my_kv_len = (t < T) ? (start_pos + t + 1) : 0;
      const int valid_c = max(0, min(blk_cnt, my_kv_len - blk_base));

      float s_loc[8];
      float m_loc = -1e30f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int c = c_off + k;
        if (c < valid_c) {
          float v = sm.u.loop.s_tmp[warp][r][c];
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
        sm.u.loop.s_p_h[warp][r][c] = __float2half(p);
      }
      float l_tile = l_loc + __shfl_xor_sync(0xffffffff, l_loc, 1);
      if (half_c == 0) {
        sm.s_m[warp][r] = m_new;
        sm.s_l[warp][r] = sm.s_l[warp][r] * alpha + ((valid_c > 0) ? l_tile : 0.0f);
        sm.s_alpha[warp][r] = alpha;
      }
      __syncwarp();

      // 2c. In-register rescale + FP16 Tensor Core P @ V directly into o_acc[0..7]
      const float a0 = sm.s_alpha[warp][r0_acc];
      const float a1 = sm.s_alpha[warp][r1_acc];
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
      wmma::load_matrix_sync(pa, &sm.u.loop.s_p_h[warp][0][0], 16);
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt].x[0] *= a0; o_acc[nt].x[1] *= a0; o_acc[nt].x[4] *= a0; o_acc[nt].x[5] *= a0;
        o_acc[nt].x[2] *= a1; o_acc[nt].x[3] *= a1; o_acc[nt].x[6] *= a1; o_acc[nt].x[7] *= a1;
        wmma::load_matrix_sync(vb, &sm.u.loop.s_v_h[0][nt * 16], 128);
        wmma::mma_sync(o_acc[nt], pa, vb, o_acc[nt]);
      }
    }
    __syncthreads();
  }

  // Step 3: Normalize & store BF16 output
  if (warp_active) {
    const float inv_l0 = 1.0f / fmaxf(sm.s_l[warp][r0_acc], 1e-12f);
    const float inv_l1 = 1.0f / fmaxf(sm.s_l[warp][r1_acc], 1e-12f);
    float* stage = &sm.u.loop.s_tmp[warp][0][0];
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

// Scalar fallback for tiny prefill chunks (T < 16)
__global__ void k_q3bf16_attn_prefill_small(const bf16* q_buf, const bf16* kv_data,
                                            const int32_t* page_table_slot, bf16* out_buf,
                                            int layer, int start_pos, int T) {
  int t = blockIdx.x;
  int qh = blockIdx.y;
  int lane = threadIdx.x;
  if (t >= T) return;

  int kvh = qh >> 1;
  int d0 = lane * 4;
  int kv_len = start_pos + t + 1;
  constexpr float kAttnScale = 0.08838834764831845f;

  const bf16* qp = q_buf + (static_cast<size_t>(t) * 16 + qh) * 128 + d0;
  float q0 = __bfloat162float(qp[0]) * kAttnScale;
  float q1 = __bfloat162float(qp[1]) * kAttnScale;
  float q2 = __bfloat162float(qp[2]) * kAttnScale;
  float q3 = __bfloat162float(qp[3]) * kAttnScale;

  float m_max = -1e30f, l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  for (int p = 0; p < kv_len; ++p) {
    int phys_page = page_table_slot[p >> 6];
    int tip = p & 63;
    const __nv_bfloat162* kp =
        reinterpret_cast<const __nv_bfloat162*>(kv_data + bf16_kv_offset(phys_page, layer, 0, kvh, tip, d0));
    float2 k01 = __bfloat1622float2(kp[0]);
    float2 k23 = __bfloat1622float2(kp[1]);
    float dot = q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y;
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
    float m_new = fmaxf(m_max, dot);
    float alpha = expf(m_max - m_new);
    float w = expf(dot - m_new);
    l_sum = l_sum * alpha + w;
    m_max = m_new;

    const __nv_bfloat162* vp =
        reinterpret_cast<const __nv_bfloat162*>(kv_data + bf16_kv_offset(phys_page, layer, 1, kvh, tip, d0));
    float2 v01 = __bfloat1622float2(vp[0]);
    float2 v23 = __bfloat1622float2(vp[1]);
    o0 = o0 * alpha + w * v01.x;
    o1 = o1 * alpha + w * v01.y;
    o2 = o2 * alpha + w * v23.x;
    o3 = o3 * alpha + w * v23.y;
  }
  float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
  bf16* dst = out_buf + (static_cast<size_t>(t) * 16 + qh) * 128 + d0;
  dst[0] = __float2bfloat16(o0 * inv_l);
  dst[1] = __float2bfloat16(o1 * inv_l);
  dst[2] = __float2bfloat16(o2 * inv_l);
  dst[3] = __float2bfloat16(o3 * inv_l);
}

// ============================================================================
// Split-KV BF16 Flash-Decoding with GQA-2x KV Reuse!
// Grid: (kDecodeSplits=16, 8 KV heads, B), Block: (32,)
// ============================================================================
constexpr int kBf16DecodeSplits = 16;

__global__ void k_q3bf16_split_kv_decode_s1(const bf16* q_buf, const bf16* kv_data,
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
  int blks_per_sp = (n_blks + kBf16DecodeSplits - 1) / kBf16DecodeSplits;
  int b_start = sp * blks_per_sp;
  int b_end = min(n_blks, b_start + blks_per_sp);

  size_t meta0 = (static_cast<size_t>(b) * 16 + qh0) * kBf16DecodeSplits + sp;
  size_t meta1 = (static_cast<size_t>(b) * 16 + qh1) * kBf16DecodeSplits + sp;
  if (b_start >= b_end) {
    if (lane == 0) {
      part_m[meta0] = -1e30f; part_l[meta0] = 0.0f;
      part_m[meta1] = -1e30f; part_l[meta1] = 0.0f;
    }
    return;
  }

  int d0 = lane * 4;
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
    int phys_page = pt[g_tb >> 2];
    int page_tok0 = (g_tb & 3) * 16;
    int cnt = min(16, kv_len - blk_base);

    const bf16* k_base = kv_data + bf16_kv_offset(phys_page, layer, 0, kvh, page_tok0, d0);
    const bf16* v_base = kv_data + bf16_kv_offset(phys_page, layer, 1, kvh, page_tok0, d0);

    for (int p = 0; p < cnt; ++p) {
      const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(k_base + p * 128);
      float2 k01 = __bfloat1622float2(kp[0]);
      float2 k23 = __bfloat1622float2(kp[1]);

      float dotA = qA0 * k01.x + qA1 * k01.y + qA2 * k23.x + qA3 * k23.y;
      float dotB = qB0 * k01.x + qB1 * k01.y + qB2 * k23.x + qB3 * k23.y;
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

      const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(v_base + p * 128);
      float2 v01 = __bfloat1622float2(vp[0]);
      float2 v23 = __bfloat1622float2(vp[1]);

      oA0 = oA0 * aA + wA * v01.x;
      oA1 = oA1 * aA + wA * v01.y;
      oA2 = oA2 * aA + wA * v23.x;
      oA3 = oA3 * aA + wA * v23.y;

      oB0 = oB0 * aB + wB * v01.x;
      oB1 = oB1 * aB + wB * v01.y;
      oB2 = oB2 * aB + wB * v23.x;
      oB3 = oB3 * aB + wB * v23.y;
    }
  }

  float* dst0 = part_out + meta0 * 128 + d0;
  dst0[0] = oA0; dst0[1] = oA1; dst0[2] = oA2; dst0[3] = oA3;
  float* dst1 = part_out + meta1 * 128 + d0;
  dst1[0] = oB0; dst1[1] = oB1; dst1[2] = oB2; dst1[3] = oB3;
  if (lane == 0) {
    part_m[meta0] = mA; part_l[meta0] = lA;
    part_m[meta1] = mB; part_l[meta1] = lB;
  }
}

// Split-KV Stage 2 reduce -> BF16 [B, 2048]
// Grid: (B,), Block: (256,)
__global__ void k_q3bf16_split_kv_reduce(const float* part_out, const float* part_m, const float* part_l,
                                         bf16* out_bf16, int B) {
  int b = blockIdx.x;
  if (b >= B) return;
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int num_warps = blockDim.x >> 5;
  int d0 = lane * 4;

  for (int qh = warp; qh < 16; qh += num_warps) {
    size_t base_meta = (static_cast<size_t>(b) * 16 + qh) * kBf16DecodeSplits;
    float m_tot = -1e30f;
#pragma unroll
    for (int sp = 0; sp < kBf16DecodeSplits; ++sp) m_tot = fmaxf(m_tot, part_m[base_meta + sp]);
    float l_tot = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int sp = 0; sp < kBf16DecodeSplits; ++sp) {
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
    bf16* dst = out_bf16 + (static_cast<size_t>(b) * 16 + qh) * 128 + d0;
    dst[0] = __float2bfloat16(a0 * inv_l);
    dst[1] = __float2bfloat16(a1 * inv_l);
    dst[2] = __float2bfloat16(a2 * inv_l);
    dst[3] = __float2bfloat16(a3 * inv_l);
  }
}

// ============================================================================
// Vectorized uint4 Multi-Row Weight-Reuse BF16 GEMV (for M <= 8)
// Grid: ((N + 3) / 4), Block: (128,) (4 warps/block, 1 output row/warp)
// ============================================================================
template <int MaxM, bool AddRes>
__global__ void k_q3bf16_gemv(const bf16* x, const bf16* w, bf16* out, int M, int N, int K) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int n = blockIdx.x * 4 + warp;
  if (n >= N) return;

  float acc[MaxM];
#pragma unroll
  for (int m = 0; m < MaxM; ++m) acc[m] = 0.0f;

  const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * K);
  const int k_vecs = K >> 3;  // 8 bf16 per uint4 (16 bytes)

  for (int kv = lane; kv < k_vecs; kv += 32) {
    uint4 wv = w_row[kv];
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 wf0 = __bfloat1622float2(w2[0]);
    float2 wf1 = __bfloat1622float2(w2[1]);
    float2 wf2 = __bfloat1622float2(w2[2]);
    float2 wf3 = __bfloat1622float2(w2[3]);

#pragma unroll
    for (int m = 0; m < MaxM; ++m) {
      if (m < M) {
        const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K);
        uint4 xv = x_row[kv];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float2 xf0 = __bfloat1622float2(x2[0]);
        float2 xf1 = __bfloat1622float2(x2[1]);
        float2 xf2 = __bfloat1622float2(x2[2]);
        float2 xf3 = __bfloat1622float2(x2[3]);
        acc[m] += wf0.x * xf0.x + wf0.y * xf0.y + wf1.x * xf1.x + wf1.y * xf1.y +
                  wf2.x * xf2.x + wf2.y * xf2.y + wf3.x * xf3.x + wf3.y * xf3.y;
      }
    }
  }

#pragma unroll
  for (int m = 0; m < MaxM; ++m) {
    if (m < M) {
      float sum = acc[m];
      for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
      if (lane == 0) {
        size_t oidx = static_cast<size_t>(m) * N + n;
        if constexpr (AddRes) sum += __bfloat162float(out[oidx]);
        out[oidx] = __float2bfloat16(sum);
      }
    }
  }
}

// 2-stage Argmax
constexpr int kBf16ArgmaxBlocks = 64;
__global__ void k_q3bf16_argmax_s1(const bf16* logits, float* part_val, int32_t* part_idx, int B, int V) {
  int b = blockIdx.y;
  int blk = blockIdx.x;
  if (b >= B) return;
  const bf16* row = logits + static_cast<size_t>(b) * V;
  int stride = gridDim.x * blockDim.x;
  float best_v = -1e30f;
  int32_t best_i = 0;
  for (int i = blk * blockDim.x + threadIdx.x; i < V; i += stride) {
    float v = __bfloat162float(row[i]);
    if (v > best_v) { best_v = v; best_i = i; }
  }
  __shared__ float sv[8];
  __shared__ int32_t si[8];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffff, best_v, off);
    int32_t oi = __shfl_down_sync(0xffffffff, best_i, off);
    if (ov > best_v) { best_v = ov; best_i = oi; }
  }
  if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? sv[lane] : -1e30f;
    int32_t idx = (lane < 8) ? si[lane] : 0;
    for (int off = 4; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffff, v, off);
      int32_t oi = __shfl_down_sync(0xffffffff, idx, off);
      if (ov > v) { v = ov; idx = oi; }
    }
    if (lane == 0) {
      part_val[b * kBf16ArgmaxBlocks + blk] = v;
      part_idx[b * kBf16ArgmaxBlocks + blk] = idx;
    }
  }
}

__global__ void k_q3bf16_argmax_s2(const float* part_val, const int32_t* part_idx, int32_t* out_ids, int B) {
  int b = blockIdx.x;
  if (b >= B) return;
  int tid = threadIdx.x;
  float v = (tid < kBf16ArgmaxBlocks) ? part_val[b * kBf16ArgmaxBlocks + tid] : -1e30f;
  int32_t idx = (tid < kBf16ArgmaxBlocks) ? part_idx[b * kBf16ArgmaxBlocks + tid] : 0;
  __shared__ float sv[4];
  __shared__ int32_t si[4];
  int lane = tid & 31, warp = tid >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffff, v, off);
    int32_t oi = __shfl_down_sync(0xffffffff, idx, off);
    if (ov > v) { v = ov; idx = oi; }
  }
  if (lane == 0) { sv[warp] = v; si[warp] = idx; }
  __syncthreads();
  if (warp == 0) {
    int nw = (blockDim.x + 31) >> 5;
    float fv = (lane < nw) ? sv[lane] : -1e30f;
    int32_t fi = (lane < nw) ? si[lane] : 0;
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffff, fv, off);
      int32_t oi = __shfl_down_sync(0xffffffff, fi, off);
      if (ov > fv) { fv = ov; fi = oi; }
    }
    if (lane == 0) out_ids[b] = fi;
  }
}

struct Qwen3Bf16LayerWeights {
  bf16* input_ln = nullptr;
  bf16* post_attn_ln = nullptr;
  bf16* q_norm = nullptr;
  bf16* k_norm = nullptr;
  bf16* qkv_w = nullptr;      // [4096, 1024]
  bf16* o_w = nullptr;        // [1024, 2048]
  bf16* gate_up_w = nullptr;  // [6144, 1024]
  bf16* down_w = nullptr;     // [1024, 3072]
};

}  // namespace

struct Qwen3Bf16CudaEngine::Impl {
  std::unique_ptr<CudaContext> ctx;
  cublasLtHandle_t lt_handle = nullptr;
  void* lt_workspace = nullptr;
  size_t lt_workspace_bytes = 32 * 1024 * 1024;

  int max_seqs = 32;
  int max_ctx = 8192;
  int max_chunk = 512;
  int num_kv_pages = 512;
  int max_pages_per_slot = 128;
  bool use_cuda_graph = true;
  float rms_eps = 1e-6f;
  float rope_theta = 1000000.0f;

  std::vector<void*> owned_ptrs;
  bf16* embed_w = nullptr;
  bf16* final_norm_w = nullptr;
  bf16* lm_head_w = nullptr;  // points to embed_w when tie_word_embeddings=true
  Qwen3Bf16LayerWeights layers[kLayers];

  // Paged BF16 KV cache
  bf16* kv_data = nullptr;
  int32_t* d_page_tables = nullptr;
  std::vector<int32_t> h_page_tables;

  // Scratch activations
  int32_t* d_tokens = nullptr;
  int* d_slots = nullptr;
  int* d_positions = nullptr;
  bf16* d_x = nullptr;
  bf16* d_last_x = nullptr;
  bf16* d_norm = nullptr;
  bf16* d_qkv = nullptr;
  bf16* d_q_buf = nullptr;
  bf16* d_attn_out = nullptr;
  bf16* d_gate_up = nullptr;
  bf16* d_swiglu = nullptr;
  bf16* d_logits = nullptr;

  // Split-KV scratch
  float* d_part_out = nullptr;
  float* d_part_m = nullptr;
  float* d_part_l = nullptr;

  // Argmax scratch
  float* d_argmax_v = nullptr;
  int32_t* d_argmax_i = nullptr;
  int32_t* d_out_ids = nullptr;

  std::unordered_map<int, cudaGraphExec_t> decode_graphs;

  struct LtAlgoEntry {
    bool valid = false;
    cublasLtMatmulAlgo_t algo{};
  };
  std::unordered_map<uint64_t, LtAlgoEntry> lt_algo_cache;

  cudaStream_t stream() const { return static_cast<cudaStream_t>(ctx->stream()); }

  ~Impl() {
    for (auto& [_, g] : decode_graphs) if (g) cudaGraphExecDestroy(g);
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

  Status run_bf16_linear(const bf16* x, const bf16* w, bf16* out, int M, int N, int K, bool add_residual) {
    cudaStream_t st = stream();
    if (M <= 8) {
      int blocks = (N + 3) / 4;
      if (M == 1) {
        if (add_residual) k_q3bf16_gemv<1, true><<<blocks, 128, 0, st>>>(x, w, out, M, N, K);
        else k_q3bf16_gemv<1, false><<<blocks, 128, 0, st>>>(x, w, out, M, N, K);
      } else if (M <= 4) {
        if (add_residual) k_q3bf16_gemv<4, true><<<blocks, 128, 0, st>>>(x, w, out, M, N, K);
        else k_q3bf16_gemv<4, false><<<blocks, 128, 0, st>>>(x, w, out, M, N, K);
      } else {
        if (add_residual) k_q3bf16_gemv<8, true><<<blocks, 128, 0, st>>>(x, w, out, M, N, K);
        else k_q3bf16_gemv<8, false><<<blocks, 128, 0, st>>>(x, w, out, M, N, K);
      }
      return Status::Ok();
    }

    // M > 8: cuBLASLt BF16 Tensor Core GEMM with fused residual beta=1.0f!
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasOperation_t transA = CUBLAS_OP_T;
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, N, M, N);

    const uint64_t key = (static_cast<uint64_t>(M) << 41) | (static_cast<uint64_t>(N) << 21) |
                         (static_cast<uint64_t>(K) << 1) | (add_residual ? 1ull : 0ull);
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

    float alpha = 1.0f;
    float beta = add_residual ? 1.0f : 0.0f;
    cublasStatus_t cst = cublasLtMatmul(lt_handle, op_desc, &alpha,
                                        w, a_desc,
                                        x, b_desc,
                                        &beta,
                                        out, c_desc,
                                        out, c_desc,
                                        it->second.valid ? &it->second.algo : nullptr,
                                        lt_workspace, lt_workspace_bytes, st);
    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(c_desc);
    cublasLtMatmulDescDestroy(op_desc);
    if (cst != CUBLAS_STATUS_SUCCESS) {
      return Status::Error(ErrorCode::IoError, "cublasLtMatmul BF16 failed: " + std::to_string(cst));
    }
    return Status::Ok();
  }

  Status launch_decode_body(int B) {
    cudaStream_t st = stream();
    k_q3bf16_embed_lookup<<<B, 128, 0, st>>>(d_tokens, embed_w, d_x, B, kH);

    for (int l = 0; l < kLayers; ++l) {
      const auto& lw = layers[l];
      k_q3bf16_rmsnorm<<<B, 128, 0, st>>>(d_x, lw.input_ln, d_norm, B, kH, rms_eps);
      if (auto s = run_bf16_linear(d_norm, lw.qkv_w, d_qkv, B, 4096, kH, false); !s.ok()) return s;

      dim3 qkv_grid(B, kQHeads + kKvHeads);
      k_q3bf16_qknorm_rope_kv_decode<<<qkv_grid, 32, 0, st>>>(
          d_qkv, lw.q_norm, lw.k_norm, d_q_buf, kv_data, d_slots, d_positions,
          d_page_tables, max_pages_per_slot, l, B, rms_eps, rope_theta);

      dim3 sp_grid(kBf16DecodeSplits, kKvHeads, B);
      k_q3bf16_split_kv_decode_s1<<<sp_grid, 32, 0, st>>>(
          d_q_buf, kv_data, d_slots, d_positions, d_page_tables, max_pages_per_slot,
          d_part_out, d_part_m, d_part_l, l, B);
      k_q3bf16_split_kv_reduce<<<B, 256, 0, st>>>(d_part_out, d_part_m, d_part_l, d_attn_out, B);

      if (auto s = run_bf16_linear(d_attn_out, lw.o_w, d_x, B, kH, 2048, true); !s.ok()) return s;

      k_q3bf16_rmsnorm<<<B, 128, 0, st>>>(d_x, lw.post_attn_ln, d_norm, B, kH, rms_eps);
      if (auto s = run_bf16_linear(d_norm, lw.gate_up_w, d_gate_up, B, 6144, kH, false); !s.ok()) return s;

      k_q3bf16_swiglu<<<B, 256, 0, st>>>(d_gate_up, d_swiglu, B, kInter);
      if (auto s = run_bf16_linear(d_swiglu, lw.down_w, d_x, B, kH, kInter, true); !s.ok()) return s;
    }

    k_q3bf16_rmsnorm<<<B, 128, 0, st>>>(d_x, final_norm_w, d_norm, B, kH, rms_eps);
    if (auto s = run_bf16_linear(d_norm, lm_head_w, d_logits, B, kVocab, kH, false); !s.ok()) return s;

    dim3 ag_grid(kBf16ArgmaxBlocks, B);
    k_q3bf16_argmax_s1<<<ag_grid, 256, 0, st>>>(d_logits, d_argmax_v, d_argmax_i, B, kVocab);
    k_q3bf16_argmax_s2<<<B, 64, 0, st>>>(d_argmax_v, d_argmax_i, d_out_ids, B);
    return Status::Ok();
  }
};

Qwen3Bf16CudaEngine::Qwen3Bf16CudaEngine(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)), ctx_(impl_->ctx.get()) {}
Qwen3Bf16CudaEngine::~Qwen3Bf16CudaEngine() = default;

Result<std::unique_ptr<Qwen3Bf16CudaEngine>> Qwen3Bf16CudaEngine::load(
    const std::string& model_dir, int device_id, int max_seqs, int max_ctx,
    PagedKvConfig paged_cfg, bool use_cuda_graph) {
  std::ifstream cfs(model_dir + "/config.json");
  if (!cfs) return Status::Error(ErrorCode::IoError, "failed to open config.json in " + model_dir);
  std::ostringstream css;
  css << cfs.rdbuf();
  auto cfg_res = parse_json(css.str());
  if (!cfg_res.ok()) return cfg_res.status();
  const auto& cfg = cfg_res.value();

  if (cfg["model_type"].as_string() != "qwen3") {
    return Status::Error(ErrorCode::NotSupported,
                         "Qwen3Bf16CudaEngine expects model_type=='qwen3', got: " + cfg["model_type"].as_string());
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

  cublasLtCreate(&impl->lt_handle);
  Q3BF_CUDA_CHECK(cudaMalloc(&impl->lt_workspace, impl->lt_workspace_bytes));
  Q3BF_CUDA_CHECK(cudaFuncSetAttribute(k_q3bf16_attn_prefill_tc,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(sizeof(Bf16TcAttnSmem))));

  auto st_res = ShardedSafetensors::open(model_dir);
  if (!st_res.ok()) return st_res.status();
  const auto& st = st_res.value();

  auto upload_bf16_concat = [&](const std::vector<std::string>& keys, size_t expected_elems) -> Result<bf16*> {
    auto d = impl->alloc_dev<bf16>(expected_elems);
    if (!d.ok()) return d.status();
    size_t offset = 0;
    for (const auto& k : keys) {
      const auto* info = st.info(k);
      const uint8_t* ptr = st.data_ptr(k);
      if (!info || !ptr) return Status::Error(ErrorCode::IoError, "missing tensor: " + k);
      size_t n = info->numel();
      if (info->dtype == DType::BF16) {
        Q3BF_CUDA_CHECK(cudaMemcpy(d.value() + offset, ptr, n * sizeof(bf16), cudaMemcpyHostToDevice));
      } else if (info->dtype == DType::FP32) {
        std::vector<bf16> tmp(n);
        const float* fp = reinterpret_cast<const float*>(ptr);
        for (size_t i = 0; i < n; ++i) tmp[i] = __float2bfloat16(fp[i]);
        Q3BF_CUDA_CHECK(cudaMemcpy(d.value() + offset, tmp.data(), n * sizeof(bf16), cudaMemcpyHostToDevice));
      } else {
        return Status::Error(ErrorCode::NotSupported, "unsupported dtype for " + k);
      }
      offset += n;
    }
    if (offset != expected_elems) {
      return Status::Error(ErrorCode::InvalidArg, "concat BF16 size mismatch on " + keys[0]);
    }
    return d.value();
  };

  auto emb = upload_bf16_concat({"model.embed_tokens.weight"}, static_cast<size_t>(kVocab) * kH);
  if (!emb.ok()) return emb.status();
  impl->embed_w = emb.value();

  auto fn = upload_bf16_concat({"model.norm.weight"}, kH);
  if (!fn.ok()) return fn.status();
  impl->final_norm_w = fn.value();

  if (st.contains("lm_head.weight")) {
    auto lmw = upload_bf16_concat({"lm_head.weight"}, static_cast<size_t>(kVocab) * kH);
    if (!lmw.ok()) return lmw.status();
    impl->lm_head_w = lmw.value();
  } else {
    impl->lm_head_w = impl->embed_w;  // tie_word_embeddings=true
  }

  for (int l = 0; l < kLayers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    auto& lw = impl->layers[l];
    auto iln = upload_bf16_concat({p + "input_layernorm.weight"}, kH);
    if (!iln.ok()) return iln.status();
    lw.input_ln = iln.value();

    auto pln = upload_bf16_concat({p + "post_attention_layernorm.weight"}, kH);
    if (!pln.ok()) return pln.status();
    lw.post_attn_ln = pln.value();

    auto qn = upload_bf16_concat({p + "self_attn.q_norm.weight"}, kHeadDim);
    if (!qn.ok()) return qn.status();
    lw.q_norm = qn.value();

    auto kn = upload_bf16_concat({p + "self_attn.k_norm.weight"}, kHeadDim);
    if (!kn.ok()) return kn.status();
    lw.k_norm = kn.value();

    auto qkv = upload_bf16_concat(
        {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"},
        4096ull * kH);
    if (!qkv.ok()) return qkv.status();
    lw.qkv_w = qkv.value();

    auto ow = upload_bf16_concat({p + "self_attn.o_proj.weight"}, static_cast<size_t>(kH) * 2048);
    if (!ow.ok()) return ow.status();
    lw.o_w = ow.value();

    auto guw = upload_bf16_concat({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, 6144ull * kH);
    if (!guw.ok()) return guw.status();
    lw.gate_up_w = guw.value();

    auto dw = upload_bf16_concat({p + "mlp.down_proj.weight"}, static_cast<size_t>(kH) * kInter);
    if (!dw.ok()) return dw.status();
    lw.down_w = dw.value();
  }

  // Allocate Paged BF16 KV cache
  impl->max_pages_per_slot = (max_ctx + kPageSize - 1) / kPageSize;
  impl->num_kv_pages = (paged_cfg.num_kv_pages > 0) ? paged_cfg.num_kv_pages : 512;
  size_t kv_elems = static_cast<size_t>(impl->num_kv_pages) * kLayers * 2 * kKvHeads * kPageSize * kHeadDim;
  auto kvd = impl->alloc_dev<bf16>(kv_elems);
  if (!kvd.ok()) return kvd.status();
  impl->kv_data = kvd.value();
  Q3BF_CUDA_CHECK(cudaMemset(impl->kv_data, 0, kv_elems * sizeof(bf16)));

  impl->h_page_tables.assign(static_cast<size_t>(max_seqs) * impl->max_pages_per_slot, 0);
  for (int s = 0; s < max_seqs; ++s) {
    for (int p = 0; p < impl->max_pages_per_slot; ++p) {
      int phys = s * impl->max_pages_per_slot + p;
      impl->h_page_tables[static_cast<size_t>(s) * impl->max_pages_per_slot + p] = phys % impl->num_kv_pages;
    }
  }
  auto dpt = impl->alloc_dev<int32_t>(impl->h_page_tables.size());
  if (!dpt.ok()) return dpt.status();
  impl->d_page_tables = dpt.value();
  Q3BF_CUDA_CHECK(cudaMemcpy(impl->d_page_tables, impl->h_page_tables.data(),
                             impl->h_page_tables.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

  int max_t = std::max(impl->max_chunk, max_seqs);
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
  if (auto s = alloc_checked(impl->d_norm, static_cast<size_t>(max_t) * kH); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_qkv, static_cast<size_t>(max_t) * 4096); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_q_buf, static_cast<size_t>(max_t) * 2048); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_attn_out, static_cast<size_t>(max_t) * 2048); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_gate_up, static_cast<size_t>(max_t) * 6144); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_swiglu, static_cast<size_t>(max_t) * kInter); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_logits, static_cast<size_t>(max_seqs) * kVocab); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_part_out, static_cast<size_t>(max_seqs) * kQHeads * kBf16DecodeSplits * kHeadDim); !s.ok())
    return s;
  if (auto s = alloc_checked(impl->d_part_m, static_cast<size_t>(max_seqs) * kQHeads * kBf16DecodeSplits); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_part_l, static_cast<size_t>(max_seqs) * kQHeads * kBf16DecodeSplits); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_argmax_v, static_cast<size_t>(max_seqs) * kBf16ArgmaxBlocks); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_argmax_i, static_cast<size_t>(max_seqs) * kBf16ArgmaxBlocks); !s.ok()) return s;
  if (auto s = alloc_checked(impl->d_out_ids, max_seqs); !s.ok()) return s;

  return std::unique_ptr<Qwen3Bf16CudaEngine>(new Qwen3Bf16CudaEngine(std::move(impl)));
}

Status Qwen3Bf16CudaEngine::reset_slot(int /*slot_id*/) { return Status::Ok(); }
Status Qwen3Bf16CudaEngine::reset_slot_async(int /*slot_id*/) { return Status::Ok(); }

Status Qwen3Bf16CudaEngine::set_page_table(int slot_id, const std::vector<int32_t>& pages) {
  if (slot_id < 0 || slot_id >= impl_->max_seqs) return Status::Error(ErrorCode::InvalidArg, "bad slot_id");
  int n = std::min<int>(static_cast<int>(pages.size()), impl_->max_pages_per_slot);
  int32_t* dst_h = impl_->h_page_tables.data() + static_cast<size_t>(slot_id) * impl_->max_pages_per_slot;
  for (int i = 0; i < n; ++i) dst_h[i] = pages[i];
  int32_t* dst_d = impl_->d_page_tables + static_cast<size_t>(slot_id) * impl_->max_pages_per_slot;
  Q3BF_CUDA_CHECK(cudaMemcpyAsync(dst_d, dst_h, static_cast<size_t>(n) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, impl_->stream()));
  return Status::Ok();
}

Status Qwen3Bf16CudaEngine::set_page_entry(int slot_id, int logical_page, int32_t physical_page) {
  if (slot_id < 0 || slot_id >= impl_->max_seqs || logical_page < 0 || logical_page >= impl_->max_pages_per_slot) {
    return Status::Error(ErrorCode::InvalidArg, "bad page entry");
  }
  size_t idx = static_cast<size_t>(slot_id) * impl_->max_pages_per_slot + logical_page;
  impl_->h_page_tables[idx] = physical_page;
  Q3BF_CUDA_CHECK(cudaMemcpyAsync(impl_->d_page_tables + idx, &impl_->h_page_tables[idx], sizeof(int32_t),
                                  cudaMemcpyHostToDevice, impl_->stream()));
  return Status::Ok();
}

Status Qwen3Bf16CudaEngine::prefill(int slot_id, const std::vector<int32_t>& token_ids,
                                    int start_pos, bool compute_logits) {
  if (token_ids.empty()) return Status::Ok();
  const int total_T = static_cast<int>(token_ids.size());
  if (start_pos + total_T > impl_->max_ctx) return Status::Error(ErrorCode::InvalidArg, "prefill exceeds max_ctx");
  cudaStream_t st = impl_->stream();
  const int32_t* pt_slot = impl_->d_page_tables + static_cast<size_t>(slot_id) * impl_->max_pages_per_slot;

  for (int off = 0; off < total_T; off += impl_->max_chunk) {
    int T = std::min(impl_->max_chunk, total_T - off);
    int cur_start = start_pos + off;
    bool is_last_chunk = (off + T == total_T);

    Q3BF_CUDA_CHECK(cudaMemcpyAsync(impl_->d_tokens, token_ids.data() + off,
                                    static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    k_q3bf16_embed_lookup<<<T, 128, 0, st>>>(impl_->d_tokens, impl_->embed_w, impl_->d_x, T, kH);

    for (int l = 0; l < kLayers; ++l) {
      const auto& lw = impl_->layers[l];
      k_q3bf16_rmsnorm<<<T, 128, 0, st>>>(impl_->d_x, lw.input_ln, impl_->d_norm, T, kH, impl_->rms_eps);
      if (auto s = impl_->run_bf16_linear(impl_->d_norm, lw.qkv_w, impl_->d_qkv, T, 4096, kH, false); !s.ok()) return s;

      dim3 qkv_grid(T, kQHeads + kKvHeads);
      k_q3bf16_qknorm_rope_kv_prefill<<<qkv_grid, 32, 0, st>>>(
          impl_->d_qkv, lw.q_norm, lw.k_norm, impl_->d_q_buf, impl_->kv_data, pt_slot,
          l, cur_start, T, impl_->rms_eps, impl_->rope_theta);

      if (T >= 16) {
        dim3 attn_grid((T + 31) / 32, kKvHeads);
        k_q3bf16_attn_prefill_tc<<<attn_grid, 128, sizeof(Bf16TcAttnSmem), st>>>(
            impl_->d_q_buf, impl_->kv_data, pt_slot, impl_->d_attn_out, l, cur_start, T);
      } else {
        dim3 attn_grid(T, kQHeads);
        k_q3bf16_attn_prefill_small<<<attn_grid, 32, 0, st>>>(
            impl_->d_q_buf, impl_->kv_data, pt_slot, impl_->d_attn_out, l, cur_start, T);
      }

      if (auto s = impl_->run_bf16_linear(impl_->d_attn_out, lw.o_w, impl_->d_x, T, kH, 2048, true); !s.ok()) return s;

      k_q3bf16_rmsnorm<<<T, 128, 0, st>>>(impl_->d_x, lw.post_attn_ln, impl_->d_norm, T, kH, impl_->rms_eps);
      if (auto s = impl_->run_bf16_linear(impl_->d_norm, lw.gate_up_w, impl_->d_gate_up, T, 6144, kH, false); !s.ok())
        return s;

      k_q3bf16_swiglu<<<T, 256, 0, st>>>(impl_->d_gate_up, impl_->d_swiglu, T, kInter);
      if (auto s = impl_->run_bf16_linear(impl_->d_swiglu, lw.down_w, impl_->d_x, T, kH, kInter, true); !s.ok())
        return s;
    }

    if (is_last_chunk && compute_logits) {
      k_q3bf16_extract_last_row<<<(kH + 255) / 256, 256, 0, st>>>(impl_->d_x, impl_->d_last_x, T, kH);
      k_q3bf16_rmsnorm<<<1, 128, 0, st>>>(impl_->d_last_x, impl_->final_norm_w, impl_->d_norm, 1, kH, impl_->rms_eps);
      if (auto s = impl_->run_bf16_linear(impl_->d_norm, impl_->lm_head_w, impl_->d_logits, 1, kVocab, kH, false);
          !s.ok())
        return s;
      dim3 ag_grid(kBf16ArgmaxBlocks, 1);
      k_q3bf16_argmax_s1<<<ag_grid, 256, 0, st>>>(impl_->d_logits, impl_->d_argmax_v, impl_->d_argmax_i, 1, kVocab);
      k_q3bf16_argmax_s2<<<1, 64, 0, st>>>(impl_->d_argmax_v, impl_->d_argmax_i, impl_->d_out_ids, 1);
    }
  }
  return Status::Ok();
}

Status Qwen3Bf16CudaEngine::decode_batch(const std::vector<int>& slots,
                                         const std::vector<int32_t>& token_ids,
                                         const std::vector<int>& positions) {
  const int B = static_cast<int>(slots.size());
  if (B <= 0 || B > impl_->max_seqs) return Status::Error(ErrorCode::InvalidArg, "bad decode batch size");
  cudaStream_t st = impl_->stream();

  Q3BF_CUDA_CHECK(cudaMemcpyAsync(impl_->d_slots, slots.data(), static_cast<size_t>(B) * sizeof(int),
                                  cudaMemcpyHostToDevice, st));
  Q3BF_CUDA_CHECK(cudaMemcpyAsync(impl_->d_tokens, token_ids.data(), static_cast<size_t>(B) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, st));
  Q3BF_CUDA_CHECK(cudaMemcpyAsync(impl_->d_positions, positions.data(), static_cast<size_t>(B) * sizeof(int),
                                  cudaMemcpyHostToDevice, st));

  if (impl_->use_cuda_graph) {
    auto it = impl_->decode_graphs.find(B);
    if (it == impl_->decode_graphs.end()) {
      if (auto s = impl_->launch_decode_body(B); !s.ok()) return s;
      Q3BF_CUDA_CHECK(cudaStreamSynchronize(st));
      cudaGraph_t graph = nullptr;
      Q3BF_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
      auto s = impl_->launch_decode_body(B);
      cudaError_t end_err = cudaStreamEndCapture(st, &graph);
      if (!s.ok() || end_err != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        return s.ok() ? Status::Error(ErrorCode::IoError, cudaGetErrorString(end_err)) : s;
      }
      cudaGraphExec_t exec = nullptr;
      Q3BF_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      cudaGraphDestroy(graph);
      impl_->decode_graphs[B] = exec;
      return Status::Ok();
    }
    Q3BF_CUDA_CHECK(cudaGraphLaunch(it->second, st));
    return Status::Ok();
  }
  return impl_->launch_decode_body(B);
}

Result<std::vector<int32_t>> Qwen3Bf16CudaEngine::read_argmax_batch(int B) const {
  std::vector<int32_t> out(static_cast<size_t>(B));
  Q3BF_CUDA_CHECK(cudaMemcpyAsync(out.data(), impl_->d_out_ids, static_cast<size_t>(B) * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, impl_->stream()));
  Q3BF_CUDA_CHECK(cudaStreamSynchronize(impl_->stream()));
  return out;
}

Result<std::vector<float>> Qwen3Bf16CudaEngine::read_logits_row(int row_idx) const {
  std::vector<bf16> h_bf16(kVocab);
  Q3BF_CUDA_CHECK(cudaMemcpyAsync(h_bf16.data(), impl_->d_logits + static_cast<size_t>(row_idx) * kVocab,
                                  static_cast<size_t>(kVocab) * sizeof(bf16), cudaMemcpyDeviceToHost,
                                  impl_->stream()));
  Q3BF_CUDA_CHECK(cudaStreamSynchronize(impl_->stream()));
  std::vector<float> out(kVocab);
  for (int i = 0; i < kVocab; ++i) out[i] = __bfloat162float(h_bf16[i]);
  return out;
}

Result<TopLogprobs> Qwen3Bf16CudaEngine::read_top_logprobs(int row_idx) const {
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

double Qwen3Bf16CudaEngine::bench_decode_us(int B, int ctx_len, int iters, int warmup) {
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

double Qwen3Bf16CudaEngine::bench_prefill_us(int L, int iters, int warmup) {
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

OpBreakdown Qwen3Bf16CudaEngine::profile_decode_ops(int B, int ctx_len) {
  OpBreakdown bd;
  cudaStream_t st = impl_->stream();
  std::vector<int> slots(B), pos(B, std::max(0, ctx_len - 1));
  std::vector<int32_t> toks(B, 100);
  for (int i = 0; i < B; ++i) slots[i] = i;
  cudaMemcpyAsync(impl_->d_slots, slots.data(), static_cast<size_t>(B) * sizeof(int), cudaMemcpyHostToDevice, st);
  cudaMemcpyAsync(impl_->d_tokens, toks.data(), static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, st);
  cudaMemcpyAsync(impl_->d_positions, pos.data(), static_cast<size_t>(B) * sizeof(int), cudaMemcpyHostToDevice, st);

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

  time_op("embed_lookup", [&]() { k_q3bf16_embed_lookup<<<B, 128, 0, st>>>(impl_->d_tokens, impl_->embed_w, impl_->d_x, B, kH); });
  for (int l = 0; l < kLayers; ++l) {
    const auto& lw = impl_->layers[l];
    time_op("rmsnorm_bf16", [&]() {
      k_q3bf16_rmsnorm<<<B, 128, 0, st>>>(impl_->d_x, lw.input_ln, impl_->d_norm, B, kH, impl_->rms_eps);
    });
    time_op("qkv_bf16", [&]() { (void)impl_->run_bf16_linear(impl_->d_norm, lw.qkv_w, impl_->d_qkv, B, 4096, kH, false); });
    time_op("qknorm_rope_kv", [&]() {
      dim3 qkv_grid(B, kQHeads + kKvHeads);
      k_q3bf16_qknorm_rope_kv_decode<<<qkv_grid, 32, 0, st>>>(
          impl_->d_qkv, lw.q_norm, lw.k_norm, impl_->d_q_buf, impl_->kv_data, impl_->d_slots, impl_->d_positions,
          impl_->d_page_tables, impl_->max_pages_per_slot, l, B, impl_->rms_eps, impl_->rope_theta);
    });
    time_op("attn_split_bf16", [&]() {
      dim3 sp_grid(kBf16DecodeSplits, kKvHeads, B);
      k_q3bf16_split_kv_decode_s1<<<sp_grid, 32, 0, st>>>(
          impl_->d_q_buf, impl_->kv_data, impl_->d_slots, impl_->d_positions, impl_->d_page_tables,
          impl_->max_pages_per_slot, impl_->d_part_out, impl_->d_part_m, impl_->d_part_l, l, B);
      k_q3bf16_split_kv_reduce<<<B, 256, 0, st>>>(impl_->d_part_out, impl_->d_part_m, impl_->d_part_l, impl_->d_attn_out, B);
    });
    time_op("o_proj_bf16", [&]() { (void)impl_->run_bf16_linear(impl_->d_attn_out, lw.o_w, impl_->d_x, B, kH, 2048, true); });
    time_op("rmsnorm_bf16", [&]() {
      k_q3bf16_rmsnorm<<<B, 128, 0, st>>>(impl_->d_x, lw.post_attn_ln, impl_->d_norm, B, kH, impl_->rms_eps);
    });
    time_op("gate_up_bf16", [&]() { (void)impl_->run_bf16_linear(impl_->d_norm, lw.gate_up_w, impl_->d_gate_up, B, 6144, kH, false); });
    time_op("swiglu_bf16", [&]() { k_q3bf16_swiglu<<<B, 256, 0, st>>>(impl_->d_gate_up, impl_->d_swiglu, B, kInter); });
    time_op("down_proj_bf16", [&]() { (void)impl_->run_bf16_linear(impl_->d_swiglu, lw.down_w, impl_->d_x, B, kH, kInter, true); });
  }
  time_op("rmsnorm_bf16", [&]() { k_q3bf16_rmsnorm<<<B, 128, 0, st>>>(impl_->d_x, impl_->final_norm_w, impl_->d_norm, B, kH, impl_->rms_eps); });
  time_op("lm_head_bf16", [&]() { (void)impl_->run_bf16_linear(impl_->d_norm, impl_->lm_head_w, impl_->d_logits, B, kVocab, kH, false); });
  time_op("argmax", [&]() {
    dim3 ag_grid(kBf16ArgmaxBlocks, B);
    k_q3bf16_argmax_s1<<<ag_grid, 256, 0, st>>>(impl_->d_logits, impl_->d_argmax_v, impl_->d_argmax_i, B, kVocab);
    k_q3bf16_argmax_s2<<<B, 64, 0, st>>>(impl_->d_argmax_v, impl_->d_argmax_i, impl_->d_out_ids, B);
  });

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  for (const auto& [_, u] : bd.op_us) bd.total_us += u;
  return bd;
}

OpBreakdown Qwen3Bf16CudaEngine::profile_prefill_ops(int L, int start_pos) {
  OpBreakdown bd;
  int T = std::min(L, impl_->max_chunk);
  cudaStream_t st = impl_->stream();
  std::vector<int32_t> toks(T, 100);
  const int32_t* pt_slot = impl_->d_page_tables;

  for (int w = 0; w < 3; ++w) (void)prefill(0, toks, start_pos, true);
  cudaStreamSynchronize(st);

  cudaMemcpyAsync(impl_->d_tokens, toks.data(), static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, st);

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

  time_op("embed_lookup", [&]() { k_q3bf16_embed_lookup<<<T, 128, 0, st>>>(impl_->d_tokens, impl_->embed_w, impl_->d_x, T, kH); });
  for (int l = 0; l < kLayers; ++l) {
    const auto& lw = impl_->layers[l];
    time_op("rmsnorm_bf16", [&]() {
      k_q3bf16_rmsnorm<<<T, 128, 0, st>>>(impl_->d_x, lw.input_ln, impl_->d_norm, T, kH, impl_->rms_eps);
    });
    time_op("qkv_bf16", [&]() { (void)impl_->run_bf16_linear(impl_->d_norm, lw.qkv_w, impl_->d_qkv, T, 4096, kH, false); });
    time_op("qknorm_rope_kv", [&]() {
      dim3 qkv_grid(T, kQHeads + kKvHeads);
      k_q3bf16_qknorm_rope_kv_prefill<<<qkv_grid, 32, 0, st>>>(
          impl_->d_qkv, lw.q_norm, lw.k_norm, impl_->d_q_buf, impl_->kv_data, pt_slot,
          l, start_pos, T, impl_->rms_eps, impl_->rope_theta);
    });
    time_op("attn_prefill_tc", [&]() {
      dim3 attn_grid((T + 31) / 32, kKvHeads);
      k_q3bf16_attn_prefill_tc<<<attn_grid, 128, sizeof(Bf16TcAttnSmem), st>>>(
          impl_->d_q_buf, impl_->kv_data, pt_slot, impl_->d_attn_out, l, start_pos, T);
    });
    time_op("o_proj_bf16", [&]() { (void)impl_->run_bf16_linear(impl_->d_attn_out, lw.o_w, impl_->d_x, T, kH, 2048, true); });
    time_op("rmsnorm_bf16", [&]() {
      k_q3bf16_rmsnorm<<<T, 128, 0, st>>>(impl_->d_x, lw.post_attn_ln, impl_->d_norm, T, kH, impl_->rms_eps);
    });
    time_op("gate_up_bf16", [&]() { (void)impl_->run_bf16_linear(impl_->d_norm, lw.gate_up_w, impl_->d_gate_up, T, 6144, kH, false); });
    time_op("swiglu_bf16", [&]() { k_q3bf16_swiglu<<<T, 256, 0, st>>>(impl_->d_gate_up, impl_->d_swiglu, T, kInter); });
    time_op("down_proj_bf16", [&]() { (void)impl_->run_bf16_linear(impl_->d_swiglu, lw.down_w, impl_->d_x, T, kH, kInter, true); });
  }
  time_op("lm_head_bf16", [&]() {
    k_q3bf16_extract_last_row<<<(kH + 255) / 256, 256, 0, st>>>(impl_->d_x, impl_->d_last_x, T, kH);
    k_q3bf16_rmsnorm<<<1, 128, 0, st>>>(impl_->d_last_x, impl_->final_norm_w, impl_->d_norm, 1, kH, impl_->rms_eps);
    (void)impl_->run_bf16_linear(impl_->d_norm, impl_->lm_head_w, impl_->d_logits, 1, kVocab, kH, false);
  });

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  for (const auto& [_, u] : bd.op_us) bd.total_us += u;
  return bd;
}

}  // namespace finfer::cuda
