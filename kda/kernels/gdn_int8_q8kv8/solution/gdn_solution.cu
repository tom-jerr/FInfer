// Candidate 2: Fused 4-kernel INT8 (Q8/KV8) SM89 IMMA Linear Attention (GDN).
// NCU-driven fixes over Candidate 1:
//   1. Pre-transpose K8_T & V8_T in k_gdn_i8_prep via padded SMEM -> eliminates scalar loads & 32-way bank conflicts.
//   2. 4-warp recursive block-16x16 -> 32x32 -> 64x64 triangular inversion in k_gdn_i8_wy_prep (126 -> 4 __syncthreads).
//   3. H*8 persistent blocks in k_gdn_i8_inter_chunk with padded sS[128][17] & sVn[64][17] (eliminates 8.2M excessive SMEM wavefronts).
//   4. Vectorized int4/uint32_t/bf162 loads & stores + lower register pressure.

#include "../bench/gdn_abi.hpp"

#include <cmath>
#include <cstdint>

namespace finfer_kda {
namespace {

using bf16 = __nv_bfloat16;

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// Fast-path hoisted inv_scale with subnormal-safe guard (avoids 127.0f / mx -> Inf).
constexpr float kFastInvThreshold = 1e-35f;

__device__ __forceinline__ void safe_quant_scale(float mx, float& sc, float& isc) {
  if (mx >= kFastInvThreshold) {
    sc = mx / 127.0f;
    isc = 127.0f / mx;
  } else {
    sc = 0.0f;
    isc = 0.0f;
  }
}

__device__ __forceinline__ int8_t quant_i8(float v, float inv_scale) {
  int q = __float2int_rn(v * inv_scale);
  q = max(-127, min(127, q));
  return static_cast<int8_t>(q);
}

__device__ __forceinline__ void mma_m16n8k32_s8(int32_t d[4], const uint32_t a[4],
                                                const uint32_t b[2], const int32_t c[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
        "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

__device__ __forceinline__ void mma_k32_tile(int32_t acc[4], const int8_t* A_smem, int lda,
                                             const int8_t* B_smem, int ldb, int r0, int r1, int n_row,
                                             int k0, int l4) {
  uint32_t a[4] = {
      *reinterpret_cast<const uint32_t*>(&A_smem[r0 * lda + k0 + l4 * 4]),
      *reinterpret_cast<const uint32_t*>(&A_smem[r1 * lda + k0 + l4 * 4]),
      *reinterpret_cast<const uint32_t*>(&A_smem[r0 * lda + k0 + l4 * 4 + 16]),
      *reinterpret_cast<const uint32_t*>(&A_smem[r1 * lda + k0 + l4 * 4 + 16]),
  };
  uint32_t b[2] = {
      *reinterpret_cast<const uint32_t*>(&B_smem[n_row * ldb + k0 + l4 * 4]),
      *reinterpret_cast<const uint32_t*>(&B_smem[n_row * ldb + k0 + l4 * 4 + 16]),
  };
  mma_m16n8k32_s8(acc, a, b, acc);
}

__device__ __forceinline__ uint32_t pack_i8x4(int8_t v0, int8_t v1, int8_t v2, int8_t v3) {
  return (static_cast<uint32_t>(static_cast<uint8_t>(v0))) |
         (static_cast<uint32_t>(static_cast<uint8_t>(v1)) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(v2)) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(v3)) << 24);
}

// Exact FP32 SMEM Split-V recurrent fallback for short sequences (T < 64)
__global__ void k_sol_gdn_recurrent_short(const bf16* qkv, const bf16* ab_in, const float* A_log,
                                          const bf16* dt_bias, float* ssm_state_all, bf16* out,
                                          int T, int H, int D) {
  const int blk = blockIdx.x;
  const int tile = blk & 3;
  const int h = blk >> 2;
  if (h >= H) return;
  const int lane = threadIdx.x;
  const int v_global = tile * 32 + lane;
  float* S = ssm_state_all + static_cast<size_t>(h) * D * D;

  __shared__ float s_tile[128][32];
  __shared__ float sq[128];
  __shared__ float sk[128];

#pragma unroll 4
  for (int k = 0; k < 128; ++k) s_tile[k][lane] = S[k * 128 + v_global];

  const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
  const float neg_exp_a = -expf(A_log[h]);
  const float dtb = __bfloat162float(dt_bias[h]);
  const int ab_stride = 2 * H;

  for (int t = 0; t < T; ++t) {
    const bf16* row = qkv + static_cast<size_t>(t) * (3 * H * D);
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

    const bf16* ab_row = ab_in + static_cast<size_t>(t) * ab_stride;
    float a = __bfloat162float(ab_row[h]);
    float bv = __bfloat162float(ab_row[H + h]);
    float x = a + dtb;
    float sp = (x > 20.0f) ? x : log1pf(expf(x));
    float dec = expf(neg_exp_a * sp);
    float bet = 1.0f / (1.0f + expf(-bv));
    float vv = __bfloat162float(row[2 * H * D + h * D + v_global]);

    float kv_mem = 0.0f;
#pragma unroll 4
    for (int k = 0; k < 128; ++k) kv_mem += s_tile[k][lane] * sk[k];
    float delta = (vv - kv_mem * dec) * bet;

    float o_val = 0.0f;
#pragma unroll 4
    for (int k = 0; k < 128; ++k) {
      float s_new = s_tile[k][lane] * dec + sk[k] * delta;
      s_tile[k][lane] = s_new;
      o_val += s_new * sq[k];
    }
    out[static_cast<size_t>(t) * (H * D) + h * D + v_global] = __float2bfloat16(o_val);
  }

#pragma unroll 4
  for (int k = 0; k < 128; ++k) S[k * 128 + v_global] = s_tile[k][lane];
}

// Kernel 1: Fused chunk cumsum + L2-norm + INT8 Q8/K8 + pre-transposed K8_T[128,64] & V8_T[128,64].
// Grid: H * Nc blocks, Block: 128 threads (4 warps).
__global__ void k_gdn_i8_prep(const bf16* __restrict__ qkv, const bf16* __restrict__ ab_in,
                              const float* __restrict__ A_log, const bf16* __restrict__ dt_bias,
                              float* __restrict__ gc_out, float* __restrict__ beta_out,
                              float* __restrict__ gclast_out,
                              int8_t* __restrict__ Q8, float* __restrict__ q_sc,
                              int8_t* __restrict__ K8, int8_t* __restrict__ K8_T,
                              float* __restrict__ k_sc,
                              int8_t* __restrict__ V8_T, float* __restrict__ v_sc,
                              int T, int Tp, int H, int Nc) {
  const int blk = blockIdx.x;
  const int h = blk / Nc;
  const int c = blk % Nc;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float sg[kGdnChunk];
  // Padded SMEM for conflict-free 64x128 -> 128x64 transpose (128+4 stride = 132 bytes)
  __shared__ int8_t sKT[64][132];
  __shared__ int8_t sVT[64][132];

  if (tid < kGdnChunk) {
    int t = c * kGdnChunk + tid;
    float g_val = 0.0f;
    float bet = 0.0f;
    if (t < T) {
      const bf16* ab_row = ab_in + static_cast<size_t>(t) * (2 * H);
      float a = __bfloat162float(ab_row[h]);
      float bv = __bfloat162float(ab_row[H + h]);
      float x = a + __bfloat162float(dt_bias[h]);
      float sp = (x > 20.0f) ? x : log1pf(expf(x));
      g_val = -expf(A_log[h]) * sp;
      bet = 1.0f / (1.0f + expf(-bv));
    }
    sg[tid] = g_val;
    beta_out[static_cast<size_t>(h) * Tp + t] = bet;
  }
  __syncthreads();

  for (int off = 1; off < kGdnChunk; off <<= 1) {
    float add = (tid < kGdnChunk && tid >= off) ? sg[tid - off] : 0.0f;
    __syncthreads();
    if (tid < kGdnChunk) sg[tid] += add;
    __syncthreads();
  }
  if (tid < kGdnChunk) {
    int t = c * kGdnChunk + tid;
    gc_out[static_cast<size_t>(h) * Tp + t] = sg[tid];
    if (tid == kGdnChunk - 1) gclast_out[h * Nc + c] = sg[kGdnChunk - 1];
  }

  const float inv_sqrt_d = rsqrtf(128.0f);
  for (int i = warp; i < kGdnChunk; i += 4) {
    int t = c * kGdnChunk + i;
    size_t tok_idx = static_cast<size_t>(h) * Tp + t;
    size_t dst_off = tok_idx * 128;

    if (t >= T) {
      reinterpret_cast<uint32_t*>(Q8 + dst_off)[lane] = 0u;
      reinterpret_cast<uint32_t*>(K8 + dst_off)[lane] = 0u;
      reinterpret_cast<uint32_t*>(&sKT[i][0])[lane] = 0u;
      reinterpret_cast<uint32_t*>(&sVT[i][0])[lane] = 0u;
      if (lane == 0) {
        q_sc[tok_idx] = 0.0f;
        k_sc[tok_idx] = 0.0f;
        v_sc[tok_idx] = 0.0f;
      }
      continue;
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
    float qmax = 0.0f, kmax = 0.0f, vmax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      qf[j] = __bfloat162float(qb[j]);
      kf[j] = __bfloat162float(kb[j]);
      vf[j] = __bfloat162float(vb[j]);
      q2 += qf[j] * qf[j];
      k2 += kf[j] * kf[j];
      qmax = fmaxf(qmax, fabsf(qf[j]));
      kmax = fmaxf(kmax, fabsf(kf[j]));
      vmax = fmaxf(vmax, fabsf(vf[j]));
    }
    for (int off = 16; off > 0; off >>= 1) {
      q2 += __shfl_xor_sync(0xffffffff, q2, off);
      k2 += __shfl_xor_sync(0xffffffff, k2, off);
      qmax = fmaxf(qmax, __shfl_xor_sync(0xffffffff, qmax, off));
      kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffff, kmax, off));
      vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffff, vmax, off));
    }

    float q_norm = rsqrtf(q2 + 1e-6f) * inv_sqrt_d;
    float k_norm = rsqrtf(k2 + 1e-6f);
    float qs, iq, ks, ik, vs, iv;
    safe_quant_scale(qmax, qs, iq);
    qs *= q_norm;
    safe_quant_scale(kmax, ks, ik);
    ks *= k_norm;
    safe_quant_scale(vmax, vs, iv);

    uint32_t qp = pack_i8x4(quant_i8(qf[0], iq), quant_i8(qf[1], iq), quant_i8(qf[2], iq), quant_i8(qf[3], iq));
    uint32_t kp = pack_i8x4(quant_i8(kf[0], ik), quant_i8(kf[1], ik), quant_i8(kf[2], ik), quant_i8(kf[3], ik));
    uint32_t vp = pack_i8x4(quant_i8(vf[0], iv), quant_i8(vf[1], iv), quant_i8(vf[2], iv), quant_i8(vf[3], iv));

    reinterpret_cast<uint32_t*>(Q8 + dst_off)[lane] = qp;
    reinterpret_cast<uint32_t*>(K8 + dst_off)[lane] = kp;
    reinterpret_cast<uint32_t*>(&sKT[i][0])[lane] = kp;
    reinterpret_cast<uint32_t*>(&sVT[i][0])[lane] = vp;
    if (lane == 0) {
      q_sc[tok_idx] = qs;
      k_sc[tok_idx] = ks;
      v_sc[tok_idx] = vs;
    }
  }
  __syncthreads();

  // Coalesced vectorized uint32_t stores of K8_T[128, 64] and V8_T[128, 64]
  // 128 rows * 16 uint32s/row = 2048 uint32s -> 16 uint32s per thread
  const size_t t_base = static_cast<size_t>(blk) * 8192;
  uint32_t* kt_dst = reinterpret_cast<uint32_t*>(K8_T + t_base);
  uint32_t* vt_dst = reinterpret_cast<uint32_t*>(V8_T + t_base);
  for (int idx = tid; idx < 2048; idx += 128) {
    int d = idx >> 4;        // 0..127
    int m4 = (idx & 15) * 4; // 0, 4, ..., 60
    kt_dst[idx] = pack_i8x4(sKT[m4 + 0][d], sKT[m4 + 1][d], sKT[m4 + 2][d], sKT[m4 + 3][d]);
    vt_dst[idx] = pack_i8x4(sVT[m4 + 0][d], sVT[m4 + 1][d], sVT[m4 + 2][d], sVT[m4 + 3][d]);
  }
}

// Kernel 2: Fused K8@K8^T (INT8 IMMA) + block-16x16/32x32/64x64 (I+M)^{-1} + U = A@V_beta + W8 = A@K_beta_g.
// Grid: H * Nc blocks, Block: 128 threads (4 warps).
__global__ void k_gdn_i8_wy_prep(const int8_t* __restrict__ K8, const int8_t* __restrict__ K8_T,
                                 const float* __restrict__ k_sc,
                                 const int8_t* __restrict__ V8_T, const float* __restrict__ v_sc,
                                 const float* __restrict__ gc_in, const float* __restrict__ beta_in,
                                 int8_t* __restrict__ W8, float* __restrict__ w_sc,
                                 bf16* __restrict__ U_bf16,
                                 int Tp, int Nc) {
  const int blk = blockIdx.x;
  const int h = blk / Nc;
  const int c = blk % Nc;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int l4 = lane & 3;

  const size_t tok_base = static_cast<size_t>(h) * Tp + static_cast<size_t>(c) * kGdnChunk;
  const size_t mat_base = tok_base * 128;
  const size_t t_base = static_cast<size_t>(blk) * 8192;

  __shared__ int8_t sKV[8192];        // 8 KiB: K8[64][128], then V8_T[128][64], then K8_T[128][64]
  __shared__ float sA[64][65];        // 16.64 KiB: M -> A = (I+M)^{-1}
  __shared__ float sTmp[32][33];      // 4.22 KiB: scratch for block-triangular multiply (zero bank conflicts)
  __shared__ int8_t sA8[64][64];      // 4 KiB: quantized A_v / A_k
  __shared__ float s_gc[64];
  __shared__ float s_beta[64];
  __shared__ float s_ksc[64];
  __shared__ float s_vsc[64];
  __shared__ float s_asc[64];

  if (tid < 64) {
    s_gc[tid] = gc_in[tok_base + tid];
    s_beta[tid] = beta_in[tok_base + tid];
    s_ksc[tid] = k_sc[tok_base + tid];
    s_vsc[tid] = v_sc[tok_base + tid];
  }
  const int4* k_src = reinterpret_cast<const int4*>(K8 + mat_base);
  int4* kv_dst = reinterpret_cast<int4*>(sKV);
#pragma unroll
  for (int idx = tid; idx < 512; idx += 128) kv_dst[idx] = k_src[idx];
  __syncthreads();

  // 1. Compute M = strictly-lower(beta_i * (K8_i . K8_j) * k_sc[i] * k_sc[j] * exp(gc[i] - gc[j]))
  const int r0 = warp * 16 + gid;
  const int r1 = r0 + 8;
  for (int n0 = 0; n0 < 64; n0 += 8) {
    if (n0 >= warp * 16 + 16) {
      sA[r0][n0 + l4 * 2 + 0] = 0.0f;
      sA[r0][n0 + l4 * 2 + 1] = 0.0f;
      sA[r1][n0 + l4 * 2 + 0] = 0.0f;
      sA[r1][n0 + l4 * 2 + 1] = 0.0f;
      continue;
    }
    int32_t acc[4] = {0, 0, 0, 0};
#pragma unroll
    for (int k0 = 0; k0 < 128; k0 += 32) {
      mma_k32_tile(acc, sKV, 128, sKV, 128, r0, r1, n0 + gid, k0, l4);
    }
    int c0 = n0 + l4 * 2;
    int c1 = c0 + 1;
    float s0 = s_beta[r0] * s_ksc[r0];
    float s1 = s_beta[r1] * s_ksc[r1];
    sA[r0][c0] = (c0 < r0) ? (static_cast<float>(acc[0]) * s0 * s_ksc[c0] * expf(s_gc[r0] - s_gc[c0]))
                           : ((c0 == r0) ? 1.0f : 0.0f);
    sA[r0][c1] = (c1 < r0) ? (static_cast<float>(acc[1]) * s0 * s_ksc[c1] * expf(s_gc[r0] - s_gc[c1]))
                           : ((c1 == r0) ? 1.0f : 0.0f);
    sA[r1][c0] = (c0 < r1) ? (static_cast<float>(acc[2]) * s1 * s_ksc[c0] * expf(s_gc[r1] - s_gc[c0]))
                           : ((c0 == r1) ? 1.0f : 0.0f);
    sA[r1][c1] = (c1 < r1) ? (static_cast<float>(acc[3]) * s1 * s_ksc[c1] * expf(s_gc[r1] - s_gc[c1]))
                           : ((c1 == r1) ? 1.0f : 0.0f);
  }
  __syncthreads();

  // 2. Fast 4-Warp Recursive Block Triangular Inversion: A = (I + M)^{-1}
  // Stage 2a: All 4 warps invert their own 16x16 diagonal block in parallel (ZERO __syncthreads!)
  {
    const int base = warp * 16;
    for (int i = 1; i < 16; ++i) {
      if (lane < i) sTmp[warp][lane] = sA[base + i][base + lane];
      __syncwarp();
      if (lane < i) {
        float acc = sTmp[warp][lane];
        for (int m = lane + 1; m < i; ++m) {
          acc += sTmp[warp][m] * sA[base + m][base + lane];
        }
        sA[base + i][base + lane] = -acc;
      }
      __syncwarp();
    }
  }
  __syncthreads();

  // Stage 2b: Merge 16x16 -> 32x32 diagonal blocks (A10 and A32 in parallel across 4 warps!)
  // Warp 0,1 compute A10 = -A11 @ (M10 @ A00) using sTmp[0..15][0..15]
  // Warp 2,3 compute A32 = -A33 @ (M32 @ A22) using sTmp[16..31][0..15]
  {
    const int pair = warp >> 1;      // 0 -> (1,0), 1 -> (3,2)
    const int subw = warp & 1;       // 0..1 -> 2 warps = 64 threads for 16x16=256 elems (4 elems/thread)
    const int r_off = pair * 32 + 16;
    const int c_off = pair * 32;
    const int t_row_base = pair * 16;
    const int local_id = subw * 32 + lane;  // 0..63
    for (int idx = local_id; idx < 256; idx += 64) {
      int r = idx >> 4;
      int col = idx & 15;
      float acc = 0.0f;
      for (int k = col; k < 16; ++k) acc += sA[r_off + r][c_off + k] * sA[c_off + k][c_off + col];
      sTmp[t_row_base + r][col] = acc;
    }
  }
  __syncthreads();

  {
    const int pair = warp >> 1;
    const int subw = warp & 1;
    const int r_off = pair * 32 + 16;
    const int c_off = pair * 32;
    const int t_row_base = pair * 16;
    const int local_id = subw * 32 + lane;
    for (int idx = local_id; idx < 256; idx += 64) {
      int r = idx >> 4;
      int col = idx & 15;
      float acc = 0.0f;
      for (int k = 0; k <= r; ++k) acc += sA[r_off + r][r_off + k] * sTmp[t_row_base + k][col];
      sA[r_off + r][c_off + col] = -acc;
    }
  }
  __syncthreads();

  // Stage 2c: Merge 32x32 -> 64x64: A_bl = -B11^{-1} @ (M_bl @ B00^{-1}) across all 128 threads!
  for (int idx = tid; idx < 1024; idx += 128) {
    int r = idx >> 5;
    int col = idx & 31;
    float acc = 0.0f;
    for (int k = col; k < 32; ++k) acc += sA[32 + r][k] * sA[k][col];
    sTmp[r][col] = acc;
  }
  __syncthreads();

  for (int idx = tid; idx < 1024; idx += 128) {
    int r = idx >> 5;
    int col = idx & 31;
    float acc = 0.0f;
    for (int k = 0; k <= r; ++k) acc += sA[32 + r][32 + k] * sTmp[k][col];
    sA[32 + r][col] = -acc;
  }
  __syncthreads();

  // 3. Compute U = A @ V_beta first (streams directly to BF16 U_bf16 with zero extra registers!)
  for (int i = warp; i < 64; i += 4) {
    int c0 = lane * 2;
    int c1 = c0 + 1;
    float v0 = (c0 <= i) ? (sA[i][c0] * s_vsc[c0] * s_beta[c0]) : 0.0f;
    float v1 = (c1 <= i) ? (sA[i][c1] * s_vsc[c1] * s_beta[c1]) : 0.0f;
    float mx = fmaxf(fabsf(v0), fabsf(v1));
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    float sc, isc;
    safe_quant_scale(mx, sc, isc);
    sA8[i][c0] = quant_i8(v0, isc);
    sA8[i][c1] = quant_i8(v1, isc);
    if (lane == 0) s_asc[i] = sc;
  }
  const int4* vt_src = reinterpret_cast<const int4*>(V8_T + t_base);
#pragma unroll
  for (int idx = tid; idx < 512; idx += 128) kv_dst[idx] = vt_src[idx];
  __syncthreads();

  const float uasc0 = s_asc[r0];
  const float uasc1 = s_asc[r1];
  bf16* U_blk = U_bf16 + mat_base;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    int n0 = nt * 8;
    int32_t acc[4] = {0, 0, 0, 0};
#pragma unroll
    for (int k0 = 0; k0 < 64; k0 += 32) {
      mma_k32_tile(acc, &sA8[0][0], 64, sKV, 64, r0, r1, n0 + gid, k0, l4);
    }
    int c0 = n0 + l4 * 2;
    *reinterpret_cast<__nv_bfloat162*>(&U_blk[r0 * 128 + c0]) =
        __floats2bfloat162_rn(static_cast<float>(acc[0]) * uasc0, static_cast<float>(acc[1]) * uasc0);
    *reinterpret_cast<__nv_bfloat162*>(&U_blk[r1 * 128 + c0]) =
        __floats2bfloat162_rn(static_cast<float>(acc[2]) * uasc1, static_cast<float>(acc[3]) * uasc1);
  }
  __syncthreads();

  // 4. Compute W8 = quant(A @ K_beta_g) using vectorized K8_T load!
  for (int i = warp; i < 64; i += 4) {
    int c0 = lane * 2;
    int c1 = c0 + 1;
    float v0 = (c0 <= i) ? (sA[i][c0] * s_ksc[c0] * s_beta[c0] * expf(s_gc[c0])) : 0.0f;
    float v1 = (c1 <= i) ? (sA[i][c1] * s_ksc[c1] * s_beta[c1] * expf(s_gc[c1])) : 0.0f;
    float mx = fmaxf(fabsf(v0), fabsf(v1));
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    float sc, isc;
    safe_quant_scale(mx, sc, isc);
    sA8[i][c0] = quant_i8(v0, isc);
    sA8[i][c1] = quant_i8(v1, isc);
    if (lane == 0) s_asc[i] = sc;
  }
  const int4* kt_src = reinterpret_cast<const int4*>(K8_T + t_base);
#pragma unroll
  for (int idx = tid; idx < 512; idx += 128) kv_dst[idx] = kt_src[idx];
  __syncthreads();

  float wr0[32], wr1[32];
  float max0 = 0.0f, max1 = 0.0f;
  const float asc0 = s_asc[r0];
  const float asc1 = s_asc[r1];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    int n0 = nt * 8;
    int32_t acc[4] = {0, 0, 0, 0};
#pragma unroll
    for (int k0 = 0; k0 < 64; k0 += 32) {
      mma_k32_tile(acc, &sA8[0][0], 64, sKV, 64, r0, r1, n0 + gid, k0, l4);
    }
    wr0[nt * 2 + 0] = static_cast<float>(acc[0]) * asc0;
    wr0[nt * 2 + 1] = static_cast<float>(acc[1]) * asc0;
    wr1[nt * 2 + 0] = static_cast<float>(acc[2]) * asc1;
    wr1[nt * 2 + 1] = static_cast<float>(acc[3]) * asc1;
    max0 = fmaxf(max0, fmaxf(fabsf(wr0[nt * 2 + 0]), fabsf(wr0[nt * 2 + 1])));
    max1 = fmaxf(max1, fmaxf(fabsf(wr1[nt * 2 + 0]), fabsf(wr1[nt * 2 + 1])));
  }
  max0 = fmaxf(max0, __shfl_xor_sync(0xffffffff, max0, 1));
  max0 = fmaxf(max0, __shfl_xor_sync(0xffffffff, max0, 2));
  max1 = fmaxf(max1, __shfl_xor_sync(0xffffffff, max1, 1));
  max1 = fmaxf(max1, __shfl_xor_sync(0xffffffff, max1, 2));

  float wsc0, iw0, wsc1, iw1;
  safe_quant_scale(max0, wsc0, iw0);
  safe_quant_scale(max1, wsc1, iw1);
  if (l4 == 0) {
    w_sc[tok_base + r0] = wsc0;
    w_sc[tok_base + r1] = wsc1;
  }
  int8_t* W_blk = W8 + mat_base;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    int c0 = nt * 8 + l4 * 2;
    uint16_t p0 = static_cast<uint16_t>(static_cast<uint8_t>(quant_i8(wr0[nt * 2 + 0], iw0))) |
                  (static_cast<uint16_t>(static_cast<uint8_t>(quant_i8(wr0[nt * 2 + 1], iw0))) << 8);
    uint16_t p1 = static_cast<uint16_t>(static_cast<uint8_t>(quant_i8(wr1[nt * 2 + 0], iw1))) |
                  (static_cast<uint16_t>(static_cast<uint8_t>(quant_i8(wr1[nt * 2 + 1], iw1))) << 8);
    *reinterpret_cast<uint16_t*>(&W_blk[r0 * 128 + c0]) = p0;
    *reinterpret_cast<uint16_t*>(&W_blk[r1 * 128 + c0]) = p1;
  }
}

// Kernel 3: Persistent H*8-block inter-chunk recurrence (16 V-cols per block, zero SMEM bank conflicts!).
// Grid: H * 8 blocks, Block: 128 threads (4 warps).
__global__ void k_gdn_i8_inter_chunk(const int8_t* __restrict__ W8, const float* __restrict__ w_sc,
                                     const bf16* __restrict__ U_bf16,
                                     const int8_t* __restrict__ K8_T, const float* __restrict__ k_sc,
                                     const float* __restrict__ gc_in,
                                     const float* __restrict__ gclast_in,
                                     float* __restrict__ S_state,
                                     int8_t* __restrict__ H_snap_i8, float* __restrict__ H_snap_sc,
                                     int8_t* __restrict__ Vnew_i8_T, float* __restrict__ Vnew_sc,
                                     int Tp, int H, int Nc) {
  const int blk = blockIdx.x;
  const int h = blk >> 3;
  const int v_tile = blk & 7;
  if (h >= H) return;
  const int v_base = v_tile * 16;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int l4 = lane & 3;

  // Padded SMEM arrays: stride 17 floats -> ZERO 32-way bank conflicts!
  __shared__ float sS[128][17];       // 8.70 KiB
  __shared__ int8_t sH_T[16][128];    // 2.05 KiB
  __shared__ int8_t sWK[8192];        // 8.19 KiB: W8[64][128], then K8_T[128][64]
  __shared__ float sVn_f32[64][17];   // 4.35 KiB
  __shared__ int8_t sVn_T[16][64];    // 1.02 KiB
  __shared__ float s_hsc[16];
  __shared__ float s_wsc[64];
  __shared__ float s_kdecay[64];
  __shared__ float s_vnsc[16];

  // Load S[h, 0..127, v_base..v_base+15] ONCE from DRAM (128*16 = 2048 floats = 16 floats/thread)
  float* S_head = S_state + static_cast<size_t>(h) * 16384;
  for (int idx = tid; idx < 2048; idx += 128) {
    int k = idx >> 4;
    int col = idx & 15;
    sS[k][col] = S_head[k * 128 + v_base + col];
  }
  __syncthreads();

  for (int c = 0; c < Nc; ++c) {
    const size_t tok_base = static_cast<size_t>(h) * Tp + static_cast<size_t>(c) * kGdnChunk;
    const size_t mat_base = tok_base * 128;
    const size_t hc_idx = static_cast<size_t>(h) * Nc + c;
    const size_t t_base = hc_idx * 8192;
    const float gcl = gclast_in[hc_idx];
    const float dec = expf(gcl);

    // 1. Quantize sS[128][16] per column -> sH_T[16][128] + s_hsc[16] (stride-17 => zero bank conflicts!)
    int8_t* H_dst = H_snap_i8 + hc_idx * 16384 + static_cast<size_t>(v_base) * 128;
    float* Hsc_dst = H_snap_sc + hc_idx * 128 + v_base;
    for (int col = warp; col < 16; col += 4) {
      float vals[4];
      float mx = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        vals[j] = sS[lane * 4 + j][col];
        mx = fmaxf(mx, fabsf(vals[j]));
      }
      for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
      float sc, isc;
      safe_quant_scale(mx, sc, isc);
      uint32_t packed = pack_i8x4(quant_i8(vals[0], isc), quant_i8(vals[1], isc),
                                  quant_i8(vals[2], isc), quant_i8(vals[3], isc));
      reinterpret_cast<uint32_t*>(&sH_T[col][0])[lane] = packed;
      reinterpret_cast<uint32_t*>(H_dst + col * 128)[lane] = packed;
      if (lane == 0) {
        s_hsc[col] = sc;
        Hsc_dst[col] = sc;
      }
    }

    if (tid < 64) {
      s_wsc[tid] = w_sc[tok_base + tid];
      s_kdecay[tid] = k_sc[tok_base + tid] * expf(gcl - gc_in[tok_base + tid]);
    }
    const int4* w_src = reinterpret_cast<const int4*>(W8 + mat_base);
    int4* wk_dst = reinterpret_cast<int4*>(sWK);
#pragma unroll
    for (int idx = tid; idx < 512; idx += 128) wk_dst[idx] = w_src[idx];
    __syncthreads();

    // 2. Compute v_new[64, 16] = U[64, 16] - W8[64, 128] @ H_snap_i8_T[16, 128]^T
    const int r0 = warp * 16 + gid;
    const int r1 = r0 + 8;
    const bf16* U_blk = U_bf16 + mat_base;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int n0 = nt * 8;
      int32_t acc[4] = {0, 0, 0, 0};
#pragma unroll
      for (int k0 = 0; k0 < 128; k0 += 32) {
        mma_k32_tile(acc, sWK, 128, &sH_T[0][0], 128, r0, r1, n0 + gid, k0, l4);
      }
      int c0 = n0 + l4 * 2;
      int c1 = c0 + 1;
      sVn_f32[r0][c0] = __bfloat162float(U_blk[r0 * 128 + v_base + c0]) -
                        static_cast<float>(acc[0]) * s_wsc[r0] * s_hsc[c0];
      sVn_f32[r0][c1] = __bfloat162float(U_blk[r0 * 128 + v_base + c1]) -
                        static_cast<float>(acc[1]) * s_wsc[r0] * s_hsc[c1];
      sVn_f32[r1][c0] = __bfloat162float(U_blk[r1 * 128 + v_base + c0]) -
                        static_cast<float>(acc[2]) * s_wsc[r1] * s_hsc[c0];
      sVn_f32[r1][c1] = __bfloat162float(U_blk[r1 * 128 + v_base + c1]) -
                        static_cast<float>(acc[3]) * s_wsc[r1] * s_hsc[c1];
    }
    __syncthreads();

    // 3. Quantize v_new per column (16 cols x 64 rows) + vectorized int4 load of K8_T[128][64]
    int8_t* Vn_dst = Vnew_i8_T + hc_idx * (128 * 64) + static_cast<size_t>(v_base) * 64;
    float* Vnsc_dst = Vnew_sc + hc_idx * 128 + v_base;
    for (int col = warp; col < 16; col += 4) {
      int m0 = lane * 2;
      int m1 = m0 + 1;
      float u0 = sVn_f32[m0][col];
      float u1 = sVn_f32[m1][col];
      float d0 = u0 * s_kdecay[m0];
      float d1 = u1 * s_kdecay[m1];
      float mx_u = fmaxf(fabsf(u0), fabsf(u1));
      float mx_d = fmaxf(fabsf(d0), fabsf(d1));
      for (int off = 16; off > 0; off >>= 1) {
        mx_u = fmaxf(mx_u, __shfl_xor_sync(0xffffffff, mx_u, off));
        mx_d = fmaxf(mx_d, __shfl_xor_sync(0xffffffff, mx_d, off));
      }
      float sc_u, isc_u, sc_d, isc_d;
      safe_quant_scale(mx_u, sc_u, isc_u);
      safe_quant_scale(mx_d, sc_d, isc_d);

      uint16_t pu = static_cast<uint16_t>(static_cast<uint8_t>(quant_i8(u0, isc_u))) |
                    (static_cast<uint16_t>(static_cast<uint8_t>(quant_i8(u1, isc_u))) << 8);
      uint16_t pd = static_cast<uint16_t>(static_cast<uint8_t>(quant_i8(d0, isc_d))) |
                    (static_cast<uint16_t>(static_cast<uint8_t>(quant_i8(d1, isc_d))) << 8);
      *reinterpret_cast<uint16_t*>(&Vn_dst[col * 64 + m0]) = pu;
      *reinterpret_cast<uint16_t*>(&sVn_T[col][m0]) = pd;
      if (lane == 0) {
        Vnsc_dst[col] = sc_u;
        s_vnsc[col] = sc_d;
      }
    }

    const int4* kt_src = reinterpret_cast<const int4*>(K8_T + t_base);
#pragma unroll
    for (int idx = tid; idx < 512; idx += 128) wk_dst[idx] = kt_src[idx];
    __syncthreads();

    // 4. Decay & Update sS[128][16] = dec * sS + K8_T[128][64] @ sVn_T[16][64]^T
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      int kr0 = warp * 32 + mt * 16 + gid;
      int kr1 = kr0 + 8;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        int n0 = nt * 8;
        int32_t acc[4] = {0, 0, 0, 0};
#pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 32) {
          mma_k32_tile(acc, sWK, 64, &sVn_T[0][0], 64, kr0, kr1, n0 + gid, k0, l4);
        }
        int c0 = n0 + l4 * 2;
        int c1 = c0 + 1;
        sS[kr0][c0] = sS[kr0][c0] * dec + static_cast<float>(acc[0]) * s_vnsc[c0];
        sS[kr0][c1] = sS[kr0][c1] * dec + static_cast<float>(acc[1]) * s_vnsc[c1];
        sS[kr1][c0] = sS[kr1][c0] * dec + static_cast<float>(acc[2]) * s_vnsc[c0];
        sS[kr1][c1] = sS[kr1][c1] * dec + static_cast<float>(acc[3]) * s_vnsc[c1];
      }
    }
    __syncthreads();
  }

  for (int idx = tid; idx < 2048; idx += 128) {
    int k = idx >> 4;
    int col = idx & 15;
    S_head[k * 128 + v_base + col] = sS[k][col];
  }
}

// Kernel 4: Fused Q8@K8^T (INT8 IMMA) + causal decay + Q8_g@H_snap + P8@Vnew + direct [T,H,D] store!
// Grid: H * Nc blocks, Block: 128 threads (4 warps).
__global__ void k_gdn_i8_output(const int8_t* __restrict__ Q8, const float* __restrict__ q_sc,
                                const int8_t* __restrict__ K8, const float* __restrict__ k_sc,
                                const float* __restrict__ gc_in,
                                const int8_t* __restrict__ H_snap_i8,
                                const float* __restrict__ H_snap_sc,
                                const int8_t* __restrict__ Vnew_i8_T,
                                const float* __restrict__ Vnew_sc,
                                bf16* __restrict__ O_out,
                                int T, int Tp, int H, int Nc) {
  const int blk = blockIdx.x;
  const int h = blk / Nc;
  const int c = blk % Nc;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int l4 = lane & 3;

  const size_t tok_base = static_cast<size_t>(h) * Tp + static_cast<size_t>(c) * kGdnChunk;
  const size_t mat_base = tok_base * 128;
  const size_t hc_idx = static_cast<size_t>(h) * Nc + c;

  __shared__ int8_t sQ[64][128];
  __shared__ int8_t sB[8192];
  __shared__ int8_t sP8[64][64];
  __shared__ float s_gc[64];
  __shared__ float s_qsc[64];
  __shared__ float s_ksc[64];
  __shared__ float s_psc[64];
  __shared__ float s_hsc[32];
  __shared__ float s_vnsc[32];

  if (tid < 64) {
    s_gc[tid] = gc_in[tok_base + tid];
    s_qsc[tid] = q_sc[tok_base + tid];
    s_ksc[tid] = k_sc[tok_base + tid];
  }
  const int4* q_src = reinterpret_cast<const int4*>(Q8 + mat_base);
  const int4* k_src = reinterpret_cast<const int4*>(K8 + mat_base);
  int4* q_dst = reinterpret_cast<int4*>(&sQ[0][0]);
  int4* k_dst = reinterpret_cast<int4*>(sB);
#pragma unroll
  for (int idx = tid; idx < 512; idx += 128) {
    q_dst[idx] = q_src[idx];
    k_dst[idx] = k_src[idx];
  }
  __syncthreads();

  const int r0 = warp * 16 + gid;
  const int r1 = r0 + 8;
  float p0[16], p1[16];
  float mx0 = 0.0f, mx1 = 0.0f;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    int n0 = nt * 8;
    if (n0 >= warp * 16 + 16) {
      p0[nt * 2 + 0] = 0.0f;
      p0[nt * 2 + 1] = 0.0f;
      p1[nt * 2 + 0] = 0.0f;
      p1[nt * 2 + 1] = 0.0f;
      continue;
    }
    int32_t acc[4] = {0, 0, 0, 0};
#pragma unroll
    for (int k0 = 0; k0 < 128; k0 += 32) {
      mma_k32_tile(acc, &sQ[0][0], 128, sB, 128, r0, r1, n0 + gid, k0, l4);
    }
    int c0 = n0 + l4 * 2;
    int c1 = c0 + 1;
    p0[nt * 2 + 0] = (c0 <= r0) ? (static_cast<float>(acc[0]) * s_qsc[r0] * s_ksc[c0] * expf(s_gc[r0] - s_gc[c0])) : 0.0f;
    p0[nt * 2 + 1] = (c1 <= r0) ? (static_cast<float>(acc[1]) * s_qsc[r0] * s_ksc[c1] * expf(s_gc[r0] - s_gc[c1])) : 0.0f;
    p1[nt * 2 + 0] = (c0 <= r1) ? (static_cast<float>(acc[2]) * s_qsc[r1] * s_ksc[c0] * expf(s_gc[r1] - s_gc[c0])) : 0.0f;
    p1[nt * 2 + 1] = (c1 <= r1) ? (static_cast<float>(acc[3]) * s_qsc[r1] * s_ksc[c1] * expf(s_gc[r1] - s_gc[c1])) : 0.0f;
    mx0 = fmaxf(mx0, fmaxf(fabsf(p0[nt * 2 + 0]), fabsf(p0[nt * 2 + 1])));
    mx1 = fmaxf(mx1, fmaxf(fabsf(p1[nt * 2 + 0]), fabsf(p1[nt * 2 + 1])));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));

  float psc0, ip0, psc1, ip1;
  safe_quant_scale(mx0, psc0, ip0);
  safe_quant_scale(mx1, psc1, ip1);
  if (l4 == 0) {
    s_psc[r0] = psc0;
    s_psc[r1] = psc1;
  }
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    int c0 = nt * 8 + l4 * 2;
    sP8[r0][c0 + 0] = quant_i8(p0[nt * 2 + 0], ip0);
    sP8[r0][c0 + 1] = quant_i8(p0[nt * 2 + 1], ip0);
    sP8[r1][c0 + 0] = quant_i8(p1[nt * 2 + 0], ip1);
    sP8[r1][c0 + 1] = quant_i8(p1[nt * 2 + 1], ip1);
  }
  __syncthreads();

  const float qg_sc0 = s_qsc[r0] * expf(s_gc[r0]);
  const float qg_sc1 = s_qsc[r1] * expf(s_gc[r1]);
  const int t0 = c * kGdnChunk + r0;
  const int t1 = c * kGdnChunk + r1;

  for (int vt = 0; vt < 4; ++vt) {
    int v_base = vt * 32;
    if (tid < 32) {
      s_hsc[tid] = H_snap_sc[hc_idx * 128 + v_base + tid];
      s_vnsc[tid] = Vnew_sc[hc_idx * 128 + v_base + tid];
    }
    const int4* h_src = reinterpret_cast<const int4*>(H_snap_i8 + hc_idx * 16384 + static_cast<size_t>(v_base) * 128);
    int4* h_dst = reinterpret_cast<int4*>(sB);
#pragma unroll
    for (int idx = tid; idx < 256; idx += 128) h_dst[idx] = h_src[idx];

    const int4* v_src = reinterpret_cast<const int4*>(Vnew_i8_T + hc_idx * (128 * 64) + static_cast<size_t>(v_base) * 64);
    int4* v_dst = reinterpret_cast<int4*>(sB + 4096);
    v_dst[tid] = v_src[tid];
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int n0 = nt * 8;
      int32_t acc_h[4] = {0, 0, 0, 0};
#pragma unroll
      for (int k0 = 0; k0 < 128; k0 += 32) {
        mma_k32_tile(acc_h, &sQ[0][0], 128, sB, 128, r0, r1, n0 + gid, k0, l4);
      }

      int32_t acc_p[4] = {0, 0, 0, 0};
#pragma unroll
      for (int k0 = 0; k0 < 64; k0 += 32) {
        mma_k32_tile(acc_p, &sP8[0][0], 64, sB + 4096, 64, r0, r1, n0 + gid, k0, l4);
      }

      int c0 = n0 + l4 * 2;
      int c1 = c0 + 1;
      if (t0 < T) {
        size_t o_off = (static_cast<size_t>(t0) * H + h) * 128 + v_base;
        *reinterpret_cast<__nv_bfloat162*>(&O_out[o_off + c0]) = __floats2bfloat162_rn(
            static_cast<float>(acc_h[0]) * qg_sc0 * s_hsc[c0] +
                static_cast<float>(acc_p[0]) * s_psc[r0] * s_vnsc[c0],
            static_cast<float>(acc_h[1]) * qg_sc0 * s_hsc[c1] +
                static_cast<float>(acc_p[1]) * s_psc[r0] * s_vnsc[c1]);
      }
      if (t1 < T) {
        size_t o_off = (static_cast<size_t>(t1) * H + h) * 128 + v_base;
        *reinterpret_cast<__nv_bfloat162*>(&O_out[o_off + c0]) = __floats2bfloat162_rn(
            static_cast<float>(acc_h[2]) * qg_sc1 * s_hsc[c0] +
                static_cast<float>(acc_p[2]) * s_psc[r1] * s_vnsc[c0],
            static_cast<float>(acc_h[3]) * qg_sc1 * s_hsc[c1] +
                static_cast<float>(acc_p[3]) * s_psc[r1] * s_vnsc[c1]);
      }
    }
    __syncthreads();
  }
}

}  // namespace

size_t gdn_solution_workspace_bytes(int T, int H, int D) {
  int Nc = (T + kGdnChunk - 1) / kGdnChunk;
  int Tp = Nc * kGdnChunk;
  size_t bytes = 0;
  bytes += 6 * align256(static_cast<size_t>(H) * Tp * sizeof(float));             // gc,beta,qsc,ksc,vsc,wsc
  bytes += align256(static_cast<size_t>(H) * Nc * sizeof(float));                 // gclast
  bytes += 5 * align256(static_cast<size_t>(H) * Tp * D * sizeof(int8_t));        // Q8,K8,K8_T,V8_T,W8
  bytes += align256(static_cast<size_t>(H) * Tp * D * sizeof(bf16));              // U_bf16
  bytes += align256(static_cast<size_t>(H) * Nc * D * D * sizeof(int8_t));        // H_snap_i8
  bytes += align256(static_cast<size_t>(H) * Nc * D * sizeof(float));             // H_snap_sc
  bytes += align256(static_cast<size_t>(H) * Nc * D * kGdnChunk * sizeof(int8_t));// Vnew_i8_T
  bytes += align256(static_cast<size_t>(H) * Nc * D * sizeof(float));             // Vnew_sc
  return bytes;
}

void gdn_solution_run(const __nv_bfloat16* qkv, const __nv_bfloat16* ab_in, const float* A_log,
                      const __nv_bfloat16* dt_bias, float* S_state, __nv_bfloat16* O_out, int T,
                      int H, int D, void* workspace, size_t /*workspace_bytes*/,
                      cublasHandle_t /*cublas*/, cudaStream_t stream) {
  if (T < kGdnChunk) {
    k_sol_gdn_recurrent_short<<<H * 4, 32, 0, stream>>>(qkv, ab_in, A_log, dt_bias, S_state, O_out,
                                                        T, H, D);
    return;
  }

  const int Nc = (T + kGdnChunk - 1) / kGdnChunk;
  const int Tp = Nc * kGdnChunk;
  const int batch_all = H * Nc;

  uint8_t* ptr = static_cast<uint8_t*>(workspace);
  auto alloc = [&](size_t n) -> void* {
    void* p = ptr;
    ptr += align256(n);
    return p;
  };

  size_t ht_f = static_cast<size_t>(H) * Tp * sizeof(float);
  size_t htd_i8 = static_cast<size_t>(H) * Tp * D * sizeof(int8_t);
  float* d_gc = static_cast<float*>(alloc(ht_f));
  float* d_beta = static_cast<float*>(alloc(ht_f));
  float* d_qsc = static_cast<float*>(alloc(ht_f));
  float* d_ksc = static_cast<float*>(alloc(ht_f));
  float* d_vsc = static_cast<float*>(alloc(ht_f));
  float* d_wsc = static_cast<float*>(alloc(ht_f));
  float* d_gclast = static_cast<float*>(alloc(static_cast<size_t>(batch_all) * sizeof(float)));

  int8_t* d_Q8 = static_cast<int8_t*>(alloc(htd_i8));
  int8_t* d_K8 = static_cast<int8_t*>(alloc(htd_i8));
  int8_t* d_K8_T = static_cast<int8_t*>(alloc(htd_i8));
  int8_t* d_V8_T = static_cast<int8_t*>(alloc(htd_i8));
  int8_t* d_W8 = static_cast<int8_t*>(alloc(htd_i8));
  bf16* d_U = static_cast<bf16*>(alloc(static_cast<size_t>(H) * Tp * D * sizeof(bf16)));

  int8_t* d_H_snap_i8 = static_cast<int8_t*>(alloc(static_cast<size_t>(batch_all) * D * D * sizeof(int8_t)));
  float* d_H_snap_sc = static_cast<float*>(alloc(static_cast<size_t>(batch_all) * D * sizeof(float)));
  int8_t* d_Vnew_i8_T = static_cast<int8_t*>(alloc(static_cast<size_t>(batch_all) * D * kGdnChunk * sizeof(int8_t)));
  float* d_Vnew_sc = static_cast<float*>(alloc(static_cast<size_t>(batch_all) * D * sizeof(float)));

  k_gdn_i8_prep<<<batch_all, 128, 0, stream>>>(qkv, ab_in, A_log, dt_bias, d_gc, d_beta, d_gclast,
                                               d_Q8, d_qsc, d_K8, d_K8_T, d_ksc, d_V8_T, d_vsc, T,
                                               Tp, H, Nc);

  k_gdn_i8_wy_prep<<<batch_all, 128, 0, stream>>>(d_K8, d_K8_T, d_ksc, d_V8_T, d_vsc, d_gc, d_beta,
                                                  d_W8, d_wsc, d_U, Tp, Nc);

  k_gdn_i8_inter_chunk<<<H * 8, 128, 0, stream>>>(d_W8, d_wsc, d_U, d_K8_T, d_ksc, d_gc, d_gclast,
                                                  S_state, d_H_snap_i8, d_H_snap_sc, d_Vnew_i8_T,
                                                  d_Vnew_sc, Tp, H, Nc);

  k_gdn_i8_output<<<batch_all, 128, 0, stream>>>(d_Q8, d_qsc, d_K8, d_ksc, d_gc, d_H_snap_i8,
                                                 d_H_snap_sc, d_Vnew_i8_T, d_Vnew_sc, O_out, T, Tp,
                                                 H, Nc);
}

}  // namespace finfer_kda
