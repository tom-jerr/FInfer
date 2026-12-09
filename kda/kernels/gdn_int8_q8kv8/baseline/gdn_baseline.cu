// Frozen baseline copied from FInfer src/models/qwen35_08b_cuda.cu @ dc6c8a0.
// Do NOT edit after task creation.

#include "../bench/gdn_abi.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace finfer_kda {
namespace {

using bf16 = __nv_bfloat16;

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

__global__ void k_base_gdn_recurrent_smem_splitv(const bf16* qkv, const bf16* ab_in,
                                                 const float* A_log, const bf16* dt_bias,
                                                 float* ssm_state_all, bf16* out,
                                                 int T, int H, int D) {
  const int blk = blockIdx.x;
  const int tile = blk & 3;
  const int h = blk >> 2;
  if (h >= H) return;
  const int lane = threadIdx.x;  // 0..31
  const int v_global = tile * 32 + lane;
  float* S = ssm_state_all + static_cast<size_t>(h) * D * D;

  __shared__ float s_tile[128][32];
  __shared__ float sq[128];
  __shared__ float sk[128];

#pragma unroll 4
  for (int k = 0; k < 128; ++k) {
    s_tile[k][lane] = S[k * 128 + v_global];
  }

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
    out[static_cast<size_t>(t) * (H * D) + h * D + v_global] = __float2bfloat16(o_val);
  }

#pragma unroll 4
  for (int k = 0; k < 128; ++k) {
    S[k * 128 + v_global] = s_tile[k][lane];
  }
}

__global__ void k_base_gdn_chunk_cumsum(const bf16* ab_in, const float* A_log, const bf16* dt_bias,
                                        float* gc_out, float* beta_out, float* gclast_out,
                                        int T, int Tp, int H, int Nc, int ab_stride) {
  const int blk = blockIdx.x;
  const int h = blk / Nc;
  const int c = blk % Nc;
  const int i = threadIdx.x;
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

__global__ void k_base_gdn_chunk_norm_pack(const bf16* qkv, const float* gc_in,
                                           const float* beta_in, const float* gclast_in,
                                           bf16* q_out, bf16* qg_out, bf16* k_out,
                                           bf16* kbeta_out, bf16* kbetag_out,
                                           bf16* kdecay_out, bf16* vbeta_out,
                                           int T, int Tp, int H, int Nc) {
  const int blk = blockIdx.x;
  const int h = blk / Tp;
  const int t = blk % Tp;
  const int lane = threadIdx.x;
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

__global__ void k_base_gdn_solve_tril_64(const float* kkt_f32, const float* gc_in, bf16* A_bf16,
                                         int Tp, int Nc) {
  const int blk = blockIdx.x;
  const int h = blk / Nc;
  const int c = blk % Nc;
  const int j = threadIdx.x;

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

__global__ void k_base_gdn_snap_and_decay_S(float* S_slot, bf16* H_snap, const float* gclast_in,
                                            int c, int H, int Nc) {
  const int h = blockIdx.x / 16;
  const int idx4 = (blockIdx.x % 16) * 256 + threadIdx.x;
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

__global__ void k_base_gdn_mask_decay_64(const float* P_f32, const float* gc_in, bf16* P_bf16,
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

__global__ void k_base_transpose_htd_to_thd(const bf16* O_htd, bf16* O_thd, int T, int Tp, int H) {
  int row = blockIdx.x;
  if (row >= T * H) return;
  int t = row / H;
  int h = row % H;
  int lane = threadIdx.x;
  const uint2* src = reinterpret_cast<const uint2*>(O_htd + (static_cast<size_t>(h) * Tp + t) * 128);
  uint2* dst = reinterpret_cast<uint2*>(O_thd + (static_cast<size_t>(t) * H + h) * 128);
  dst[lane] = src[lane];
}

// Row-major C[M, N] = alpha * op(A) @ op(B) + beta * C via col-major cuBLAS swap
void gemm_bf16_strided_batched(cublasHandle_t handle, const void* A, bool transA, int64_t strideA,
                               const void* B, bool transB, int64_t strideB, void* C,
                               int64_t strideC, bool out_fp32, int M, int N, int K, int batch,
                               float alpha = 1.0f, float beta = 0.0f) {
  cublasOperation_t op_b = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t op_a = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  int ldb = transB ? K : N;
  int lda = transA ? M : K;
  cudaDataType_t c_type = out_fp32 ? CUDA_R_32F : CUDA_R_16BF;
  cublasGemmStridedBatchedEx(handle, op_b, op_a, N, M, K, &alpha, B, CUDA_R_16BF, ldb, strideB, A,
                             CUDA_R_16BF, lda, strideA, &beta, C, c_type, N, strideC, batch,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

}  // namespace

size_t gdn_baseline_workspace_bytes(int T, int H, int D) {
  int Nc = (T + kGdnChunk - 1) / kGdnChunk;
  int Tp = Nc * kGdnChunk;
  size_t bytes = 0;
  bytes += align256(static_cast<size_t>(H) * Tp * sizeof(float));           // gc
  bytes += align256(static_cast<size_t>(H) * Tp * sizeof(float));           // beta
  bytes += align256(static_cast<size_t>(H) * Nc * sizeof(float));           // gclast
  bytes += 10 * align256(static_cast<size_t>(H) * Tp * D * sizeof(bf16));   // q,qg,k,kb,kbg,kd,vb,W,U,O
  bytes += align256(static_cast<size_t>(H) * Nc * kGdnChunk * kGdnChunk * sizeof(float));  // A_f32
  bytes += align256(static_cast<size_t>(H) * Nc * kGdnChunk * kGdnChunk * sizeof(bf16));   // A_bf16
  bytes += align256(static_cast<size_t>(H) * Nc * D * D * sizeof(bf16));                   // H_snap
  return bytes;
}

void gdn_baseline_run(const __nv_bfloat16* qkv, const __nv_bfloat16* ab_in, const float* A_log,
                      const __nv_bfloat16* dt_bias, float* S_state, __nv_bfloat16* O_out, int T,
                      int H, int D, void* workspace, size_t /*workspace_bytes*/,
                      cublasHandle_t cublas, cudaStream_t stream) {
  if (T < kGdnChunk) {
    k_base_gdn_recurrent_smem_splitv<<<H * 4, 32, 0, stream>>>(qkv, ab_in, A_log, dt_bias, S_state,
                                                               O_out, T, H, D);
    return;
  }

  cublasSetStream(cublas, stream);
  const int Nc = (T + kGdnChunk - 1) / kGdnChunk;
  const int Tp = Nc * kGdnChunk;
  const int batch_all = H * Nc;
  const int64_t str_cD = kGdnChunk * D;
  const int64_t str_c64 = kGdnChunk * kGdnChunk;
  const int64_t str_S = D * D;
  const int64_t str_hT = static_cast<int64_t>(Tp) * D;

  uint8_t* ptr = static_cast<uint8_t*>(workspace);
  auto alloc = [&](size_t n) -> void* {
    void* p = ptr;
    ptr += align256(n);
    return p;
  };

  float* d_gc = static_cast<float*>(alloc(static_cast<size_t>(H) * Tp * sizeof(float)));
  float* d_beta = static_cast<float*>(alloc(static_cast<size_t>(H) * Tp * sizeof(float)));
  float* d_gclast = static_cast<float*>(alloc(static_cast<size_t>(H) * Nc * sizeof(float)));
  size_t htd_bytes = static_cast<size_t>(H) * Tp * D * sizeof(bf16);
  bf16* d_q = static_cast<bf16*>(alloc(htd_bytes));
  bf16* d_qg = static_cast<bf16*>(alloc(htd_bytes));
  bf16* d_k = static_cast<bf16*>(alloc(htd_bytes));
  bf16* d_kb = static_cast<bf16*>(alloc(htd_bytes));
  bf16* d_kbg = static_cast<bf16*>(alloc(htd_bytes));
  bf16* d_kd = static_cast<bf16*>(alloc(htd_bytes));
  bf16* d_vb = static_cast<bf16*>(alloc(htd_bytes));
  bf16* d_W = static_cast<bf16*>(alloc(htd_bytes));
  bf16* d_U = static_cast<bf16*>(alloc(htd_bytes));
  bf16* d_O = static_cast<bf16*>(alloc(htd_bytes));
  float* d_A_f32 = static_cast<float*>(alloc(static_cast<size_t>(batch_all) * str_c64 * sizeof(float)));
  bf16* d_A_bf16 = static_cast<bf16*>(alloc(static_cast<size_t>(batch_all) * str_c64 * sizeof(bf16)));
  bf16* d_H_snap = static_cast<bf16*>(alloc(static_cast<size_t>(batch_all) * str_S * sizeof(bf16)));

  k_base_gdn_chunk_cumsum<<<batch_all, kGdnChunk, 0, stream>>>(ab_in, A_log, dt_bias, d_gc, d_beta,
                                                               d_gclast, T, Tp, H, Nc, 2 * H);
  k_base_gdn_chunk_norm_pack<<<H * Tp, 32, 0, stream>>>(qkv, d_gc, d_beta, d_gclast, d_q, d_qg, d_k,
                                                        d_kb, d_kbg, d_kd, d_vb, T, Tp, H, Nc);

  gemm_bf16_strided_batched(cublas, d_kb, false, str_cD, d_k, true, str_cD, d_A_f32, str_c64, true,
                            kGdnChunk, kGdnChunk, D, batch_all);
  k_base_gdn_solve_tril_64<<<batch_all, kGdnChunk, 0, stream>>>(d_A_f32, d_gc, d_A_bf16, Tp, Nc);
  gemm_bf16_strided_batched(cublas, d_A_bf16, false, str_c64, d_kbg, false, str_cD, d_W, str_cD,
                            false, kGdnChunk, D, kGdnChunk, batch_all);
  gemm_bf16_strided_batched(cublas, d_A_bf16, false, str_c64, d_vb, false, str_cD, d_U, str_cD,
                            false, kGdnChunk, D, kGdnChunk, batch_all);

  for (int c = 0; c < Nc; ++c) {
    k_base_gdn_snap_and_decay_S<<<H * 16, 256, 0, stream>>>(S_state, d_H_snap, d_gclast, c, H, Nc);
    gemm_bf16_strided_batched(cublas, d_W + c * str_cD, false, str_hT, d_H_snap + c * str_S, false,
                              static_cast<int64_t>(Nc) * str_S, d_U + c * str_cD, str_hT, false,
                              kGdnChunk, D, D, H, -1.0f, 1.0f);
    gemm_bf16_strided_batched(cublas, d_kd + c * str_cD, true, str_hT, d_U + c * str_cD, false,
                              str_hT, S_state, str_S, true, D, D, kGdnChunk, H, 1.0f, 1.0f);
  }

  gemm_bf16_strided_batched(cublas, d_q, false, str_cD, d_k, true, str_cD, d_A_f32, str_c64, true,
                            kGdnChunk, kGdnChunk, D, batch_all);
  k_base_gdn_mask_decay_64<<<batch_all, kGdnChunk, 0, stream>>>(d_A_f32, d_gc, d_A_bf16, Tp, Nc);
  gemm_bf16_strided_batched(cublas, d_qg, false, str_cD, d_H_snap, false, str_S, d_O, str_cD, false,
                            kGdnChunk, D, D, batch_all, 1.0f, 0.0f);
  gemm_bf16_strided_batched(cublas, d_A_bf16, false, str_c64, d_U, false, str_cD, d_O, str_cD,
                            false, kGdnChunk, D, kGdnChunk, batch_all, 1.0f, 1.0f);
  k_base_transpose_htd_to_thd<<<T * H, 32, 0, stream>>>(d_O, O_out, T, Tp, H);
}

}  // namespace finfer_kda
