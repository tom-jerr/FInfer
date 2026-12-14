// SM89 (Ada Lovelace) Split-KV Paged Decode & Tensor-Core Paged Prefill Attention over FP8 E4M3 NHD KV Cache
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int kMaxSplits = 8;
constexpr int kDecodeWarpsPerBlock = 4;
constexpr int kDecodeSubWarpThreads = 8;
constexpr int kDecodeSubWarpsPerWarp = 32 / kDecodeSubWarpThreads; // 4
constexpr int kDecodeSubWarpsPerBlock = kDecodeWarpsPerBlock * kDecodeSubWarpsPerWarp; // 16
constexpr int kHeadDim = 128;
constexpr float kLog2e = 1.4426950408889634f;

// ============================================================================
// Decode Attention: 8-thread subwarp x 128-bit uint4 loads, page-outer loop,
// log2/exp2f online softmax, register-level cross-subwarp merge, and fused
// single-kernel output when num_splits == 1.
// ============================================================================
template <int GQA_GROUP, bool SINGLE_SPLIT>
__global__ void __launch_bounds__(kDecodeWarpsPerBlock * 32) fp8_paged_decode_split_sm89_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [B, num_qo_heads, 128]
    const uint8_t* __restrict__ KV_cache,         // [num_pages, 2, page_size, num_kv_heads, 128]
    const int32_t* __restrict__ kv_indptr,        // [B + 1]
    const int32_t* __restrict__ kv_indices,       // [total_pages]
    const int32_t* __restrict__ kv_last_page_len, // [B]
    float qk_log2_scale,                          // sm_scale * k_scale * log2(e)
    float v_scale,
    int num_splits,
    float* __restrict__ ws_o,                     // [B, num_kv_heads, max_splits, GQA_GROUP, 128]
    float* __restrict__ ws_lse,                   // [B, num_kv_heads, max_splits, GQA_GROUP]
    __nv_bfloat16* __restrict__ Out,              // used when SINGLE_SPLIT == true
    int num_kv_heads,
    int page_size) {
    const int b = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int split_id = SINGLE_SPLIT ? 0 : blockIdx.z;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int sub_id = lane >> 3;       // 0..3 within warp
    const int sub_lane = lane & 7;      // 0..7 within subwarp
    const int global_sw = tid >> 3;     // 0..15 across block
    const int d_base = sub_lane * 16;   // 16 elements per thread -> 8 * 16 = 128

    const int p_begin = kv_indptr[b];
    const int p_end = kv_indptr[b + 1];
    const int num_pages = p_end - p_begin;
    const int last_len = kv_last_page_len[b];

    const int pages_per_split = SINGLE_SPLIT ? num_pages : ((num_pages + num_splits - 1) / num_splits);
    const int lp_start = SINGLE_SPLIT ? 0 : (split_id * pages_per_split);
    const int lp_end = SINGLE_SPLIT ? num_pages : min(num_pages, lp_start + pages_per_split);

    __nv_bfloat162 q_bf2[GQA_GROUP][8];
    float o_reg[GQA_GROUP][16];
    float m_reg[GQA_GROUP];
    float d_reg[GQA_GROUP];

    const int num_qo_heads = num_kv_heads * GQA_GROUP;
    const int qo_h0 = kv_h * GQA_GROUP;

#pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        const __nv_bfloat16* q_ptr = Q + (static_cast<size_t>(b) * num_qo_heads + (qo_h0 + g)) * kHeadDim + d_base;
        const uint4 q_u4_0 = __ldg(reinterpret_cast<const uint4*>(q_ptr));
        const uint4 q_u4_1 = __ldg(reinterpret_cast<const uint4*>(q_ptr + 8));
        const __nv_bfloat16* qh0 = reinterpret_cast<const __nv_bfloat16*>(&q_u4_0);
        const __nv_bfloat16* qh1 = reinterpret_cast<const __nv_bfloat16*>(&q_u4_1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q_bf2[g][i] = __floats2bfloat162_rn(
                __bfloat162float(qh0[i * 2]) * qk_log2_scale,
                __bfloat162float(qh0[i * 2 + 1]) * qk_log2_scale);
            q_bf2[g][i + 4] = __floats2bfloat162_rn(
                __bfloat162float(qh1[i * 2]) * qk_log2_scale,
                __bfloat162float(qh1[i * 2 + 1]) * qk_log2_scale);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            o_reg[g][i] = 0.0f;
        }
        m_reg[g] = -INFINITY;
        d_reg[g] = 0.0f;
    }

    const size_t kv_page_stride = static_cast<size_t>(2) * page_size * num_kv_heads * kHeadDim;
    const size_t kv_half_stride = static_cast<size_t>(page_size) * num_kv_heads * kHeadDim;
    const size_t kv_tok_stride = static_cast<size_t>(num_kv_heads) * kHeadDim;
    const size_t kv_head_d_off = static_cast<size_t>(kv_h) * kHeadDim + d_base;

    for (int lp = lp_start; lp < lp_end; ++lp) {
        const int phys_page = __ldg(kv_indices + p_begin + lp);
        const int valid_toks = (lp == num_pages - 1) ? last_len : page_size;
        const uint8_t* page_ptr = KV_cache + static_cast<size_t>(phys_page) * kv_page_stride;

        for (int t = global_sw; t < valid_toks; t += kDecodeSubWarpsPerBlock) {
            const size_t in_half_off = static_cast<size_t>(t) * kv_tok_stride + kv_head_d_off;
            const uint4 k_u4 = __ldg(reinterpret_cast<const uint4*>(page_ptr + in_half_off));
            const uint4 v_u4 = __ldg(reinterpret_cast<const uint4*>(page_ptr + kv_half_stride + in_half_off));

            float dots[GQA_GROUP];
#pragma unroll
            for (int g = 0; g < GQA_GROUP; ++g) dots[g] = 0.0f;

            const uint32_t k_words[4] = {k_u4.x, k_u4.y, k_u4.z, k_u4.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const __half2_raw kh01 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(k_words[w] & 0xFFFFu), __NV_E4M3);
                const __half2_raw kh23 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(k_words[w] >> 16), __NV_E4M3);
                const float2 kf01 = __half22float2(*reinterpret_cast<const __half2*>(&kh01));
                const float2 kf23 = __half22float2(*reinterpret_cast<const __half2*>(&kh23));
#pragma unroll
                for (int g = 0; g < GQA_GROUP; ++g) {
                    const float2 qf01 = __bfloat1622float2(q_bf2[g][w * 2]);
                    const float2 qf23 = __bfloat1622float2(q_bf2[g][w * 2 + 1]);
                    dots[g] = fmaf(qf01.x, kf01.x, dots[g]);
                    dots[g] = fmaf(qf01.y, kf01.y, dots[g]);
                    dots[g] = fmaf(qf23.x, kf23.x, dots[g]);
                    dots[g] = fmaf(qf23.y, kf23.y, dots[g]);
                }
            }

            float p_arr[GQA_GROUP];
            float alpha_arr[GQA_GROUP];
#pragma unroll
            for (int g = 0; g < GQA_GROUP; ++g) {
                float dot = dots[g];
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
                const float m_new = fmaxf(m_reg[g], dot);
                const float alpha = isfinite(m_reg[g]) ? exp2f(m_reg[g] - m_new) : 0.0f;
                const float p = exp2f(dot - m_new);
                d_reg[g] = d_reg[g] * alpha + p;
                m_reg[g] = m_new;
                alpha_arr[g] = alpha;
                p_arr[g] = p;
            }

            const uint32_t v_words[4] = {v_u4.x, v_u4.y, v_u4.z, v_u4.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const __half2_raw vh01 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(v_words[w] & 0xFFFFu), __NV_E4M3);
                const __half2_raw vh23 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(v_words[w] >> 16), __NV_E4M3);
                const float2 vf01 = __half22float2(*reinterpret_cast<const __half2*>(&vh01));
                const float2 vf23 = __half22float2(*reinterpret_cast<const __half2*>(&vh23));
                const int base = w * 4;
#pragma unroll
                for (int g = 0; g < GQA_GROUP; ++g) {
                    const float a = alpha_arr[g];
                    const float p = p_arr[g];
                    o_reg[g][base + 0] = fmaf(p, vf01.x, o_reg[g][base + 0] * a);
                    o_reg[g][base + 1] = fmaf(p, vf01.y, o_reg[g][base + 1] * a);
                    o_reg[g][base + 2] = fmaf(p, vf23.x, o_reg[g][base + 2] * a);
                    o_reg[g][base + 3] = fmaf(p, vf23.y, o_reg[g][base + 3] * a);
                }
            }
        }
    }

    // Intra-warp reduction across 4 subwarps (offsets 16, 8) using warp shuffles -> ZERO SMEM needed
#pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
#pragma unroll
        for (int off = 16; off >= 8; off >>= 1) {
            const float m_other = __shfl_xor_sync(0xFFFFFFFFu, m_reg[g], off);
            const float d_other = __shfl_xor_sync(0xFFFFFFFFu, d_reg[g], off);
            const float m_new = fmaxf(m_reg[g], m_other);
            const float a_self = isfinite(m_reg[g]) ? exp2f(m_reg[g] - m_new) : 0.0f;
            const float a_other = isfinite(m_other) ? exp2f(m_other - m_new) : 0.0f;
            d_reg[g] = d_reg[g] * a_self + d_other * a_other;
            m_reg[g] = m_new;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float o_other = __shfl_xor_sync(0xFFFFFFFFu, o_reg[g][i], off);
                o_reg[g][i] = o_reg[g][i] * a_self + o_other * a_other;
            }
        }
    }

    // Cross-warp reduction in SMEM over kDecodeWarpsPerBlock = 4 warps (sub_id == 0 holds each warp's total)
    __shared__ float s_m[kDecodeWarpsPerBlock][GQA_GROUP];
    __shared__ float s_d[kDecodeWarpsPerBlock][GQA_GROUP];
    __shared__ float s_o[kDecodeWarpsPerBlock][GQA_GROUP][kHeadDim];

    if (sub_id == 0) {
#pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            if (sub_lane == 0) {
                s_m[warp_id][g] = m_reg[g];
                s_d[warp_id][g] = d_reg[g];
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                s_o[warp_id][g][d_base + i] = o_reg[g][i];
            }
        }
    }
    __syncthreads();

    const int d_idx = tid; // 0..127
    const size_t ws_base = (((static_cast<size_t>(b) * num_kv_heads + kv_h) * kMaxSplits + split_id) * GQA_GROUP);
#pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        float m_max = -INFINITY;
#pragma unroll
        for (int w = 0; w < kDecodeWarpsPerBlock; ++w) {
            m_max = fmaxf(m_max, s_m[w][g]);
        }
        float d_tot = 0.0f;
        float o_tot = 0.0f;
        if (isfinite(m_max)) {
#pragma unroll
            for (int w = 0; w < kDecodeWarpsPerBlock; ++w) {
                const float mw = s_m[w][g];
                if (isfinite(mw)) {
                    const float sc = exp2f(mw - m_max);
                    d_tot += s_d[w][g] * sc;
                    o_tot += s_o[w][g][d_idx] * sc;
                }
            }
        }
        const float inv_d = (d_tot > 0.0f) ? (1.0f / d_tot) : 0.0f;
        if constexpr (SINGLE_SPLIT) {
            Out[(static_cast<size_t>(b) * num_qo_heads + (qo_h0 + g)) * kHeadDim + d_idx] =
                __float2bfloat16(o_tot * inv_d * v_scale);
        } else {
            ws_o[(ws_base + g) * kHeadDim + d_idx] = o_tot * inv_d * v_scale;
            if (d_idx == 0) {
                ws_lse[ws_base + g] = (d_tot > 0.0f) ? (m_max + log2f(d_tot)) : -INFINITY;
            }
        }
    }
}

__global__ void __launch_bounds__(kHeadDim) fp8_paged_decode_reduce_sm89_kernel(
    const float* __restrict__ ws_o,   // [B, num_kv_heads, kMaxSplits, GQA_GROUP, 128]
    const float* __restrict__ ws_lse, // [B, num_kv_heads, kMaxSplits, GQA_GROUP]
    __nv_bfloat16* __restrict__ Out,  // [B, num_qo_heads, 128]
    int num_kv_heads,
    int gqa_group,
    int num_splits) {
    const int b = blockIdx.x;
    const int qo_h = blockIdx.y;
    const int kv_h = qo_h / gqa_group;
    const int g = qo_h % gqa_group;
    const int d_idx = threadIdx.x; // 0..127

    float lse_vals[kMaxSplits];
    float m_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        const size_t lse_idx = (((static_cast<size_t>(b) * num_kv_heads + kv_h) * kMaxSplits + s) * gqa_group) + g;
        const float v = ws_lse[lse_idx];
        lse_vals[s] = v;
        m_max = fmaxf(m_max, v);
    }

    float d_tot = 0.0f;
    float o_tot = 0.0f;
    if (isfinite(m_max)) {
        for (int s = 0; s < num_splits; ++s) {
            if (isfinite(lse_vals[s])) {
                const float w = exp2f(lse_vals[s] - m_max);
                const size_t o_idx =
                    ((((static_cast<size_t>(b) * num_kv_heads + kv_h) * kMaxSplits + s) * gqa_group) + g) * kHeadDim + d_idx;
                d_tot += w;
                o_tot += ws_o[o_idx] * w;
            }
        }
    }
    const float out_f = (d_tot > 0.0f) ? (o_tot / d_tot) : 0.0f;
    const int num_qo_heads = num_kv_heads * gqa_group;
    Out[(static_cast<size_t>(b) * num_qo_heads + qo_h) * kHeadDim + d_idx] = __float2bfloat16(out_f);
}

// ============================================================================
// Prefill Attention: SM89 FP8 Tensor-Core Causal Paged FlashAttention (Br=64, Bc=64, D=128)
// Q BF16 quantized per-block on-the-fly to FP8 E4M3 -> Q_fp8 @ K_fp8^T via m16n8k32
// -> log2/exp2f online softmax + P_fp8 -> P_fp8 @ V_fp8 via m16n8k32.
// ============================================================================
constexpr int kPreBr = 64;
constexpr int kPreBc = 64;
constexpr int kPreWarps = 4;
constexpr int kPreSqStride = kHeadDim + 16;   // 144 bytes (16B aligned)
constexpr int kPreSpStride = kPreBc + 16;     // 80 bytes  (16B aligned)
constexpr int kPreSvtStride = kPreBc + 16;    // 80 bytes  (16B aligned)

__global__ void __launch_bounds__(kPreWarps * 32) fp8_paged_prefill_sm89_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [total_q, num_qo_heads, 128]
    const uint8_t* __restrict__ KV_cache,         // [num_pages, 2, page_size, num_kv_heads, 128]
    const int32_t* __restrict__ qo_indptr,        // [B + 1]
    const int32_t* __restrict__ kv_indptr,        // [B + 1]
    const int32_t* __restrict__ kv_indices,       // [total_pages]
    const int32_t* __restrict__ kv_last_page_len, // [B]
    float k_scale,
    float v_scale,
    float sm_scale,
    __nv_bfloat16* __restrict__ Out,              // [total_q, num_qo_heads, 128]
    int num_qo_heads,
    int num_kv_heads,
    int gqa_group,
    int page_size) {
    const int qo_h = blockIdx.x;
    const int q_blk = blockIdx.y;
    const int b = blockIdx.z;

    const int q_begin = qo_indptr[b];
    const int q_end = qo_indptr[b + 1];
    const int q_len = q_end - q_begin;
    const int q_start = q_blk * kPreBr;
    if (q_start >= q_len) return;

    const int kv_h = qo_h / gqa_group;
    const int p_begin = kv_indptr[b];
    const int p_end = kv_indptr[b + 1];
    const int num_pages = p_end - p_begin;
    const int last_len = kv_last_page_len[b];
    const int kv_len = (num_pages > 0) ? ((num_pages - 1) * page_size + last_len) : 0;
    const int causal_offset = kv_len - q_len;
    const int max_q_pos = causal_offset + min(q_len, q_start + kPreBr) - 1;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;

    if (kv_len <= 0 || max_q_pos < 0) {
        for (int idx = tid; idx < kPreBr * 16; idx += 128) {
            const int r = idx >> 4;
            const int d_base = (idx & 15) * 8;
            if (q_start + r < q_len) {
                *reinterpret_cast<uint4*>(
                    Out + (static_cast<size_t>(q_begin + q_start + r) * num_qo_heads + qo_h) * kHeadDim + d_base) =
                    make_uint4(0, 0, 0, 0);
            }
        }
        return;
    }

    __shared__ __align__(16) uint8_t sQ[kPreBr * kPreSqStride];   // 9,216 B
    __shared__ __align__(16) uint8_t sK[kPreBc * kPreSqStride];   // 9,216 B
    __shared__ __align__(16) uint8_t sP[kPreBr * kPreSpStride];   // 5,120 B
    __shared__ __align__(16) uint8_t sVt[kHeadDim * kPreSvtStride]; // 10,240 B
    __shared__ float sQMax[kPreWarps];
    __shared__ int sTilePages[16];

    // Step 1: Load Q_bf16[Br=64, 128] into registers, compute block-wide absmax, quantize -> sQ
    // 64 * 128 BF16 elements = 512 chunks of 16 elements? Use 4 chunks of 16 BF16 per thread (64*8=512 uint4*2=1024 uint4 -> 8 uint4 per thread).
    uint4 q_raw0[4], q_raw1[4];
    float local_max = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int row_grp = tid + step * 128; // 0..511
        const int r = row_grp >> 3;           // 0..63
        const int d_base = (row_grp & 7) << 4; // 0,16,...,112 (16 bf16 per chunk)
        if (q_start + r < q_len) {
            const __nv_bfloat16* qp =
                Q + (static_cast<size_t>(q_begin + q_start + r) * num_qo_heads + qo_h) * kHeadDim + d_base;
            q_raw0[step] = __ldg(reinterpret_cast<const uint4*>(qp));
            q_raw1[step] = __ldg(reinterpret_cast<const uint4*>(qp + 8));
            const __nv_bfloat16* p0 = reinterpret_cast<const __nv_bfloat16*>(&q_raw0[step]);
            const __nv_bfloat16* p1 = reinterpret_cast<const __nv_bfloat16*>(&q_raw1[step]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                local_max = fmaxf(local_max, fabsf(__bfloat162float(p0[i])));
                local_max = fmaxf(local_max, fabsf(__bfloat162float(p1[i])));
            }
        } else {
            q_raw0[step] = make_uint4(0, 0, 0, 0);
            q_raw1[step] = make_uint4(0, 0, 0, 0);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    if (lane == 0) sQMax[warp_id] = local_max;
    __syncthreads();

    float blk_absmax = 0.0f;
#pragma unroll
    for (int w = 0; w < kPreWarps; ++w) blk_absmax = fmaxf(blk_absmax, sQMax[w]);
    const float q_scale = fmaxf(blk_absmax / 448.0f, 1e-6f);
    const float inv_q_scale = 1.0f / q_scale;

#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int row_grp = tid + step * 128;
        const int r = row_grp >> 3;
        const int d_base = (row_grp & 7) << 4;
        const __nv_bfloat16* p0 = reinterpret_cast<const __nv_bfloat16*>(&q_raw0[step]);
        const __nv_bfloat16* p1 = reinterpret_cast<const __nv_bfloat16*>(&q_raw1[step]);
        uint32_t packed_u32[4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const __nv_bfloat16* src = (u == 0) ? p0 : p1;
            const __half2 h0 = __floats2half2_rn(
                __bfloat162float(src[0]) * inv_q_scale, __bfloat162float(src[1]) * inv_q_scale);
            const __half2 h1 = __floats2half2_rn(
                __bfloat162float(src[2]) * inv_q_scale, __bfloat162float(src[3]) * inv_q_scale);
            const __half2 h2 = __floats2half2_rn(
                __bfloat162float(src[4]) * inv_q_scale, __bfloat162float(src[5]) * inv_q_scale);
            const __half2 h3 = __floats2half2_rn(
                __bfloat162float(src[6]) * inv_q_scale, __bfloat162float(src[7]) * inv_q_scale);
            const uint16_t f0 = static_cast<uint16_t>(
                __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h0), __NV_SATFINITE, __NV_E4M3));
            const uint16_t f1 = static_cast<uint16_t>(
                __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h1), __NV_SATFINITE, __NV_E4M3));
            const uint16_t f2 = static_cast<uint16_t>(
                __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h2), __NV_SATFINITE, __NV_E4M3));
            const uint16_t f3 = static_cast<uint16_t>(
                __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h3), __NV_SATFINITE, __NV_E4M3));
            packed_u32[u * 2 + 0] = static_cast<uint32_t>(f0) | (static_cast<uint32_t>(f1) << 16);
            packed_u32[u * 2 + 1] = static_cast<uint32_t>(f2) | (static_cast<uint32_t>(f3) << 16);
        }
        *reinterpret_cast<uint4*>(sQ + r * kPreSqStride + d_base) =
            make_uint4(packed_u32[0], packed_u32[1], packed_u32[2], packed_u32[3]);
    }
    __syncthreads();

    float o_acc[16][4];
#pragma unroll
    for (int di = 0; di < 16; ++di)
#pragma unroll
        for (int r = 0; r < 4; ++r)
            o_acc[di][r] = 0.0f;

    float m0 = -INFINITY, m1 = -INFINITY;
    float d0 = 0.0f, d1 = 0.0f;

    const float qk_log2_scale = q_scale * k_scale * sm_scale * kLog2e;
    const size_t kv_page_stride = static_cast<size_t>(2) * page_size * num_kv_heads * kHeadDim;
    const size_t kv_half_stride = static_cast<size_t>(page_size) * num_kv_heads * kHeadDim;
    const size_t kv_tok_stride = static_cast<size_t>(num_kv_heads) * kHeadDim;

    const int kv_end_limit = min(kv_len, max_q_pos + 1);
    const int num_kv_tiles = (kv_end_limit + kPreBc - 1) / kPreBc;
    const int warp_q_row = warp_id * 16;
    const int qr0 = warp_q_row + group;
    const int qr1 = qr0 + 8;

    for (int kt = 0; kt < num_kv_tiles; ++kt) {
        const int kv_tile_start = kt * kPreBc;
        const int first_page = kv_tile_start / page_size;
        if (tid < 16) {
            const int p_idx = first_page + tid;
            sTilePages[tid] = (p_idx < num_pages) ? __ldg(kv_indices + p_begin + p_idx) : 0;
        }
        __syncthreads();

        // Step 2: Load K[Bc=64, 128] into sK and V[Bc=64, 128] transposed into sVt
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int idx = tid + step * 128; // 0..511
            const int t = idx >> 3;           // 0..63
            const int d_base = (idx & 7) << 4;
            const int kv_pos = kv_tile_start + t;
            uint4 k_u4 = make_uint4(0, 0, 0, 0);
            uint4 v_u4 = make_uint4(0, 0, 0, 0);
            if (kv_pos < kv_end_limit) {
                const int page_slot = (page_size == 16) ? (kv_pos >> 4) : (kv_pos / page_size);
                const int page_off = (page_size == 16) ? (kv_pos & 15) : (kv_pos % page_size);
                const int rel_slot = page_slot - first_page;
                const int phys_page =
                    (rel_slot >= 0 && rel_slot < 16) ? sTilePages[rel_slot] : __ldg(kv_indices + p_begin + page_slot);
                const uint8_t* page_ptr = KV_cache + static_cast<size_t>(phys_page) * kv_page_stride;
                const size_t off =
                    static_cast<size_t>(page_off) * kv_tok_stride + static_cast<size_t>(kv_h) * kHeadDim + d_base;
                k_u4 = __ldg(reinterpret_cast<const uint4*>(page_ptr + off));
                v_u4 = __ldg(reinterpret_cast<const uint4*>(page_ptr + kv_half_stride + off));
            }
            *reinterpret_cast<uint4*>(sK + t * kPreSqStride + d_base) = k_u4;
            const uint8_t* vb = reinterpret_cast<const uint8_t*>(&v_u4);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                sVt[(d_base + i) * kPreSvtStride + t] = vb[i];
            }
        }
        __syncthreads();

        // Step 3: S[64, 64] = Q_fp8[64, 128] @ K_fp8[64, 128]^T
        float s_acc[8][4];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r)
                s_acc[ni][r] = 0.0f;

#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int k_off = kk * 32;
            uint32_t a_frag[4];
            a_frag[0] = *reinterpret_cast<const uint32_t*>(sQ + qr0 * kPreSqStride + k_off + tid_g * 4);
            a_frag[1] = *reinterpret_cast<const uint32_t*>(sQ + qr1 * kPreSqStride + k_off + tid_g * 4);
            a_frag[2] = *reinterpret_cast<const uint32_t*>(sQ + qr0 * kPreSqStride + k_off + 16 + tid_g * 4);
            a_frag[3] = *reinterpret_cast<const uint32_t*>(sQ + qr1 * kPreSqStride + k_off + 16 + tid_g * 4);

#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int kr = ni * 8 + group;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sK + kr * kPreSqStride + k_off + tid_g * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sK + kr * kPreSqStride + k_off + 16 + tid_g * 4);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s_acc[ni][0]), "+f"(s_acc[ni][1]), "+f"(s_acc[ni][2]), "+f"(s_acc[ni][3])
                    : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b0), "r"(b1));
            }
        }

        // Step 4: Causal mask + online softmax (rows qr0, qr1) + store P_fp8 to sP
        const int q_abs0 = causal_offset + q_start + qr0;
        const int q_abs1 = causal_offset + q_start + qr1;
        const bool q_valid0 = (q_start + qr0 < q_len);
        const bool q_valid1 = (q_start + qr1 < q_len);

        float row_max0 = -INFINITY;
        float row_max1 = -INFINITY;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = kv_tile_start + ni * 8 + tid_g * 2;
            const int c1 = c0 + 1;
            const float s00 = (q_valid0 && c0 < kv_end_limit && c0 <= q_abs0) ? (s_acc[ni][0] * qk_log2_scale) : -INFINITY;
            const float s01 = (q_valid0 && c1 < kv_end_limit && c1 <= q_abs0) ? (s_acc[ni][1] * qk_log2_scale) : -INFINITY;
            const float s10 = (q_valid1 && c0 < kv_end_limit && c0 <= q_abs1) ? (s_acc[ni][2] * qk_log2_scale) : -INFINITY;
            const float s11 = (q_valid1 && c1 < kv_end_limit && c1 <= q_abs1) ? (s_acc[ni][3] * qk_log2_scale) : -INFINITY;
            s_acc[ni][0] = s00;
            s_acc[ni][1] = s01;
            s_acc[ni][2] = s10;
            s_acc[ni][3] = s11;
            row_max0 = fmaxf(row_max0, fmaxf(s00, s01));
            row_max1 = fmaxf(row_max1, fmaxf(s10, s11));
        }

#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xFFFFFFFFu, row_max0, off));
            row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xFFFFFFFFu, row_max1, off));
        }

        const float m_new0 = fmaxf(m0, row_max0);
        const float m_new1 = fmaxf(m1, row_max1);
        const float alpha0 = (isfinite(m0) && isfinite(m_new0)) ? exp2f(m0 - m_new0) : 0.0f;
        const float alpha1 = (isfinite(m1) && isfinite(m_new1)) ? exp2f(m1 - m_new1) : 0.0f;

#pragma unroll
        for (int di = 0; di < 16; ++di) {
            o_acc[di][0] *= alpha0;
            o_acc[di][1] *= alpha0;
            o_acc[di][2] *= alpha1;
            o_acc[di][3] *= alpha1;
        }

        float row_sum0 = 0.0f;
        float row_sum1 = 0.0f;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const float e00 = (isfinite(s_acc[ni][0]) && isfinite(m_new0)) ? exp2f(s_acc[ni][0] - m_new0) : 0.0f;
            const float e01 = (isfinite(s_acc[ni][1]) && isfinite(m_new0)) ? exp2f(s_acc[ni][1] - m_new0) : 0.0f;
            const float e10 = (isfinite(s_acc[ni][2]) && isfinite(m_new1)) ? exp2f(s_acc[ni][2] - m_new1) : 0.0f;
            const float e11 = (isfinite(s_acc[ni][3]) && isfinite(m_new1)) ? exp2f(s_acc[ni][3] - m_new1) : 0.0f;
            row_sum0 += e00 + e01;
            row_sum1 += e10 + e11;

            const __half2 h0 = __floats2half2_rn(e00 * 448.0f, e01 * 448.0f);
            const __half2 h1 = __floats2half2_rn(e10 * 448.0f, e11 * 448.0f);
            const uint16_t p0_u16 = static_cast<uint16_t>(
                __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h0), __NV_SATFINITE, __NV_E4M3));
            const uint16_t p1_u16 = static_cast<uint16_t>(
                __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h1), __NV_SATFINITE, __NV_E4M3));
            const int sp_col = ni * 8 + tid_g * 2;
            *reinterpret_cast<uint16_t*>(sP + qr0 * kPreSpStride + sp_col) = p0_u16;
            *reinterpret_cast<uint16_t*>(sP + qr1 * kPreSpStride + sp_col) = p1_u16;
        }

#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            row_sum0 += __shfl_xor_sync(0xFFFFFFFFu, row_sum0, off);
            row_sum1 += __shfl_xor_sync(0xFFFFFFFFu, row_sum1, off);
        }
        d0 = d0 * alpha0 + row_sum0;
        d1 = d1 * alpha1 + row_sum1;
        m0 = m_new0;
        m1 = m_new1;
        __syncthreads();

        // Step 5: O_acc[64, 128] += P_fp8[64, 64] @ V_fp8[64, 128]
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int t_off = kk * 32;
            uint32_t a_frag[4];
            a_frag[0] = *reinterpret_cast<const uint32_t*>(sP + qr0 * kPreSpStride + t_off + tid_g * 4);
            a_frag[1] = *reinterpret_cast<const uint32_t*>(sP + qr1 * kPreSpStride + t_off + tid_g * 4);
            a_frag[2] = *reinterpret_cast<const uint32_t*>(sP + qr0 * kPreSpStride + t_off + 16 + tid_g * 4);
            a_frag[3] = *reinterpret_cast<const uint32_t*>(sP + qr1 * kPreSpStride + t_off + 16 + tid_g * 4);

#pragma unroll
            for (int di = 0; di < 16; ++di) {
                const int d_row = di * 8 + group;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sVt + d_row * kPreSvtStride + t_off + tid_g * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sVt + d_row * kPreSvtStride + t_off + 16 + tid_g * 4);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(o_acc[di][0]), "+f"(o_acc[di][1]), "+f"(o_acc[di][2]), "+f"(o_acc[di][3])
                    : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    // Step 6: Epilogue normalize by (v_scale / (448 * d)) and write BF16 output
    const float out_sc0 = (d0 > 0.0f) ? (v_scale / (448.0f * d0)) : 0.0f;
    const float out_sc1 = (d1 > 0.0f) ? (v_scale / (448.0f * d1)) : 0.0f;
    const int r0 = q_start + qr0;
    const int r1 = q_start + qr1;
    if (r0 < q_len) {
        __nv_bfloat16* out0 = Out + (static_cast<size_t>(q_begin + r0) * num_qo_heads + qo_h) * kHeadDim;
#pragma unroll
        for (int di = 0; di < 16; ++di) {
            const int c0 = di * 8 + tid_g * 2;
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(o_acc[di][0] * out_sc0, o_acc[di][1] * out_sc0);
            *reinterpret_cast<__nv_bfloat162*>(out0 + c0) = b2;
        }
    }
    if (r1 < q_len) {
        __nv_bfloat16* out1 = Out + (static_cast<size_t>(q_begin + r1) * num_qo_heads + qo_h) * kHeadDim;
#pragma unroll
        for (int di = 0; di < 16; ++di) {
            const int c0 = di * 8 + tid_g * 2;
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(o_acc[di][2] * out_sc1, o_acc[di][3] * out_sc1);
            *reinterpret_cast<__nv_bfloat162*>(out1 + c0) = b2;
        }
    }
}

}  // namespace

extern "C" int finfer_adallm_fp8_paged_decode_attention(
    const void* q_bf16,
    const void* kv_cache_fp8,
    const int32_t* kv_indptr,
    const int32_t* kv_indices,
    const int32_t* kv_last_page_len,
    float k_scale,
    float v_scale,
    float sm_scale,
    float* ws_o,
    float* ws_lse,
    void* out_bf16,
    int B,
    int num_qo_heads,
    int num_kv_heads,
    int head_dim,
    int page_size,
    cudaStream_t stream) {
    if (B <= 0 || num_kv_heads <= 0 || head_dim != kHeadDim || (num_qo_heads % num_kv_heads) != 0) {
        return -1;
    }
    const int gqa_group = num_qo_heads / num_kv_heads;
    const auto* Q = static_cast<const __nv_bfloat16*>(q_bf16);
    const auto* KV = static_cast<const uint8_t*>(kv_cache_fp8);
    auto* O = static_cast<__nv_bfloat16*>(out_bf16);
    const float qk_log2_scale = sm_scale * k_scale * kLog2e;

    // Adaptive Split-KV based on static (B * num_kv_heads) occupancy
    const int kv_work = B * num_kv_heads;
    int num_splits = 8;
    if (kv_work >= 48) {
        num_splits = 1;
    } else if (kv_work >= 24) {
        num_splits = 2;
    } else if (kv_work >= 12) {
        num_splits = 4;
    }

    const dim3 block1(kDecodeWarpsPerBlock * 32, 1, 1);
    if (num_splits == 1) {
        const dim3 grid1(B, num_kv_heads, 1);
        if (gqa_group == 1) {
            fp8_paged_decode_split_sm89_kernel<1, true><<<grid1, block1, 0, stream>>>(
                Q, KV, kv_indptr, kv_indices, kv_last_page_len, qk_log2_scale, v_scale, 1, ws_o, ws_lse, O, num_kv_heads, page_size);
        } else if (gqa_group == 2) {
            fp8_paged_decode_split_sm89_kernel<2, true><<<grid1, block1, 0, stream>>>(
                Q, KV, kv_indptr, kv_indices, kv_last_page_len, qk_log2_scale, v_scale, 1, ws_o, ws_lse, O, num_kv_heads, page_size);
        } else if (gqa_group == 4) {
            fp8_paged_decode_split_sm89_kernel<4, true><<<grid1, block1, 0, stream>>>(
                Q, KV, kv_indptr, kv_indices, kv_last_page_len, qk_log2_scale, v_scale, 1, ws_o, ws_lse, O, num_kv_heads, page_size);
        } else if (gqa_group == 8) {
            fp8_paged_decode_split_sm89_kernel<8, true><<<grid1, block1, 0, stream>>>(
                Q, KV, kv_indptr, kv_indices, kv_last_page_len, qk_log2_scale, v_scale, 1, ws_o, ws_lse, O, num_kv_heads, page_size);
        } else {
            return -2;
        }
        return 0;
    }

    const dim3 grid1(B, num_kv_heads, num_splits);
    if (gqa_group == 1) {
        fp8_paged_decode_split_sm89_kernel<1, false><<<grid1, block1, 0, stream>>>(
            Q, KV, kv_indptr, kv_indices, kv_last_page_len, qk_log2_scale, v_scale, num_splits, ws_o, ws_lse, O, num_kv_heads, page_size);
    } else if (gqa_group == 2) {
        fp8_paged_decode_split_sm89_kernel<2, false><<<grid1, block1, 0, stream>>>(
            Q, KV, kv_indptr, kv_indices, kv_last_page_len, qk_log2_scale, v_scale, num_splits, ws_o, ws_lse, O, num_kv_heads, page_size);
    } else if (gqa_group == 4) {
        fp8_paged_decode_split_sm89_kernel<4, false><<<grid1, block1, 0, stream>>>(
            Q, KV, kv_indptr, kv_indices, kv_last_page_len, qk_log2_scale, v_scale, num_splits, ws_o, ws_lse, O, num_kv_heads, page_size);
    } else if (gqa_group == 8) {
        fp8_paged_decode_split_sm89_kernel<8, false><<<grid1, block1, 0, stream>>>(
            Q, KV, kv_indptr, kv_indices, kv_last_page_len, qk_log2_scale, v_scale, num_splits, ws_o, ws_lse, O, num_kv_heads, page_size);
    } else {
        return -2;
    }

    const dim3 grid2(B, num_qo_heads, 1);
    const dim3 block2(kHeadDim, 1, 1);
    fp8_paged_decode_reduce_sm89_kernel<<<grid2, block2, 0, stream>>>(
        ws_o, ws_lse, O, num_kv_heads, gqa_group, num_splits);
    return 0;
}

extern "C" int finfer_adallm_fp8_paged_prefill_attention(
    const void* q_bf16,
    const void* kv_cache_fp8,
    const int32_t* qo_indptr,
    const int32_t* kv_indptr,
    const int32_t* kv_indices,
    const int32_t* kv_last_page_len,
    float k_scale,
    float v_scale,
    float sm_scale,
    void* out_bf16,
    int B,
    int max_q_len,
    int num_qo_heads,
    int num_kv_heads,
    int head_dim,
    int page_size,
    cudaStream_t stream) {
    if (B <= 0 || max_q_len <= 0 || num_kv_heads <= 0 || head_dim != kHeadDim ||
        (num_qo_heads % num_kv_heads) != 0) {
        return -1;
    }
    const int gqa_group = num_qo_heads / num_kv_heads;
    const dim3 grid(num_qo_heads, (max_q_len + kPreBr - 1) / kPreBr, B);
    const dim3 block(kPreWarps * 32, 1, 1);
    fp8_paged_prefill_sm89_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const uint8_t*>(kv_cache_fp8),
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        k_scale,
        v_scale,
        sm_scale,
        static_cast<__nv_bfloat16*>(out_bf16),
        num_qo_heads,
        num_kv_heads,
        gqa_group,
        page_size);
    return 0;
}
