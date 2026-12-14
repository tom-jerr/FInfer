// SM89 (Ada Lovelace) Split-KV Paged Decode Attention over FP8 E4M3 NHD KV Cache
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int kSplits = 8;
constexpr int kWarpsPerBlock = 4;
constexpr int kHeadDim = 128;

__device__ __forceinline__ void fp8x4_to_float4(uint32_t packed, float out[4]) {
    const __half2_raw h01 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(packed & 0xFFFFu), __NV_E4M3);
    const __half2_raw h23 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(packed >> 16), __NV_E4M3);
    const __half2* p01 = reinterpret_cast<const __half2*>(&h01);
    const __half2* p23 = reinterpret_cast<const __half2*>(&h23);
    out[0] = __half2float(p01->x);
    out[1] = __half2float(p01->y);
    out[2] = __half2float(p23->x);
    out[3] = __half2float(p23->y);
}

template <int GQA_GROUP>
__global__ void fp8_paged_decode_split_sm89_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [B, num_qo_heads, 128]
    const uint8_t* __restrict__ KV_cache,         // [num_pages, 2, page_size, num_kv_heads, 128]
    const int32_t* __restrict__ kv_indptr,        // [B + 1]
    const int32_t* __restrict__ kv_indices,       // [total_pages]
    const int32_t* __restrict__ kv_last_page_len, // [B]
    float k_scale,
    float v_scale,
    float sm_scale,
    float* __restrict__ ws_o,                     // [B, num_kv_heads, kSplits, GQA_GROUP, 128]
    float* __restrict__ ws_lse,                   // [B, num_kv_heads, kSplits, GQA_GROUP]
    int num_kv_heads,
    int page_size) {
    const int b = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int split_id = blockIdx.z;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d_base = lane * 4;

    const int p_begin = kv_indptr[b];
    const int p_end = kv_indptr[b + 1];
    const int num_pages = p_end - p_begin;
    const int last_len = kv_last_page_len[b];
    const int seq_len = (num_pages > 0) ? ((num_pages - 1) * page_size + last_len) : 0;

    // Partition seq_len across kSplits contiguous token ranges aligned to 16 tokens where possible.
    const int tok_per_split = (seq_len + kSplits - 1) / kSplits;
    const int t_start = split_id * tok_per_split;
    const int t_end = min(seq_len, t_start + tok_per_split);

    float q_reg[GQA_GROUP][4];
    float o_reg[GQA_GROUP][4];
    float m_reg[GQA_GROUP];
    float d_reg[GQA_GROUP];

    const int num_qo_heads = num_kv_heads * GQA_GROUP;
    const int qo_h0 = kv_h * GQA_GROUP;

#pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        const __nv_bfloat16* q_ptr = Q + (static_cast<size_t>(b) * num_qo_heads + (qo_h0 + g)) * kHeadDim + d_base;
        const uint2 q_vec = *reinterpret_cast<const uint2*>(q_ptr);
        const __nv_bfloat16* qh = reinterpret_cast<const __nv_bfloat16*>(&q_vec);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q_reg[g][i] = __bfloat162float(qh[i]) * sm_scale;
            o_reg[g][i] = 0.0f;
        }
        m_reg[g] = -INFINITY;
        d_reg[g] = 0.0f;
    }

    const size_t kv_page_stride = static_cast<size_t>(2) * page_size * num_kv_heads * kHeadDim;
    const size_t kv_half_stride = static_cast<size_t>(page_size) * num_kv_heads * kHeadDim;
    const size_t kv_tok_stride = static_cast<size_t>(num_kv_heads) * kHeadDim;

    for (int tok = t_start + warp_id; tok < t_end; tok += kWarpsPerBlock) {
        const int page_slot = p_begin + (tok / page_size);
        const int page_off = tok % page_size;
        const int phys_page = kv_indices[page_slot];

        const uint8_t* page_ptr = KV_cache + static_cast<size_t>(phys_page) * kv_page_stride;
        const size_t in_half_off = static_cast<size_t>(page_off) * kv_tok_stride + static_cast<size_t>(kv_h) * kHeadDim + d_base;
        const uint32_t k_u32 = *reinterpret_cast<const uint32_t*>(page_ptr + in_half_off);
        const uint32_t v_u32 = *reinterpret_cast<const uint32_t*>(page_ptr + kv_half_stride + in_half_off);

        float kf[4], vf[4];
        fp8x4_to_float4(k_u32, kf);
        fp8x4_to_float4(v_u32, vf);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            kf[i] *= k_scale;
            vf[i] *= v_scale;
        }

#pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            float dot = q_reg[g][0] * kf[0] + q_reg[g][1] * kf[1] + q_reg[g][2] * kf[2] + q_reg[g][3] * kf[3];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            const float m_new = fmaxf(m_reg[g], dot);
            const float alpha = isfinite(m_reg[g]) ? expf(m_reg[g] - m_new) : 0.0f;
            const float p = expf(dot - m_new);
            d_reg[g] = d_reg[g] * alpha + p;
            m_reg[g] = m_new;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                o_reg[g][i] = o_reg[g][i] * alpha + p * vf[i];
            }
        }
    }

    // Cross-warp reduction in SMEM over kWarpsPerBlock = 4 warps
    __shared__ float s_m[kWarpsPerBlock][GQA_GROUP];
    __shared__ float s_d[kWarpsPerBlock][GQA_GROUP];
    __shared__ float s_o[kWarpsPerBlock][GQA_GROUP][kHeadDim];

#pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        if (lane == 0) {
            s_m[warp_id][g] = m_reg[g];
            s_d[warp_id][g] = d_reg[g];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_o[warp_id][g][d_base + i] = o_reg[g][i];
        }
    }
    __syncthreads();

    // Thread idx 0..127 handles dim d = threadIdx.x directly for GQA_GROUP heads
    const int d_idx = threadIdx.x; // 0..127
    const size_t ws_base = (((static_cast<size_t>(b) * num_kv_heads + kv_h) * kSplits + split_id) * GQA_GROUP);
#pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        float m_max = -INFINITY;
#pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            m_max = fmaxf(m_max, s_m[w][g]);
        }
        float d_tot = 0.0f;
        float o_tot = 0.0f;
        if (isfinite(m_max)) {
#pragma unroll
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                const float mw = s_m[w][g];
                if (isfinite(mw)) {
                    const float sc = expf(mw - m_max);
                    d_tot += s_d[w][g] * sc;
                    o_tot += s_o[w][g][d_idx] * sc;
                }
            }
        }
        const float inv_d = (d_tot > 0.0f) ? (1.0f / d_tot) : 0.0f;
        ws_o[(ws_base + g) * kHeadDim + d_idx] = o_tot * inv_d;
        if (d_idx == 0) {
            ws_lse[ws_base + g] = (d_tot > 0.0f) ? (m_max + logf(d_tot)) : -INFINITY;
        }
    }
}

__global__ void fp8_paged_decode_reduce_sm89_kernel(
    const float* __restrict__ ws_o,   // [B, num_kv_heads, kSplits, GQA_GROUP, 128]
    const float* __restrict__ ws_lse, // [B, num_kv_heads, kSplits, GQA_GROUP]
    __nv_bfloat16* __restrict__ Out,  // [B, num_qo_heads, 128]
    int num_kv_heads,
    int gqa_group) {
    const int b = blockIdx.x;
    const int qo_h = blockIdx.y;
    const int kv_h = qo_h / gqa_group;
    const int g = qo_h % gqa_group;
    const int d_idx = threadIdx.x; // 0..127

    float lse_vals[kSplits];
    float m_max = -INFINITY;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
        const size_t lse_idx = (((static_cast<size_t>(b) * num_kv_heads + kv_h) * kSplits + s) * gqa_group) + g;
        const float v = ws_lse[lse_idx];
        lse_vals[s] = v;
        m_max = fmaxf(m_max, v);
    }

    float d_tot = 0.0f;
    float o_tot = 0.0f;
    if (isfinite(m_max)) {
#pragma unroll
        for (int s = 0; s < kSplits; ++s) {
            if (isfinite(lse_vals[s])) {
                const float w = expf(lse_vals[s] - m_max);
                const size_t o_idx = ((((static_cast<size_t>(b) * num_kv_heads + kv_h) * kSplits + s) * gqa_group) + g) * kHeadDim + d_idx;
                d_tot += w;
                o_tot += ws_o[o_idx] * w;
            }
        }
    }
    const float out_f = (d_tot > 0.0f) ? (o_tot / d_tot) : 0.0f;
    const int num_qo_heads = num_kv_heads * gqa_group;
    Out[(static_cast<size_t>(b) * num_qo_heads + qo_h) * kHeadDim + d_idx] = __float2bfloat16(out_f);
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

    const dim3 grid1(B, num_kv_heads, kSplits);
    const dim3 block1(kWarpsPerBlock * 32, 1, 1);

    if (gqa_group == 1) {
        fp8_paged_decode_split_sm89_kernel<1><<<grid1, block1, 0, stream>>>(
            Q, KV, kv_indptr, kv_indices, kv_last_page_len, k_scale, v_scale, sm_scale, ws_o, ws_lse, num_kv_heads, page_size);
    } else if (gqa_group == 2) {
        fp8_paged_decode_split_sm89_kernel<2><<<grid1, block1, 0, stream>>>(
            Q, KV, kv_indptr, kv_indices, kv_last_page_len, k_scale, v_scale, sm_scale, ws_o, ws_lse, num_kv_heads, page_size);
    } else if (gqa_group == 4) {
        fp8_paged_decode_split_sm89_kernel<4><<<grid1, block1, 0, stream>>>(
            Q, KV, kv_indptr, kv_indices, kv_last_page_len, k_scale, v_scale, sm_scale, ws_o, ws_lse, num_kv_heads, page_size);
    } else if (gqa_group == 8) {
        fp8_paged_decode_split_sm89_kernel<8><<<grid1, block1, 0, stream>>>(
            Q, KV, kv_indptr, kv_indices, kv_last_page_len, k_scale, v_scale, sm_scale, ws_o, ws_lse, num_kv_heads, page_size);
    } else {
        return -2;
    }

    const dim3 grid2(B, num_qo_heads, 1);
    const dim3 block2(kHeadDim, 1, 1);
    fp8_paged_decode_reduce_sm89_kernel<<<grid2, block2, 0, stream>>>(
        ws_o, ws_lse, O, num_kv_heads, gqa_group);
    return 0;
}
