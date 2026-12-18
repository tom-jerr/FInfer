// SM89 (Ada Lovelace) Fused CUDA Kernels for DSpark Speculative Decoding
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int kHeadDim = 128;
constexpr int kAttnWarps = 4;
constexpr int kAttnSubWarpThreads = 8;
constexpr int kAttnSubWarps = kAttnWarps * (32 / kAttnSubWarpThreads); // 16
constexpr int kMaxQTile = 8;
constexpr int kDraftPreBc = 32;
constexpr int kDraftPadStride = kHeadDim + 8; // 136 bf16 (272 B, 16B aligned)
constexpr int kDraftPPadStride = kDraftPreBc + 8; // 40 bf16 (80 B, 16B aligned)
constexpr float kLog2e = 1.4426950408889634f;

// ============================================================================
// 1a. Draft Block KV Write (writes [bs, gamma] block K/V into BF16 paged KV)
// ============================================================================
__global__ void dspark_write_block_kv_kernel(
    const __nv_bfloat162* __restrict__ k_blk,     // [bs * gamma, num_kv_heads, 128]
    const __nv_bfloat162* __restrict__ v_blk,     // [bs * gamma, num_kv_heads, 128]
    __nv_bfloat162* __restrict__ kv_cache,        // [num_pages+1, 2, page_size, num_kv_heads, 128]
    const int32_t* __restrict__ page_table,       // [max_batch, max_pages_per_req]
    const int64_t* __restrict__ req_slots,        // [bs]
    const int64_t* __restrict__ ctx_lens,         // [bs]
    const uint8_t* __restrict__ stopped,          // [max_batch] or nullptr
    int gamma,
    int num_kv_heads,
    int page_size,
    int max_pages_per_req,
    int scratch_page_id) {
    const int row = blockIdx.x;
    const int b = row / gamma;
    const int g = row - b * gamma;
    const int slot = static_cast<int>(req_slots[b]);
    if (stopped != nullptr && stopped[slot] != 0) return;

    const int64_t pos = ctx_lens[b] + g;
    const int64_t logical = pos / page_size;
    const int64_t offset = pos - logical * page_size;
    int phys = scratch_page_id;
    if (logical >= 0 && logical < max_pages_per_req) {
        phys = page_table[slot * max_pages_per_req + logical];
    }
    if (phys == scratch_page_id) return;

    const int head_pairs = num_kv_heads * (kHeadDim / 2);
    const size_t page_pairs = static_cast<size_t>(page_size) * head_pairs;
    const size_t dst = 2 * page_pairs * phys + static_cast<size_t>(offset) * head_pairs;
    const size_t src = static_cast<size_t>(row) * head_pairs;
    for (int i = threadIdx.x; i < head_pairs; i += blockDim.x) {
        kv_cache[dst + i] = k_blk[src + i];
        kv_cache[dst + page_pairs + i] = v_blk[src + i];
    }
}

// ============================================================================
// 1b. Draft Non-Causal Paged Attention (BF16 KV, head_dim=128)
// ============================================================================
__global__ void __launch_bounds__(kAttnWarps * 32) dspark_draft_noncausal_paged_attn_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [bs * gamma, num_qo_heads, 128]
    const __nv_bfloat16* __restrict__ KV_cache,   // [num_pages+1, 2, page_size, num_kv_heads, 128]
    const int32_t* __restrict__ page_table,       // [max_batch, max_pages_per_req]
    const int64_t* __restrict__ req_slots,        // [bs]
    const int64_t* __restrict__ ctx_lens,         // [bs]
    const uint8_t* __restrict__ stopped,          // [max_batch] or nullptr
    __nv_bfloat16* __restrict__ Out,              // [bs * gamma, num_qo_heads, 128]
    float qk_log2_scale,
    int gamma,
    int num_qo_heads,
    int num_kv_heads,
    int gqa_group,
    int page_size,
    int max_pages_per_req,
    int scratch_page_id) {
    const int qo_h = blockIdx.x;
    const int b = blockIdx.y;
    const int q_base = blockIdx.z * kMaxQTile;
    const int q_tile = min(kMaxQTile, gamma - q_base);
    if (q_tile <= 0) return;

    const int kv_h = qo_h / gqa_group;
    const int slot = static_cast<int>(req_slots[b]);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int sub_id = lane >> 3;
    const int sub_lane = lane & 7;
    const unsigned subwarp_mask = 0xFFu << (sub_id * 8);
    const int global_sw = tid >> 3;
    const int d_base = sub_lane * 16;

    if (stopped != nullptr && stopped[slot] != 0) {
        for (int q = 0; q < q_tile; ++q) {
            const size_t row_idx = static_cast<size_t>(b) * gamma + (q_base + q);
            Out[(row_idx * num_qo_heads + qo_h) * kHeadDim + tid] = __float2bfloat16(0.0f);
        }
        return;
    }

    const int total_kv = min(static_cast<int>(ctx_lens[b]) + gamma, max_pages_per_req * page_size);

    __shared__ __align__(16) __nv_bfloat162 sQ[kMaxQTile][kHeadDim / 2];
    __shared__ float s_m[kAttnWarps][kMaxQTile];
    __shared__ float s_d[kAttnWarps][kMaxQTile];
    __shared__ float s_o[kAttnWarps][kMaxQTile][kHeadDim];

    // Load Q slice [q_tile, 128] into SMEM pre-scaled by qk_log2_scale
    for (int idx = tid; idx < q_tile * (kHeadDim / 2); idx += blockDim.x) {
        const int q = idx / (kHeadDim / 2);
        const int d2 = idx - q * (kHeadDim / 2);
        const size_t row_idx = static_cast<size_t>(b) * gamma + (q_base + q);
        const __nv_bfloat162* q_ptr = reinterpret_cast<const __nv_bfloat162*>(
            Q + (row_idx * num_qo_heads + qo_h) * kHeadDim) + d2;
        const float2 qf = __bfloat1622float2(*q_ptr);
        sQ[q][d2] = __floats2bfloat162_rn(qf.x * qk_log2_scale, qf.y * qk_log2_scale);
    }
    __syncthreads();

    float o_reg[kMaxQTile][16];
    float m_reg[kMaxQTile];
    float d_reg[kMaxQTile];
#pragma unroll
    for (int q = 0; q < kMaxQTile; ++q) {
        m_reg[q] = -INFINITY;
        d_reg[q] = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) o_reg[q][i] = 0.0f;
    }

    const size_t kv_page_stride = static_cast<size_t>(2) * page_size * num_kv_heads * kHeadDim;
    const size_t kv_half_stride = static_cast<size_t>(page_size) * num_kv_heads * kHeadDim;
    const size_t kv_tok_stride = static_cast<size_t>(num_kv_heads) * kHeadDim;
    const size_t kv_head_d_off = static_cast<size_t>(kv_h) * kHeadDim + d_base;

    for (int t = global_sw; t < total_kv; t += kAttnSubWarps) {
        const int lp = t / page_size;
        const int off = t - lp * page_size;
        int phys_page = scratch_page_id;
        if (lp < max_pages_per_req) {
            phys_page = __ldg(page_table + static_cast<size_t>(slot) * max_pages_per_req + lp);
        }
        const __nv_bfloat16* k_ptr = KV_cache + static_cast<size_t>(phys_page) * kv_page_stride +
            static_cast<size_t>(off) * kv_tok_stride + kv_head_d_off;
        const __nv_bfloat16* v_ptr = k_ptr + kv_half_stride;

        const uint4 k_u4_0 = __ldg(reinterpret_cast<const uint4*>(k_ptr));
        const uint4 k_u4_1 = __ldg(reinterpret_cast<const uint4*>(k_ptr + 8));
        const uint4 v_u4_0 = __ldg(reinterpret_cast<const uint4*>(v_ptr));
        const uint4 v_u4_1 = __ldg(reinterpret_cast<const uint4*>(v_ptr + 8));

        const __nv_bfloat162* k2_0 = reinterpret_cast<const __nv_bfloat162*>(&k_u4_0);
        const __nv_bfloat162* k2_1 = reinterpret_cast<const __nv_bfloat162*>(&k_u4_1);
        float2 kf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            kf[i] = __bfloat1622float2(k2_0[i]);
            kf[i + 4] = __bfloat1622float2(k2_1[i]);
        }

        const __nv_bfloat162* v2_0 = reinterpret_cast<const __nv_bfloat162*>(&v_u4_0);
        const __nv_bfloat162* v2_1 = reinterpret_cast<const __nv_bfloat162*>(&v_u4_1);
        float2 vf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vf[i] = __bfloat1622float2(v2_0[i]);
            vf[i + 4] = __bfloat1622float2(v2_1[i]);
        }

        for (int q = 0; q < q_tile; ++q) {
            float dot = 0.0f;
            const __nv_bfloat162* sq_ptr = sQ[q] + (d_base >> 1);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 qf = __bfloat1622float2(sq_ptr[i]);
                dot = fmaf(qf.x, kf[i].x, dot);
                dot = fmaf(qf.y, kf[i].y, dot);
            }
#pragma unroll
            for (int off_s = 4; off_s > 0; off_s >>= 1) {
                dot += __shfl_xor_sync(subwarp_mask, dot, off_s, 8);
            }
            const float m_new = fmaxf(m_reg[q], dot);
            const float alpha = isfinite(m_reg[q]) ? exp2f(m_reg[q] - m_new) : 0.0f;
            const float p = exp2f(dot - m_new);
            d_reg[q] = d_reg[q] * alpha + p;
            m_reg[q] = m_new;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o_reg[q][i * 2 + 0] = fmaf(p, vf[i].x, o_reg[q][i * 2 + 0] * alpha);
                o_reg[q][i * 2 + 1] = fmaf(p, vf[i].y, o_reg[q][i * 2 + 1] * alpha);
            }
        }
    }

    // Intra-warp reduction across 4 subwarps (offsets 16, 8)
    for (int q = 0; q < q_tile; ++q) {
#pragma unroll
        for (int off_s = 16; off_s >= 8; off_s >>= 1) {
            const float m_other = __shfl_xor_sync(0xFFFFFFFFu, m_reg[q], off_s);
            const float d_other = __shfl_xor_sync(0xFFFFFFFFu, d_reg[q], off_s);
            const float m_new = fmaxf(m_reg[q], m_other);
            const float a_self = isfinite(m_reg[q]) ? exp2f(m_reg[q] - m_new) : 0.0f;
            const float a_other = isfinite(m_other) ? exp2f(m_other - m_new) : 0.0f;
            d_reg[q] = d_reg[q] * a_self + d_other * a_other;
            m_reg[q] = m_new;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float o_other = __shfl_xor_sync(0xFFFFFFFFu, o_reg[q][i], off_s);
                o_reg[q][i] = o_reg[q][i] * a_self + o_other * a_other;
            }
        }
    }

    if (sub_id == 0) {
        for (int q = 0; q < q_tile; ++q) {
            if (sub_lane == 0) {
                s_m[warp_id][q] = m_reg[q];
                s_d[warp_id][q] = d_reg[q];
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                s_o[warp_id][q][d_base + i] = o_reg[q][i];
            }
        }
    }
    __syncthreads();

    const int d_idx = tid; // 0..127
    for (int q = 0; q < q_tile; ++q) {
        float m_max = -INFINITY;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) m_max = fmaxf(m_max, s_m[w][q]);
        float d_tot = 0.0f;
        float o_tot = 0.0f;
        if (isfinite(m_max)) {
#pragma unroll
            for (int w = 0; w < kAttnWarps; ++w) {
                const float mw = s_m[w][q];
                if (isfinite(mw)) {
                    const float sc = exp2f(mw - m_max);
                    d_tot += s_d[w][q] * sc;
                    o_tot += s_o[w][q][d_idx] * sc;
                }
            }
        }
        const float inv_d = (d_tot > 0.0f) ? (1.0f / d_tot) : 0.0f;
        const size_t row_idx = static_cast<size_t>(b) * gamma + (q_base + q);
        Out[(row_idx * num_qo_heads + qo_h) * kHeadDim + d_idx] = __float2bfloat16(o_tot * inv_d);
    }
}

// ============================================================================
// 1c. GQA-4 Grouped BF16 Tensor-Core + Adaptive Split-KV Draft Attention
// ============================================================================
template <bool SPLIT_KV>
__global__ void __launch_bounds__(kAttnWarps * 32) dspark_draft_gqa4_tc_paged_attn_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [bs * gamma, num_qo_heads, 128]
    const __nv_bfloat16* __restrict__ KV_cache,   // [num_pages+1, 2, page_size, num_kv_heads, 128]
    const int32_t* __restrict__ page_table,       // [max_batch, max_pages_per_req]
    const int64_t* __restrict__ req_slots,        // [bs]
    const int64_t* __restrict__ ctx_lens,         // [bs]
    const uint8_t* __restrict__ stopped,          // [max_batch] or nullptr
    float* __restrict__ ws_o,                     // [bs, num_qo_heads, num_splits, gamma, 128]
    float* __restrict__ ws_lse,                   // [bs, num_qo_heads, num_splits, gamma]
    __nv_bfloat16* __restrict__ Out,              // [bs * gamma, num_qo_heads, 128]
    float qk_log2_scale,
    int gamma,
    int num_qo_heads,
    int num_kv_heads,
    int page_size,
    int max_pages_per_req,
    int scratch_page_id,
    int num_splits) {
    const int kv_h = blockIdx.x;
    const int b = blockIdx.y;
    const int split_id = SPLIT_KV ? static_cast<int>(blockIdx.z) : 0;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int qo_h = kv_h * 4 + warp_id;
    const int slot = static_cast<int>(req_slots[b]);

    if (stopped != nullptr && stopped[slot] != 0) {
        if constexpr (SPLIT_KV) {
            if (group < gamma && tid_g == 0) {
                const size_t lse_idx = (((static_cast<size_t>(b) * num_qo_heads + qo_h) * num_splits + split_id) * gamma) + group;
                ws_lse[lse_idx] = -INFINITY;
            }
        } else {
            for (int q = 0; q < gamma; ++q) {
                const size_t row_idx = static_cast<size_t>(b) * gamma + q;
                Out[(row_idx * num_qo_heads + qo_h) * kHeadDim + lane * 4 + 0] = __float2bfloat16(0.0f);
                Out[(row_idx * num_qo_heads + qo_h) * kHeadDim + lane * 4 + 1] = __float2bfloat16(0.0f);
                Out[(row_idx * num_qo_heads + qo_h) * kHeadDim + lane * 4 + 2] = __float2bfloat16(0.0f);
                Out[(row_idx * num_qo_heads + qo_h) * kHeadDim + lane * 4 + 3] = __float2bfloat16(0.0f);
            }
        }
        return;
    }

    const int total_kv = min(static_cast<int>(ctx_lens[b]) + gamma, max_pages_per_req * page_size);
    const int num_tiles = (total_kv + kDraftPreBc - 1) / kDraftPreBc;
    const int tiles_per_split = SPLIT_KV ? ((num_tiles + num_splits - 1) / num_splits) : num_tiles;
    const int t_start = SPLIT_KV ? (split_id * tiles_per_split) : 0;
    const int t_end = SPLIT_KV ? min(num_tiles, t_start + tiles_per_split) : num_tiles;

    if (total_kv <= 0 || t_start >= t_end) {
        if constexpr (SPLIT_KV) {
            if (group < gamma && tid_g == 0) {
                const size_t lse_idx = (((static_cast<size_t>(b) * num_qo_heads + qo_h) * num_splits + split_id) * gamma) + group;
                ws_lse[lse_idx] = -INFINITY;
            }
        } else {
            for (int q = 0; q < gamma; ++q) {
                const size_t row_idx = static_cast<size_t>(b) * gamma + q;
                Out[(row_idx * num_qo_heads + qo_h) * kHeadDim + lane * 4 + 0] = __float2bfloat16(0.0f);
                Out[(row_idx * num_qo_heads + qo_h) * kHeadDim + lane * 4 + 1] = __float2bfloat16(0.0f);
                Out[(row_idx * num_qo_heads + qo_h) * kHeadDim + lane * 4 + 2] = __float2bfloat16(0.0f);
                Out[(row_idx * num_qo_heads + qo_h) * kHeadDim + lane * 4 + 3] = __float2bfloat16(0.0f);
            }
        }
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 sQ[kAttnWarps][kMaxQTile][kDraftPadStride]; // 8,704 B
    __shared__ __align__(16) __nv_bfloat16 sK[kDraftPreBc][kDraftPadStride];            // 8,704 B
    __shared__ __align__(16) __nv_bfloat16 sV[kDraftPreBc][kDraftPadStride];            // 8,704 B
    __shared__ __align__(16) __nv_bfloat16 sP[kAttnWarps][kMaxQTile][kDraftPPadStride]; // 2,560 B

    const size_t kv_page_stride = static_cast<size_t>(2) * page_size * num_kv_heads * kHeadDim;
    const size_t kv_half_stride = static_cast<size_t>(page_size) * num_kv_heads * kHeadDim;
    const size_t kv_tok_stride = static_cast<size_t>(num_kv_heads) * kHeadDim;
    const size_t kv_head_off = static_cast<size_t>(kv_h) * kHeadDim;

    const __nv_bfloat16* segments[4];
    auto stage = [&](__nv_bfloat16 dst[kDraftPreBc][kDraftPadStride], int start, bool key) {
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int t = (tid >> 4) + step * 8;
            const int d = (tid & 15) * 8;
            const int pos = start + t;
            const bool valid = (pos < total_kv);
            if (key) {
                const int lp = (page_size == 16) ? (pos >> 4) : (pos / page_size);
                const int off = (page_size == 16) ? (pos & 15) : (pos - lp * page_size);
                int phys = 0;
                if (valid && lp < max_pages_per_req) {
                    phys = __ldg(page_table + static_cast<size_t>(slot) * max_pages_per_req + lp);
                }
                segments[step] = KV_cache + static_cast<size_t>(phys) * kv_page_stride +
                    static_cast<size_t>(off) * kv_tok_stride + kv_head_off + d;
            }
            const __nv_bfloat16* src = segments[step] + (key ? 0 : kv_half_stride);
            const unsigned addr = __cvta_generic_to_shared(&dst[t][d]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    stage(sK, t_start * kDraftPreBc, true);

    // Load Q[qo_h, 0..gamma-1, 0..127] (4 heads * 8 * 128) in parallel, scaled by qk_log2_scale
    for (int idx = lane; idx < gamma * (kHeadDim / 8); idx += 32) {
        const int q = idx / (kHeadDim / 8);
        const int d = (idx % (kHeadDim / 8)) * 8;
        const size_t row_idx = static_cast<size_t>(b) * gamma + q;
        const uint4 q_u4 = __ldg(reinterpret_cast<const uint4*>(
            Q + (row_idx * num_qo_heads + qo_h) * kHeadDim + d));
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_u4);
        __nv_bfloat162 scaled2[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(q2[i]);
            scaled2[i] = __floats2bfloat162_rn(f.x * qk_log2_scale, f.y * qk_log2_scale);
        }
        *reinterpret_cast<uint4*>(&sQ[warp_id][q][d]) = *reinterpret_cast<const uint4*>(scaled2);
    }
    __syncwarp();

    float o_acc[16][2];
#pragma unroll
    for (int di = 0; di < 16; ++di) {
        o_acc[di][0] = 0.0f;
        o_acc[di][1] = 0.0f;
    }
    float m_reg = -INFINITY;
    float d_reg = 0.0f;

    const int mat = lane >> 3;
    const int mat_row = lane & 7;
    const bool active_q = (group < gamma);
    const uint32_t zero_r = 0u;

    for (int kt = t_start; kt < t_end; ++kt) {
        const int tile_start = kt * kDraftPreBc;
        stage(sV, tile_start, false);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        // S[8, 32] = Q[8, 128] @ K[32, 128]^T via mma.m16n8k16
        float s_acc[4][2];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            s_acc[ni][0] = 0.0f;
            s_acc[ni][1] = 0.0f;
        }

#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int k_off = kk * 16;
            const uint32_t a0 = active_q
                ? *reinterpret_cast<const uint32_t*>(&sQ[warp_id][group][k_off + tid_g * 2])
                : 0u;
            const uint32_t a2 = active_q
                ? *reinterpret_cast<const uint32_t*>(&sQ[warp_id][group][k_off + 8 + tid_g * 2])
                : 0u;

#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                const int n_row = nj * 16 + (mat >> 1) * 8 + mat_row;
                const int k_col = k_off + (mat & 1) * 8;
                const unsigned addr = __cvta_generic_to_shared(&sK[n_row][k_col]);
                uint32_t b00, b01, b10, b11;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(addr));
                const int n0 = nj * 2;
                float dummy2 = 0.0f, dummy3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s_acc[n0][0]), "+f"(s_acc[n0][1]), "+f"(dummy2), "+f"(dummy3)
                    : "r"(a0), "r"(zero_r), "r"(a2), "r"(zero_r), "r"(b00), "r"(b01));
                float dummy2b = 0.0f, dummy3b = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s_acc[n0 + 1][0]), "+f"(s_acc[n0 + 1][1]), "+f"(dummy2b), "+f"(dummy3b)
                    : "r"(a0), "r"(zero_r), "r"(a2), "r"(zero_r), "r"(b10), "r"(b11));
            }
        }

        __syncthreads();
        if (kt + 1 < t_end) {
            stage(sK, tile_start + kDraftPreBc, true);
        } else {
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

        // Non-causal mask & online softmax across tile_start..tile_start+31
        float row_max = -INFINITY;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = tile_start + ni * 8 + tid_g * 2;
            const int c1 = c0 + 1;
            const float s0 = (c0 < total_kv) ? s_acc[ni][0] : -INFINITY;
            const float s1 = (c1 < total_kv) ? s_acc[ni][1] : -INFINITY;
            s_acc[ni][0] = s0;
            s_acc[ni][1] = s1;
            row_max = fmaxf(row_max, fmaxf(s0, s1));
        }
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 1));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 2));

        const float m_new = fmaxf(m_reg, row_max);
        const float alpha = (isfinite(m_reg) && isfinite(m_new)) ? exp2f(m_reg - m_new) : 0.0f;
#pragma unroll
        for (int di = 0; di < 16; ++di) {
            o_acc[di][0] *= alpha;
            o_acc[di][1] *= alpha;
        }
        const float shift = isfinite(m_new) ? m_new : 0.0f;
        float row_sum = 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const float e0 = exp2f(s_acc[ni][0] - shift);
            const float e1 = exp2f(s_acc[ni][1] - shift);
            row_sum += e0 + e1;
            if (active_q) {
                *reinterpret_cast<__nv_bfloat162*>(&sP[warp_id][group][ni * 8 + tid_g * 2]) =
                    __floats2bfloat162_rn(e0, e1);
            }
        }
        row_sum += __shfl_xor_sync(0xFFFFFFFFu, row_sum, 1);
        row_sum += __shfl_xor_sync(0xFFFFFFFFu, row_sum, 2);
        d_reg = d_reg * alpha + row_sum;
        m_reg = m_new;

        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        // O[8, 128] += P[8, 32] @ V[32, 128] via ldmatrix.trans + mma.m16n8k16
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int t_off = kk * 16;
            const uint32_t a0 = active_q
                ? *reinterpret_cast<const uint32_t*>(&sP[warp_id][group][t_off + tid_g * 2])
                : 0u;
            const uint32_t a2 = active_q
                ? *reinterpret_cast<const uint32_t*>(&sP[warp_id][group][t_off + 8 + tid_g * 2])
                : 0u;

#pragma unroll
            for (int di = 0; di < 16; di += 2) {
                const int vt = t_off + (mat & 1) * 8 + mat_row;
                const int vd = di * 8 + (mat >> 1) * 8;
                const unsigned addr = __cvta_generic_to_shared(&sV[vt][vd]);
                uint32_t b00, b01, b10, b11;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(addr));
                float dummy2 = 0.0f, dummy3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(o_acc[di][0]), "+f"(o_acc[di][1]), "+f"(dummy2), "+f"(dummy3)
                    : "r"(a0), "r"(zero_r), "r"(a2), "r"(zero_r), "r"(b00), "r"(b01));
                float dummy2b = 0.0f, dummy3b = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(o_acc[di + 1][0]), "+f"(o_acc[di + 1][1]), "+f"(dummy2b), "+f"(dummy3b)
                    : "r"(a0), "r"(zero_r), "r"(a2), "r"(zero_r), "r"(b10), "r"(b11));
            }
        }
        __syncthreads();
    }

    if (active_q) {
        const float inv_d = (d_reg > 0.0f) ? (1.0f / d_reg) : 0.0f;
        if constexpr (SPLIT_KV) {
            const size_t base = (((static_cast<size_t>(b) * num_qo_heads + qo_h) * num_splits + split_id) * gamma + group);
            float* o_dst = ws_o + base * kHeadDim;
#pragma unroll
            for (int di = 0; di < 16; ++di) {
                const int d = di * 8 + tid_g * 2;
                o_dst[d + 0] = o_acc[di][0] * inv_d;
                o_dst[d + 1] = o_acc[di][1] * inv_d;
            }
            if (tid_g == 0) {
                ws_lse[base] = (d_reg > 0.0f) ? (m_reg + log2f(d_reg)) : -INFINITY;
            }
        } else {
            const size_t row_idx = static_cast<size_t>(b) * gamma + group;
            __nv_bfloat16* out_row = Out + (row_idx * num_qo_heads + qo_h) * kHeadDim;
#pragma unroll
            for (int di = 0; di < 16; ++di) {
                const int d = di * 8 + tid_g * 2;
                *reinterpret_cast<__nv_bfloat162*>(out_row + d) =
                    __floats2bfloat162_rn(o_acc[di][0] * inv_d, o_acc[di][1] * inv_d);
            }
        }
    }
}

__global__ void __launch_bounds__(kHeadDim) dspark_draft_gqa4_reduce_kernel(
    const float* __restrict__ ws_o,
    const float* __restrict__ ws_lse,
    const int64_t* __restrict__ req_slots,
    const uint8_t* __restrict__ stopped,
    __nv_bfloat16* __restrict__ Out,
    int gamma,
    int num_qo_heads,
    int num_splits) {
    const int b = blockIdx.x;
    const int qo_h = blockIdx.y;
    const int q = blockIdx.z;
    const int d_idx = threadIdx.x;
    const size_t out_row = static_cast<size_t>(b) * gamma + q;
    __nv_bfloat16* out_ptr = Out + (out_row * num_qo_heads + qo_h) * kHeadDim + d_idx;

    if (stopped != nullptr && stopped[static_cast<int>(req_slots[b])] != 0) {
        *out_ptr = __float2bfloat16(0.0f);
        return;
    }

    float m_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        const size_t lse_idx = (((static_cast<size_t>(b) * num_qo_heads + qo_h) * num_splits + s) * gamma) + q;
        m_max = fmaxf(m_max, ws_lse[lse_idx]);
    }
    float d_tot = 0.0f;
    float o_tot = 0.0f;
    if (isfinite(m_max)) {
        for (int s = 0; s < num_splits; ++s) {
            const size_t base = (((static_cast<size_t>(b) * num_qo_heads + qo_h) * num_splits + s) * gamma) + q;
            const float lse = ws_lse[base];
            if (isfinite(lse)) {
                const float w = exp2f(lse - m_max);
                d_tot += w;
                o_tot += ws_o[base * kHeadDim + d_idx] * w;
            }
        }
    }
    *out_ptr = __float2bfloat16((d_tot > 0.0f) ? (o_tot / d_tot) : 0.0f);
}

// ============================================================================
// 2. Fused Markov Greedy Step: w2(w1[prev]) + base_logits -> argmax
// ============================================================================
constexpr int kMarkovBlocks = 256;
constexpr int kMarkovWarps = 8;
constexpr int kMaxMarkovRank = 1024;

__global__ void __launch_bounds__(kMarkovWarps * 32) dspark_markov_gemv_argmax_part1_kernel(
    const __nv_bfloat16* __restrict__ base_logits, // [bs, vocab]
    const __nv_bfloat16* __restrict__ w1,          // [vocab, rank]
    const __nv_bfloat16* __restrict__ w2,          // [vocab, rank]
    const int64_t* __restrict__ prev_tokens,       // [bs]
    float* __restrict__ partial_vals,              // [bs, kMarkovBlocks]
    int32_t* __restrict__ partial_idx,             // [bs, kMarkovBlocks]
    int vocab,
    int rank,
    int logits_stride,
    int prev_stride) {
    // Neighbouring CTAs read the same w2 rows across requests while still in L2.
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __nv_bfloat162 s_emb[kMaxMarkovRank / 2];
    const int64_t prev = prev_tokens[b * prev_stride];
    const __nv_bfloat162* emb_src = reinterpret_cast<const __nv_bfloat162*>(w1 + prev * rank);
    const int half_rank = rank >> 1;
    for (int i = tid; i < half_rank; i += blockDim.x) {
        s_emb[i] = emb_src[i];
    }
    __syncthreads();

    float best_val = -INFINITY;
    int32_t best_idx = 0;

    const int global_warp = blockIdx.y * kMarkovWarps + warp_id;
    const int total_warps = gridDim.y * kMarkovWarps;
    const __nv_bfloat16* base_b = base_logits + static_cast<size_t>(b) * logits_stride;

    for (int v = global_warp; v < vocab; v += total_warps) {
        const __nv_bfloat16* w_row = w2 + static_cast<size_t>(v) * rank;
        float dot = 0.0f;
        for (int k = lane * 8; k < rank; k += 256) {
            const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(w_row + k));
            const __nv_bfloat162* w2p = reinterpret_cast<const __nv_bfloat162*>(&w4);
            const __nv_bfloat162* e2p = s_emb + (k >> 1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 wf = __bfloat1622float2(w2p[i]);
                const float2 ef = __bfloat1622float2(e2p[i]);
                dot = fmaf(wf.x, ef.x, dot);
                dot = fmaf(wf.y, ef.y, dot);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        if (lane == 0) {
            // Match PyTorch BF16 bias + BF16 base_logits addition rounding.
            const __nv_bfloat16 bias_bf = __float2bfloat16(dot);
            const float val = __bfloat162float(__hadd(base_b[v], bias_bf));
            if (val > best_val || (val == best_val && v < best_idx)) {
                best_val = val;
                best_idx = v;
            }
        }
    }

    __shared__ float s_val[kMarkovWarps];
    __shared__ int32_t s_idx[kMarkovWarps];
    if (lane == 0) {
        s_val[warp_id] = best_val;
        s_idx[warp_id] = best_idx;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = -INFINITY;
        int32_t bi = 0;
#pragma unroll
        for (int w = 0; w < kMarkovWarps; ++w) {
            const float vw = s_val[w];
            const int32_t iw = s_idx[w];
            if (vw > bv || (vw == bv && iw < bi)) {
                bv = vw;
                bi = iw;
            }
        }
        partial_vals[b * kMarkovBlocks + blockIdx.y] = bv;
        partial_idx[b * kMarkovBlocks + blockIdx.y] = bi;
    }
}

__global__ void __launch_bounds__(256) dspark_markov_argmax_part2_kernel(
    const float* __restrict__ partial_vals,   // [bs, kMarkovBlocks]
    const int32_t* __restrict__ partial_idx, // [bs, kMarkovBlocks]
    int64_t* __restrict__ out_tokens,        // [bs]
    int out_stride,
    const int64_t* __restrict__ vocab_ids) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    float bv = partial_vals[b * kMarkovBlocks + tid];
    int32_t bi = partial_idx[b * kMarkovBlocks + tid];

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }

    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        s_val[warp] = bv;
        s_idx[warp] = bi;
    }
    __syncthreads();

    if (tid == 0) {
        float fv = -INFINITY;
        int32_t fi = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float vw = s_val[w];
            const int32_t iw = s_idx[w];
            if (vw > fv || (vw == fv && iw < fi)) {
                fv = vw;
                fi = iw;
            }
        }
        out_tokens[b * out_stride] = vocab_ids ? vocab_ids[fi] : fi;
    }
}

// ============================================================================
// 3. Fused Draft Context KV Write: K RMSNorm + NeoX RoPE + Paged Scatter
// ============================================================================
__global__ void __launch_bounds__(64) dspark_fused_ctx_kv_write_kernel(
    const __nv_bfloat16* __restrict__ kv_all,        // [src_rows, num_layers, 2, kv_heads, 128]
    const __nv_bfloat16* __restrict__ k_norm_weight, // [num_layers, 128]
    __nv_bfloat16* __restrict__ kv_cache,            // [num_layers, num_pages+1, 2, page_size, kv_heads, 128]
    const int32_t* __restrict__ page_table,          // [max_batch, max_pages_per_req]
    const int64_t* __restrict__ req_slots,           // [bs]
    const int64_t* __restrict__ ctx_lens,            // [bs]
    const int32_t* __restrict__ counts,              // [bs]
    const int32_t* __restrict__ qo_indptr,           // [bs + 1] or nullptr
    int width,
    int num_layers,
    int kv_heads,
    int page_size,
    int max_pages_per_req,
    int num_pages_plus1,
    int scratch_page_id,
    float eps,
    float rope_theta) {
    const int grid_row = blockIdx.x;
    const int b = grid_row / width;
    const int col = grid_row - b * width;
    if (col >= counts[b]) return;

    const int layer = blockIdx.y;
    const int kv_h = blockIdx.z;
    const int slot = static_cast<int>(req_slots[b]);
    const int64_t pos = ctx_lens[b] + col;
    const int64_t logical = pos / page_size;
    const int64_t off = pos - logical * page_size;
    int phys = scratch_page_id;
    if (logical >= 0 && logical < max_pages_per_req) {
        phys = page_table[slot * max_pages_per_req + logical];
    }
    if (phys == scratch_page_id) return;

    const int src_row = (qo_indptr != nullptr) ? (qo_indptr[b] + col) : grid_row;
    const int d0 = threadIdx.x;      // 0..63
    const int d1 = threadIdx.x + 64; // 64..127

    const size_t src_base = (((static_cast<size_t>(src_row) * num_layers + layer) * 2) * kv_heads + kv_h) * kHeadDim;
    const size_t v_src_base = src_base + static_cast<size_t>(kv_heads) * kHeadDim;

    const float ka_raw = __bfloat162float(kv_all[src_base + d0]);
    const float kb_raw = __bfloat162float(kv_all[src_base + d1]);
    float sq = ka_raw * ka_raw + kb_raw * kb_raw;

#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    }
    __shared__ float s_sum[2];
    const int warp = d0 >> 5;
    const int lane = d0 & 31;
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    const float total_sq = s_sum[0] + s_sum[1];
    const float inv_rms = rsqrtf(total_sq * (1.0f / kHeadDim) + eps);

    const __nv_bfloat16* nw = k_norm_weight + static_cast<size_t>(layer) * kHeadDim;
    const float wa = __bfloat162float(nw[d0]);
    const float wb = __bfloat162float(nw[d1]);
    // Round after RMSNorm to match FlashInfer norm -> RoPE pipeline.
    const float ka = __bfloat162float(__float2bfloat16(ka_raw * inv_rms * wa));
    const float kb = __bfloat162float(__float2bfloat16(kb_raw * inv_rms * wb));

    const float inv_freq = 1.0f / powf(rope_theta, static_cast<float>(2 * d0) * (1.0f / kHeadDim));
    const float angle = static_cast<float>(pos) * inv_freq;
    float s_val, c_val;
    __sincosf(angle, &s_val, &c_val);
    const float k_out0 = ka * c_val - kb * s_val;
    const float k_out1 = kb * c_val + ka * s_val;

    const size_t layer_stride = static_cast<size_t>(num_pages_plus1) * 2 * page_size * kv_heads * kHeadDim;
    const size_t page_stride = static_cast<size_t>(2) * page_size * kv_heads * kHeadDim;
    const size_t half_stride = static_cast<size_t>(page_size) * kv_heads * kHeadDim;
    const size_t dst_k = layer * layer_stride + static_cast<size_t>(phys) * page_stride +
        (static_cast<size_t>(off) * kv_heads + kv_h) * kHeadDim;
    const size_t dst_v = dst_k + half_stride;

    kv_cache[dst_k + d0] = __float2bfloat16(k_out0);
    kv_cache[dst_k + d1] = __float2bfloat16(k_out1);
    kv_cache[dst_v + d0] = kv_all[v_src_base + d0];
    kv_cache[dst_v + d1] = kv_all[v_src_base + d1];
}

// ============================================================================
// 4. Device Verify Metadata Prep (supports static full-width & compact packed)
// ============================================================================
__global__ void __launch_bounds__(256) dspark_prepare_verify_meta_kernel(
    const int64_t* __restrict__ ctx_lens,          // [bs]
    const int64_t* __restrict__ req_slots,         // [bs]
    const int32_t* __restrict__ verify_lens,       // [bs] or nullptr (static width)
    const int32_t* __restrict__ page_table,        // [max_batch, max_pages_per_req]
    const uint8_t* __restrict__ stopped,           // [max_batch] or nullptr
    const int64_t* __restrict__ anchors,           // [bs] or nullptr
    const int64_t* __restrict__ draft_tokens,      // [bs, gamma] or nullptr
    int32_t* __restrict__ qo_indptr,               // [bs + 1]
    int32_t* __restrict__ kv_indptr,               // [bs + 1]
    int32_t* __restrict__ seq_lens_out,            // [bs]
    int32_t* __restrict__ kv_last_page_len,        // [bs]
    int32_t* __restrict__ pages_per_req_out,       // [bs]
    int32_t* __restrict__ req_slots_out,           // [bs]
    int32_t* __restrict__ kv_indices_out,          // [kv_capacity]
    int32_t* __restrict__ tok_pos_out,             // [tok_capacity]
    int32_t* __restrict__ tok_batch_idx_out,       // [tok_capacity]
    int64_t* __restrict__ verify_ids_out,          // [total_rows] or nullptr
    int bs,
    int width,
    int total_rows,
    int page_size,
    int max_pages_per_req,
    int scratch_page_id) {
    __shared__ int32_t s_vl[128];
    __shared__ int32_t s_qo[129];
    __shared__ int32_t s_pages[128];
    __shared__ int32_t s_kvi[129];
    __shared__ int32_t s_ctx[128];
    __shared__ int32_t s_slot[128];
    __shared__ uint8_t s_stop[128];

    const int tid = threadIdx.x;
    if (tid < bs) {
        const int slot = static_cast<int>(req_slots[tid]);
        const uint8_t st = (stopped != nullptr) ? stopped[slot] : 0;
        const int32_t vl = (verify_lens != nullptr) ? verify_lens[tid] : width;
        const int32_t ctx = static_cast<int32_t>(ctx_lens[tid]);
        const int32_t sl = st ? vl : (ctx + vl);
        const int32_t np = min((sl + page_size - 1) / page_size, max_pages_per_req);
        s_vl[tid] = vl;
        s_ctx[tid] = ctx;
        s_slot[tid] = slot;
        s_stop[tid] = st;
        s_pages[tid] = np;
        req_slots_out[tid] = slot;
        seq_lens_out[tid] = sl;
        pages_per_req_out[tid] = np;
        kv_last_page_len[tid] = ((sl - 1) % page_size) + 1;
    }
    __syncthreads();

    if (tid == 0) {
        s_qo[0] = 0;
        s_kvi[0] = 0;
        for (int b = 0; b < bs; ++b) {
            s_qo[b + 1] = s_qo[b] + s_vl[b];
            s_kvi[b + 1] = s_kvi[b] + s_pages[b];
        }
    }
    __syncthreads();

    if (tid <= bs) {
        qo_indptr[tid] = s_qo[tid];
        kv_indptr[tid] = s_kvi[tid];
    }

    // Fill kv_indices_out
    const int total_pages = s_kvi[bs];
    for (int idx = tid; idx < bs * max_pages_per_req; idx += blockDim.x) {
        const int b = idx / max_pages_per_req;
        const int j = idx - b * max_pages_per_req;
        if (j < s_pages[b]) {
            const int dest = s_kvi[b] + j;
            kv_indices_out[dest] = s_stop[b]
                ? scratch_page_id
                : page_table[s_slot[b] * max_pages_per_req + j];
        }
    }
    if (tid == 0 && total_pages == 0) {
        kv_indices_out[0] = scratch_page_id;
    }

    // Fill tok_pos_out, tok_batch_idx_out, and optional verify_ids_out
    const int gamma = width - 1;
    for (int idx = tid; idx < bs * width; idx += blockDim.x) {
        const int b = idx / width;
        const int c = idx - b * width;
        if (c < s_vl[b]) {
            const int dest = s_qo[b] + c;
            if (dest < total_rows) {
                tok_pos_out[dest] = s_stop[b] ? c : (s_ctx[b] + c);
                tok_batch_idx_out[dest] = b;
                if (verify_ids_out != nullptr && anchors != nullptr && draft_tokens != nullptr) {
                    if (s_stop[b]) {
                        verify_ids_out[dest] = 0;
                    } else if (c == 0) {
                        verify_ids_out[dest] = anchors[b];
                    } else {
                        verify_ids_out[dest] = draft_tokens[b * gamma + (c - 1)];
                    }
                }
            }
        }
    }
}

// ============================================================================
// 5. Fused Top-1/Top-2 Margin + Greedy Accept + GPU Truncation
// ============================================================================
constexpr int kTop2Blocks = 64;
constexpr int kTop2Warps = 8;

struct Top2Pair {
    float v1;
    int32_t i1;
    float v2;
};

__device__ __forceinline__ Top2Pair combine_top2(Top2Pair a, Top2Pair b) {
    if (a.v1 > b.v1 || (a.v1 == b.v1 && a.i1 <= b.i1)) {
        const float v2 = fmaxf(a.v2, b.v1);
        return {a.v1, a.i1, v2};
    }
    const float v2 = fmaxf(b.v2, a.v1);
    return {b.v1, b.i1, v2};
}

__global__ void __launch_bounds__(kTop2Warps * 32) dspark_logits_top2_part1_kernel(
    const __nv_bfloat16* __restrict__ logits, // [rows, vocab]
    float* __restrict__ p_v1,                 // [rows, kTop2Blocks]
    int32_t* __restrict__ p_i1,               // [rows, kTop2Blocks]
    float* __restrict__ p_v2,                 // [rows, kTop2Blocks]
    int vocab) {
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* row_ptr = logits + static_cast<size_t>(row) * vocab;
    Top2Pair acc{-INFINITY, 0, -INFINITY};

    const int stride = gridDim.x * blockDim.x;
    const int base = blockIdx.x * blockDim.x + tid;
    // Vectorized 8-bf16 loads when vocab is multiple of 8
    if ((vocab & 7) == 0) {
        const int vecs = vocab >> 3;
        for (int vi = base; vi < vecs; vi += stride) {
            const uint4 u = __ldg(reinterpret_cast<const uint4*>(row_ptr) + vi);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
            const int col0 = vi << 3;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(p[j]);
                acc = combine_top2(acc, {f.x, col0 + j * 2, -INFINITY});
                acc = combine_top2(acc, {f.y, col0 + j * 2 + 1, -INFINITY});
            }
        }
    } else {
        for (int col = base; col < vocab; col += stride) {
            const float f = __bfloat162float(row_ptr[col]);
            acc = combine_top2(acc, {f, col, -INFINITY});
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        Top2Pair other;
        other.v1 = __shfl_xor_sync(0xFFFFFFFFu, acc.v1, off);
        other.i1 = __shfl_xor_sync(0xFFFFFFFFu, acc.i1, off);
        other.v2 = __shfl_xor_sync(0xFFFFFFFFu, acc.v2, off);
        acc = combine_top2(acc, other);
    }

    __shared__ float s_v1[kTop2Warps];
    __shared__ int32_t s_i1[kTop2Warps];
    __shared__ float s_v2[kTop2Warps];
    if (lane == 0) {
        s_v1[warp] = acc.v1;
        s_i1[warp] = acc.i1;
        s_v2[warp] = acc.v2;
    }
    __syncthreads();

    if (tid == 0) {
        Top2Pair tot{-INFINITY, 0, -INFINITY};
#pragma unroll
        for (int w = 0; w < kTop2Warps; ++w) {
            tot = combine_top2(tot, {s_v1[w], s_i1[w], s_v2[w]});
        }
        const int out_idx = row * kTop2Blocks + blockIdx.x;
        p_v1[out_idx] = tot.v1;
        p_i1[out_idx] = tot.i1;
        p_v2[out_idx] = tot.v2;
    }
}

__global__ void __launch_bounds__(kTop2Blocks) dspark_logits_top2_part2_kernel(
    const float* __restrict__ p_v1,
    const int32_t* __restrict__ p_i1,
    const float* __restrict__ p_v2,
    int64_t* __restrict__ argmax_out,
    float* __restrict__ margins_out,
    int vocab) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int idx = row * kTop2Blocks + tid;
    Top2Pair acc{p_v1[idx], p_i1[idx], p_v2[idx]};

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        Top2Pair other;
        other.v1 = __shfl_xor_sync(0xFFFFFFFFu, acc.v1, off);
        other.i1 = __shfl_xor_sync(0xFFFFFFFFu, acc.i1, off);
        other.v2 = __shfl_xor_sync(0xFFFFFFFFu, acc.v2, off);
        acc = combine_top2(acc, other);
    }

    __shared__ float s_v1[kTop2Blocks / 32];
    __shared__ int32_t s_i1[kTop2Blocks / 32];
    __shared__ float s_v2[kTop2Blocks / 32];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_v1[warp] = acc.v1;
        s_i1[warp] = acc.i1;
        s_v2[warp] = acc.v2;
    }
    __syncthreads();

    if (tid == 0) {
        Top2Pair tot{-INFINITY, 0, -INFINITY};
        for (int w = 0; w < kTop2Blocks / 32; ++w) {
            tot = combine_top2(tot, {s_v1[w], s_i1[w], s_v2[w]});
        }
        argmax_out[row] = static_cast<int64_t>(tot.i1);
        margins_out[row] = (vocab >= 2 && isfinite(tot.v2)) ? (tot.v1 - tot.v2) : 0.0f;
    }
}

__global__ void __launch_bounds__(128) dspark_greedy_accept_truncate_kernel(
    const int64_t* __restrict__ draft_tokens,      // [bs, gamma]
    const int64_t* __restrict__ argmax_ids,        // [total_rows]
    const int32_t* __restrict__ qo_indptr,         // [bs + 1] or nullptr (static width)
    const int32_t* __restrict__ verify_lens,       // [bs] or nullptr
    const int64_t* __restrict__ req_slots,         // [bs]
    const int64_t* __restrict__ max_committed_len, // [max_batch] or nullptr
    const uint8_t* __restrict__ ignore_eos,        // [max_batch] or nullptr
    const int64_t* __restrict__ eos_ids,           // [num_eos] or nullptr
    int num_eos,
    int64_t* __restrict__ context_len,             // [max_batch]
    int64_t* __restrict__ anchor,                  // [max_batch]
    uint8_t* __restrict__ stopped,                 // [max_batch] or nullptr
    int64_t* __restrict__ out_tokens,              // [bs, width]
    int32_t* __restrict__ out_counts,              // [bs]
    int32_t* __restrict__ effective_counts,        // [bs]
    int bs,
    int gamma,
    int update_state) {
    const int b = threadIdx.x;
    if (b >= bs) return;

    const int width = gamma + 1;
    const int slot = static_cast<int>(req_slots[b]);
    if (stopped != nullptr && stopped[slot] != 0) {
        for (int j = 0; j < width; ++j) out_tokens[b * width + j] = 0;
        out_counts[b] = 1;
        effective_counts[b] = 0;
        return;
    }

    const int vl = (verify_lens != nullptr) ? min(max(verify_lens[b], 1), width) : width;
    const int qo_base = (qo_indptr != nullptr) ? qo_indptr[b] : (b * width);
    const int limit = vl - 1;
    int accepted = 0;
    for (int j = 0; j < limit; ++j) {
        const int64_t d = draft_tokens[b * gamma + j];
        if (d == argmax_ids[qo_base + j]) {
            accepted += 1;
        } else {
            break;
        }
    }
    const int64_t bonus = argmax_ids[qo_base + accepted];
    for (int j = 0; j < width; ++j) {
        if (j < accepted) {
            out_tokens[b * width + j] = draft_tokens[b * gamma + j];
        } else if (j == accepted) {
            out_tokens[b * width + j] = bonus;
        } else {
            out_tokens[b * width + j] = 0;
        }
    }

    const int raw_count = accepted + 1;
    int eff = raw_count;
    bool hit_stop = false;
    if (max_committed_len != nullptr) {
        const int64_t rem64 = max_committed_len[slot] - context_len[slot];
        if (rem64 <= static_cast<int64_t>(eff)) {
            eff = rem64 <= 0 ? 0 : static_cast<int>(rem64);
            hit_stop = true;
        }
    }
    const bool ig_eos = (ignore_eos != nullptr) && (ignore_eos[slot] != 0);
    if (!ig_eos && eos_ids != nullptr && num_eos > 0) {
        for (int j = 0; j < eff; ++j) {
            const int64_t tok = out_tokens[b * width + j];
            bool is_eos = false;
            for (int e = 0; e < num_eos; ++e) {
                if (tok == eos_ids[e]) {
                    is_eos = true;
                    break;
                }
            }
            if (is_eos) {
                eff = j + 1;
                hit_stop = true;
                break;
            }
        }
    }

    out_counts[b] = raw_count;
    effective_counts[b] = eff;
    if (update_state) {
        context_len[slot] += eff;
        if (eff > 0) {
            anchor[slot] = out_tokens[b * width + (eff - 1)];
        }
        if (hit_stop && stopped != nullptr) {
            stopped[slot] = 1;
        }
    }
}

}  // namespace

static int get_draft_sm_count() {
    static int sm_counts[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 24;
    if (sm_counts[dev] == 0) {
        int val = 0;
        if (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && val > 0) {
            sm_counts[dev] = val;
        } else {
            sm_counts[dev] = 24;
        }
    }
    return sm_counts[dev];
}

// shortcut: per-GPU static scratch reused by the caller stream; falls back if undersized during CUDA Graph capture.
static float* get_draft_attn_scratch(size_t needed, cudaStream_t stream) {
    static float* buffers[16] = {};
    static size_t sizes[16] = {};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 16) return nullptr;
    if (sizes[device] >= needed) return buffers[device];
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    if (buffers[device] != nullptr) {
        cudaStreamSynchronize(stream);
        cudaFree(buffers[device]);
        buffers[device] = nullptr;
        sizes[device] = 0;
    }
    constexpr size_t kMinDraftAlloc = 4u * 1024u * 1024u;
    const size_t alloc_bytes = max(needed, kMinDraftAlloc);
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, alloc_bytes) != cudaSuccess) return nullptr;
    buffers[device] = static_cast<float*>(ptr);
    sizes[device] = alloc_bytes;
    return buffers[device];
}

extern "C" int finfer_dspark_draft_paged_attn(
    const void* q_bf16,
    const void* k_blk_bf16,
    const void* v_blk_bf16,
    void* kv_cache_bf16,
    const int32_t* page_table,
    const int64_t* req_slots,
    const int64_t* ctx_lens,
    const uint8_t* stopped,
    void* out_bf16,
    float sm_scale,
    int bs,
    int gamma,
    int num_qo_heads,
    int num_kv_heads,
    int page_size,
    int max_pages_per_req,
    int scratch_page_id,
    cudaStream_t stream) {
    if (bs <= 0 || gamma <= 0 || num_kv_heads <= 0 || (num_qo_heads % num_kv_heads) != 0) {
        return -1;
    }
    const int gqa_group = num_qo_heads / num_kv_heads;
    dspark_write_block_kv_kernel<<<bs * gamma, 128, 0, stream>>>(
        static_cast<const __nv_bfloat162*>(k_blk_bf16),
        static_cast<const __nv_bfloat162*>(v_blk_bf16),
        static_cast<__nv_bfloat162*>(kv_cache_bf16),
        page_table, req_slots, ctx_lens, stopped,
        gamma, num_kv_heads, page_size, max_pages_per_req, scratch_page_id);

    const float qk_log2_scale = sm_scale * kLog2e;
    if (gqa_group == 4 && gamma <= kMaxQTile) {
        const int kv_work = bs * num_kv_heads;
        const int sm_count = get_draft_sm_count();
        int num_splits = min(8, max(1, (3 * sm_count + kv_work - 1) / kv_work));
        float* ws_base = nullptr;
        size_t o_elems = 0;
        if (num_splits > 1) {
            o_elems = static_cast<size_t>(bs) * num_qo_heads * num_splits * gamma * kHeadDim;
            const size_t lse_elems = static_cast<size_t>(bs) * num_qo_heads * num_splits * gamma;
            const size_t needed = (o_elems + lse_elems) * sizeof(float);
            ws_base = get_draft_attn_scratch(needed, stream);
            if (ws_base == nullptr) num_splits = 1;
        }
        const dim3 block(kAttnWarps * 32, 1, 1);
        if (num_splits > 1) {
            float* ws_o = ws_base;
            float* ws_lse = ws_base + o_elems;
            const dim3 grid1(num_kv_heads, bs, num_splits);
            dspark_draft_gqa4_tc_paged_attn_kernel<true><<<grid1, block, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q_bf16),
                static_cast<const __nv_bfloat16*>(kv_cache_bf16),
                page_table, req_slots, ctx_lens, stopped,
                ws_o, ws_lse, static_cast<__nv_bfloat16*>(out_bf16),
                qk_log2_scale, gamma, num_qo_heads, num_kv_heads,
                page_size, max_pages_per_req, scratch_page_id, num_splits);
            const dim3 grid2(bs, num_qo_heads, gamma);
            dspark_draft_gqa4_reduce_kernel<<<grid2, kHeadDim, 0, stream>>>(
                ws_o, ws_lse, req_slots, stopped,
                static_cast<__nv_bfloat16*>(out_bf16), gamma, num_qo_heads, num_splits);
        } else {
            const dim3 grid1(num_kv_heads, bs, 1);
            dspark_draft_gqa4_tc_paged_attn_kernel<false><<<grid1, block, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q_bf16),
                static_cast<const __nv_bfloat16*>(kv_cache_bf16),
                page_table, req_slots, ctx_lens, stopped,
                nullptr, nullptr, static_cast<__nv_bfloat16*>(out_bf16),
                qk_log2_scale, gamma, num_qo_heads, num_kv_heads,
                page_size, max_pages_per_req, scratch_page_id, 1);
        }
        return 0;
    }

    const int q_tiles = (gamma + kMaxQTile - 1) / kMaxQTile;
    const dim3 grid(num_qo_heads, bs, q_tiles);
    const dim3 block(kAttnWarps * 32, 1, 1);
    dspark_draft_noncausal_paged_attn_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(kv_cache_bf16),
        page_table, req_slots, ctx_lens, stopped,
        static_cast<__nv_bfloat16*>(out_bf16),
        qk_log2_scale, gamma, num_qo_heads, num_kv_heads, gqa_group,
        page_size, max_pages_per_req, scratch_page_id);
    return 0;
}

extern "C" int finfer_dspark_markov_greedy_step_strided(
    const void* base_logits_bf16,
    const void* w1_bf16,
    const void* w2_bf16,
    const int64_t* prev_tokens,
    int64_t* out_tokens,
    float* partial_vals,
    int32_t* partial_idx,
    int bs,
    int vocab,
    int rank,
    int logits_stride,
    int prev_stride,
    int out_stride,
    const int64_t* vocab_ids,
    cudaStream_t stream) {
    if (bs <= 0 || vocab <= 0 || rank <= 0 || (rank & 7) != 0 || rank > kMaxMarkovRank) {
        return -1;
    }
    dspark_markov_gemv_argmax_part1_kernel<<<dim3(bs, kMarkovBlocks, 1), kMarkovWarps * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(base_logits_bf16),
        static_cast<const __nv_bfloat16*>(w1_bf16),
        static_cast<const __nv_bfloat16*>(w2_bf16),
        prev_tokens, partial_vals, partial_idx, vocab, rank, logits_stride, prev_stride);
    dspark_markov_argmax_part2_kernel<<<dim3(bs, 1, 1), kMarkovBlocks, 0, stream>>>(
        partial_vals, partial_idx, out_tokens, out_stride, vocab_ids);
    return 0;
}

extern "C" int finfer_dspark_markov_greedy_step(
    const void* base_logits_bf16, const void* w1_bf16, const void* w2_bf16,
    const int64_t* prev_tokens, int64_t* out_tokens, float* partial_vals,
    int32_t* partial_idx, int bs, int vocab, int rank, cudaStream_t stream) {
    return finfer_dspark_markov_greedy_step_strided(
        base_logits_bf16, w1_bf16, w2_bf16, prev_tokens, out_tokens, partial_vals,
        partial_idx, bs, vocab, rank, vocab, 1, 1, nullptr, stream);
}

extern "C" int finfer_dspark_fused_ctx_kv_write(
    const void* kv_all_bf16,
    const void* k_norm_weights_bf16,
    void* kv_cache_bf16,
    const int32_t* page_table,
    const int64_t* req_slots,
    const int64_t* ctx_lens,
    const int32_t* counts,
    const int32_t* qo_indptr,
    int bs,
    int width,
    int num_layers,
    int kv_heads,
    int page_size,
    int max_pages_per_req,
    int num_pages_plus1,
    int scratch_page_id,
    float eps,
    float rope_theta,
    cudaStream_t stream) {
    if (bs <= 0 || width <= 0 || num_layers <= 0 || kv_heads <= 0) {
        return -1;
    }
    const dim3 grid(bs * width, num_layers, kv_heads);
    dspark_fused_ctx_kv_write_kernel<<<grid, 64, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(kv_all_bf16),
        static_cast<const __nv_bfloat16*>(k_norm_weights_bf16),
        static_cast<__nv_bfloat16*>(kv_cache_bf16),
        page_table, req_slots, ctx_lens, counts, qo_indptr,
        width, num_layers, kv_heads, page_size, max_pages_per_req,
        num_pages_plus1, scratch_page_id, eps, rope_theta);
    return 0;
}

extern "C" int finfer_dspark_prepare_verify_meta(
    const int64_t* ctx_lens,
    const int64_t* req_slots,
    const int32_t* verify_lens,
    const int32_t* page_table,
    const uint8_t* stopped,
    const int64_t* anchors,
    const int64_t* draft_tokens,
    int32_t* qo_indptr,
    int32_t* kv_indptr,
    int32_t* seq_lens_out,
    int32_t* kv_last_page_len,
    int32_t* pages_per_req_out,
    int32_t* req_slots_out,
    int32_t* kv_indices_out,
    int32_t* tok_pos_out,
    int32_t* tok_batch_idx_out,
    int64_t* verify_ids_out,
    int bs,
    int width,
    int total_rows,
    int page_size,
    int max_pages_per_req,
    int scratch_page_id,
    cudaStream_t stream) {
    if (bs <= 0 || bs > 128 || width <= 0 || total_rows <= 0) {
        return -1;
    }
    dspark_prepare_verify_meta_kernel<<<1, 256, 0, stream>>>(
        ctx_lens, req_slots, verify_lens, page_table, stopped,
        anchors, draft_tokens, qo_indptr, kv_indptr, seq_lens_out,
        kv_last_page_len, pages_per_req_out, req_slots_out, kv_indices_out,
        tok_pos_out, tok_batch_idx_out, verify_ids_out,
        bs, width, total_rows, page_size, max_pages_per_req, scratch_page_id);
    return 0;
}

extern "C" int finfer_dspark_greedy_accept_truncate(
    const void* logits_bf16,
    const int64_t* draft_tokens,
    const int32_t* qo_indptr,
    const int32_t* verify_lens,
    const int64_t* req_slots,
    const int64_t* max_committed_len,
    const uint8_t* ignore_eos,
    const int64_t* eos_ids,
    int num_eos,
    int64_t* context_len,
    int64_t* anchor,
    uint8_t* stopped,
    int64_t* out_tokens,
    int32_t* out_counts,
    int32_t* effective_counts,
    float* out_margins,
    float* top2_v1_ws,
    int32_t* top2_i1_ws,
    float* top2_v2_ws,
    int64_t* argmax_ws,
    int bs,
    int gamma,
    int total_rows,
    int vocab,
    int update_state,
    cudaStream_t stream) {
    if (bs <= 0 || bs > 128 || total_rows <= 0 || vocab <= 0) {
        return -1;
    }
    dspark_logits_top2_part1_kernel<<<dim3(kTop2Blocks, total_rows, 1), kTop2Warps * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits_bf16),
        top2_v1_ws, top2_i1_ws, top2_v2_ws, vocab);
    dspark_logits_top2_part2_kernel<<<dim3(total_rows, 1, 1), kTop2Blocks, 0, stream>>>(
        top2_v1_ws, top2_i1_ws, top2_v2_ws, argmax_ws, out_margins, vocab);
    dspark_greedy_accept_truncate_kernel<<<1, 128, 0, stream>>>(
        draft_tokens, argmax_ws, qo_indptr, verify_lens, req_slots,
        max_committed_len, ignore_eos, eos_ids, num_eos,
        context_len, anchor, stopped,
        out_tokens, out_counts, effective_counts,
        bs, gamma, update_state);
    return 0;
}
