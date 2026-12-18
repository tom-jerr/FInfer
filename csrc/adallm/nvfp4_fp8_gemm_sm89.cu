// SM89 (Ada Lovelace) NVFP4 (E2M1 + FP8 E4M3 block-16) x FP8 E4M3 Internal-Dequant GEMV & Tensor-Core GEMM
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kQuantThreads = 256;
constexpr int kQuant1BlkThreads = 1024;
constexpr int kQuant1BlkWarps = kQuant1BlkThreads / 32;
constexpr int kSingleBlockMaxPairs = 8192;

__device__ __forceinline__ unsigned warp_max(unsigned value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = max(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

__device__ __forceinline__ unsigned amax_u32_pair(uint32_t packed) {
    return max(packed & 0x7fffu, (packed >> 16) & 0x7fffu);
}

__device__ __forceinline__ uint16_t cast_bf162_to_fp8x2(uint32_t packed, float step) {
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&packed);
    const float2 v = __bfloat1622float2(b2);
    return __nv_fp8x2_e4m3(make_float2(__fdiv_rn(v.x, step), __fdiv_rn(v.y, step))).__x;
}

__global__ void __launch_bounds__(kQuant1BlkThreads) fp8_activation_quantize_1blk_sm89_kernel(
    const uint32_t* __restrict__ input,
    uint16_t* __restrict__ output,
    float* __restrict__ scale,
    int pairs) {
    __shared__ unsigned warp_maxima[kQuant1BlkWarps];
    __shared__ unsigned s_amax;

    const int tid = threadIdx.x;
    const bool vec_aligned =
        ((reinterpret_cast<uintptr_t>(input) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(output) & 7u) == 0u);
    const int vec_pairs = vec_aligned ? (pairs & ~3) : 0;

    unsigned bits = 0;
    if (vec_pairs > 0) {
        const auto* input_u4 = reinterpret_cast<const uint4*>(input);
        const int vec_count = vec_pairs >> 2;
        for (int vi = tid; vi < vec_count; vi += kQuant1BlkThreads) {
            const uint4 p4 = input_u4[vi];
            bits = max(bits, max(max(amax_u32_pair(p4.x), amax_u32_pair(p4.y)),
                                 max(amax_u32_pair(p4.z), amax_u32_pair(p4.w))));
        }
    }
    for (int i = vec_pairs + tid; i < pairs; i += kQuant1BlkThreads) {
        bits = max(bits, amax_u32_pair(input[i]));
    }

    bits = warp_max(bits);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) warp_maxima[warp] = bits;
    __syncthreads();

    if (warp == 0) {
        unsigned b = warp_max(warp_maxima[lane]);
        if (lane == 0) s_amax = b;
    }
    __syncthreads();

    const float maximum = __uint_as_float(s_amax << 16);
    const float step = (maximum < 1.e-12f ? 1.e-12f : maximum) * (1.0f / 448.f);
    if (tid == 0) *scale = step;

    if (vec_pairs > 0) {
        const auto* input_u4 = reinterpret_cast<const uint4*>(input);
        auto* output_u2 = reinterpret_cast<uint2*>(output);
        const int vec_count = vec_pairs >> 2;
        for (int vi = tid; vi < vec_count; vi += kQuant1BlkThreads) {
            const uint4 p4 = input_u4[vi];
            const uint32_t o0 =
                static_cast<uint32_t>(cast_bf162_to_fp8x2(p4.x, step)) |
                (static_cast<uint32_t>(cast_bf162_to_fp8x2(p4.y, step)) << 16);
            const uint32_t o1 =
                static_cast<uint32_t>(cast_bf162_to_fp8x2(p4.z, step)) |
                (static_cast<uint32_t>(cast_bf162_to_fp8x2(p4.w, step)) << 16);
            output_u2[vi] = make_uint2(o0, o1);
        }
    }
    for (int i = vec_pairs + tid; i < pairs; i += kQuant1BlkThreads) {
        output[i] = cast_bf162_to_fp8x2(input[i], step);
    }
}

__global__ void fp8_activation_amax_sm89_kernel(
    const uint32_t* input, unsigned* amax, int pairs) {
    __shared__ unsigned warp_maxima[kQuantThreads / 32];
    const int tid = threadIdx.x;
    const int step_stride = gridDim.x * blockDim.x;
    const int gtid = blockIdx.x * blockDim.x + tid;
    const bool vec_aligned = (reinterpret_cast<uintptr_t>(input) & 15u) == 0u;
    const int vec_pairs = vec_aligned ? (pairs & ~3) : 0;

    unsigned bits = 0;
    if (vec_pairs > 0) {
        const auto* input_u4 = reinterpret_cast<const uint4*>(input);
        const int vec_count = vec_pairs >> 2;
        for (int vi = gtid; vi < vec_count; vi += step_stride) {
            const uint4 p4 = input_u4[vi];
            bits = max(bits, max(max(amax_u32_pair(p4.x), amax_u32_pair(p4.y)),
                                 max(amax_u32_pair(p4.z), amax_u32_pair(p4.w))));
        }
    }
    for (int i = vec_pairs + gtid; i < pairs; i += step_stride) {
        bits = max(bits, amax_u32_pair(input[i]));
    }
    bits = warp_max(bits);
    const int lane = tid & 31;
    if (lane == 0) warp_maxima[tid >> 5] = bits;
    __syncthreads();
    if (tid < 32) {
        bits = warp_max(tid < kQuantThreads / 32 ? warp_maxima[tid] : 0);
        if (lane == 0) amax[blockIdx.x] = bits;
    }
}

__global__ void fp8_activation_cast_sm89_kernel(
    const uint32_t* input, uint16_t* output, float* scale,
    const unsigned* amax, int pairs) {
    // The previous launch overwrote every partial. Each warp reduces the same
    // short vector in L1, avoiding both atomic contention and a graph memset.
    unsigned bits = 0;
    for (unsigned i = threadIdx.x & 31; i < gridDim.x; i += 32) {
        bits = max(bits, amax[i]);
    }
    const float maximum = __uint_as_float(__reduce_max_sync(0xffffffffu, bits) << 16);
    // ATen implements division by a Python scalar as multiplication by its reciprocal.
    const float step = (maximum < 1.e-12f ? 1.e-12f : maximum) * (1.0f / 448.f);
    if (blockIdx.x == 0 && threadIdx.x == 0) *scale = step;

    const int step_stride = gridDim.x * blockDim.x;
    const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const bool vec_aligned =
        ((reinterpret_cast<uintptr_t>(input) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(output) & 7u) == 0u);
    const int vec_pairs = vec_aligned ? (pairs & ~3) : 0;

    if (vec_pairs > 0) {
        const auto* input_u4 = reinterpret_cast<const uint4*>(input);
        auto* output_u2 = reinterpret_cast<uint2*>(output);
        const int vec_count = vec_pairs >> 2;
        for (int vi = gtid; vi < vec_count; vi += step_stride) {
            const uint4 p4 = input_u4[vi];
            const uint32_t o0 =
                static_cast<uint32_t>(cast_bf162_to_fp8x2(p4.x, step)) |
                (static_cast<uint32_t>(cast_bf162_to_fp8x2(p4.y, step)) << 16);
            const uint32_t o1 =
                static_cast<uint32_t>(cast_bf162_to_fp8x2(p4.z, step)) |
                (static_cast<uint32_t>(cast_bf162_to_fp8x2(p4.w, step)) << 16);
            output_u2[vi] = make_uint2(o0, o1);
        }
    }
    for (int i = vec_pairs + gtid; i < pairs; i += step_stride) {
        output[i] = cast_bf162_to_fp8x2(input[i], step);
    }
}

// Map four E2M1 magnitudes to the high bytes of their FP16 encodings.
// __byte_perm ignores each selector's sign bit. Duplicate the packed bytes to
// place both signs back before inserting the zero low bytes.
__device__ __forceinline__ void decode_4fp4(uint32_t p, __half2& lo, __half2& hi) {
    const uint32_t mag = __byte_perm(0x3e3c3800u, 0x46444240u, p);
    const uint32_t dup = __byte_perm(p, 0, 0x1100);
    const uint32_t bits = mag | (dup & 0x80008000u) | ((dup << 4) & 0x00800080u);
    const uint32_t a = __byte_perm(bits, 0, 0x1404);
    const uint32_t b = __byte_perm(bits, 0, 0x3424);
    lo = *reinterpret_cast<const __half2*>(&a);
    hi = *reinterpret_cast<const __half2*>(&b);
}

__device__ __forceinline__ __half2 fp8x2_e4m3_to_half2(uint16_t bits2) {
    __half2_raw hr2 = __nv_cvt_fp8x2_to_halfraw2(bits2, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr2);
}

__device__ __forceinline__ uint4 ldg_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ uint32_t decode_4fp4_to_fp8x4_scaled(uint16_t p4, __half s_div6) {
    const __half2 s2 = __halves2half2(s_div6, s_div6);
    __half2 lo, hi;
    decode_4fp4(p4, lo, hi);
    const __half2 h01 = __hmul2(lo, s2);
    const __half2 h23 = __hmul2(hi, s2);
    const uint16_t f01 = static_cast<uint16_t>(
        __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h01), __NV_SATFINITE, __NV_E4M3));
    const uint16_t f23 = static_cast<uint16_t>(
        __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h23), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(f01) | (static_cast<uint32_t>(f23) << 16);
}

__global__ void nvfp4_decode_weights_sm89_kernel(
    const uint8_t* __restrict__ W_packed,     // [N, K / 2]
    const uint8_t* __restrict__ W_scale,      // [N, K / 16]
    uint8_t* __restrict__ W_fp8,              // [N, K]
    int N,
    int K) {
    const int kb_total = K >> 4;
    const int n = blockIdx.y;
    const int kb = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N || kb >= kb_total) return;
    const __half2 kInvSix2 = __halves2half2(__float2half(1.0f / 6.0f), __float2half(1.0f / 6.0f));
    const uint8_t* W_row = W_packed + static_cast<size_t>(n) * (K >> 1);
    const uint8_t* S_row = W_scale + static_cast<size_t>(n) * kb_total;
    const uint16_t s_pair = *reinterpret_cast<const uint16_t*>(S_row + (kb & ~1));
    const __half2 s01 = __hmul2(fp8x2_e4m3_to_half2(s_pair), kInvSix2);
    const __half sv = (kb & 1) ? s01.y : s01.x;
    const uint2 w8 = *reinterpret_cast<const uint2*>(W_row + kb * 8);
    uint32_t out[4];
    out[0] = decode_4fp4_to_fp8x4_scaled(static_cast<uint16_t>(w8.x & 0xFFFFu), sv);
    out[1] = decode_4fp4_to_fp8x4_scaled(static_cast<uint16_t>(w8.x >> 16), sv);
    out[2] = decode_4fp4_to_fp8x4_scaled(static_cast<uint16_t>(w8.y & 0xFFFFu), sv);
    out[3] = decode_4fp4_to_fp8x4_scaled(static_cast<uint16_t>(w8.y >> 16), sv);
    *reinterpret_cast<uint4*>(W_fp8 + static_cast<size_t>(n) * K + kb * 16) =
        make_uint4(out[0], out[1], out[2], out[3]);
}

__device__ __forceinline__ void cp_async_cg_16_ptr(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_size = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* gmem_ptr, bool pred) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_size = pred ? 4 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

// ============================================================================
// Kernel A: Memory-bound NVFP4 x FP8 Multi-Row GEMV (1 <= M <= 4)
// Each warp (32 lanes) computes 1 output row n across K using 128-bit __ldg loads,
// __half2 vectorized block-16 dot products (max 8 terms * 6 * 448 = 21504 < 65504),
// and FP32 block-scaled accumulation.
// ============================================================================
template <int M, int WARPS_PER_BLOCK, int ROWS>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32) nvfp4_fp8_gemv_sm89_kernel(
    const uint8_t* __restrict__ A_fp8,        // [M, K]
    const float* __restrict__ A_scale_ptr,    // scalar
    const uint8_t* __restrict__ W_packed,     // [N, K / 2]
    const uint8_t* __restrict__ W_scale,      // [N, K / 16]
    const float* __restrict__ W_gscale_ptr,   // scalar
    __nv_bfloat16* __restrict__ Out,          // [M, N]
    int N,
    int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * ROWS;
    if (n0 >= N) return;

    const int k_packed_stride = K >> 1;
    const int k_scale_stride = K >> 4;
    int row[ROWS];
    const uint8_t* W_row[ROWS];
    const uint8_t* S_row[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        row[r] = min(n0 + r, N - 1);
        W_row[r] = W_packed + static_cast<size_t>(row[r]) * k_packed_stride;
        S_row[r] = W_scale + static_cast<size_t>(row[r]) * k_scale_stride;
    }

    float acc[ROWS][M];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    // Keep adjacent block pairs on the same lane to preserve FP32 accumulation order.
    for (int k_base = lane * 32; k_base < K; k_base += 1024) {
        uint4 w4[ROWS];
        float scales[ROWS][2];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            w4[r] = ldg_cs_u4(W_row[r] + (k_base >> 1));
            const uint16_t s_pair = __ldg(reinterpret_cast<const uint16_t*>(
                S_row[r] + (k_base >> 4)));
            const float2 s_f2 = __half22float2(fp8x2_e4m3_to_half2(s_pair));
            scales[r][0] = s_f2.x;
            scales[r][1] = s_f2.y;
        }

#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            __half2 w_h2[ROWS][8];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint32_t w_words[4] = {w4[r].x, w4[r].y, w4[r].z, w4[r].w};
#pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    const uint32_t ww = w_words[blk * 2 + wi];
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        const int idx = wi * 4 + b * 2;
                        decode_4fp4(ww >> (b * 16), w_h2[r][idx], w_h2[r][idx + 1]);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 a4 = __ldg(reinterpret_cast<const uint4*>(
                    A_fp8 + static_cast<size_t>(m) * K + k_base + blk * 16));
                const uint32_t a_words[4] = {a4.x, a4.y, a4.z, a4.w};
                __half2 sum2[ROWS];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) sum2[r] = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t aw = a_words[i];
                    const __half2 a0 = fp8x2_e4m3_to_half2(static_cast<uint16_t>(aw & 0xFFFFu));
                    const __half2 a1 = fp8x2_e4m3_to_half2(static_cast<uint16_t>(aw >> 16));
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        sum2[r] = __hfma2(w_h2[r][i * 2], a0, sum2[r]);
                        sum2[r] = __hfma2(w_h2[r][i * 2 + 1], a1, sum2[r]);
                    }
                }
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const float2 sf2 = __half22float2(sum2[r]);
                    acc[r][m] = fmaf(scales[r][blk], sf2.x + sf2.y, acc[r][m]);
                }
            }
        }
    }

    const float combined_scale = (*A_scale_ptr) * (*W_gscale_ptr);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (n0 + r >= N) break;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = acc[r][m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            }
            if (lane == 0) {
                Out[static_cast<size_t>(m) * N + n0 + r] = __float2bfloat16(v * combined_scale);
            }
        }
    }
}

// ============================================================================
// Kernel B: Compute-bound NVFP4 x FP8 Tensor Core GEMM (M > 7)
// Uses SM89 mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 with
// double-buffered cp.async, adaptive Split-K, and in-register FP4 -> FP8 decode.
// ============================================================================
template <int BM, int BN, int BK, int WARPS_M, int WARPS_N, bool SPLIT_K>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32) nvfp4_fp8_gemm_sm89_kernel(
    const uint8_t* __restrict__ A_fp8,        // [M, K]
    const float* __restrict__ A_scale_ptr,    // scalar
    const uint8_t* __restrict__ W_packed,     // [N, K / 2]
    const uint8_t* __restrict__ W_scale,      // [N, K / 16]
    const float* __restrict__ W_gscale_ptr,   // scalar
    __nv_bfloat16* __restrict__ Out,          // [M, N] (used when !SPLIT_K)
    float* __restrict__ Partial,              // [split_k, M, N] (used when SPLIT_K)
    int M,
    int N,
    int K) {
    constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int MI = WM / 16;
    constexpr int NI = WN / 8;
    constexpr int SA_STRIDE = BK + 16;       // 16B aligned
    constexpr int SW_STRIDE = (BK / 2) + 16; // 16B aligned
    constexpr int SS_STRIDE = (BK / 16) + 4; // 4B aligned
    constexpr int A_VEC_PER_ROW = BK / 16;
    constexpr int W_VEC_PER_ROW = BK / 32;
    constexpr int S_CHUNKS_PER_ROW = BK / 64;
    static_assert((BK % 64) == 0, "BK must be a multiple of 64");

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;

    const int warp_m = (warp_id / WARPS_N) * WM;
    const int warp_n = (warp_id % WARPS_N) * WN;

    const int pid = blockIdx.x;
    const int grid_m = (M + BM - 1) / BM;
    const int grid_n = (N + BN - 1) / BN;
    constexpr int GROUP_M = 8;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    const int tile_m = first_pid_m + (pid % group_size_m);
    const int tile_n = (pid % num_pid_in_group) / group_size_m;
    const int cta_m = tile_m * BM;
    const int cta_n = tile_n * BN;
    if (cta_m >= M || cta_n >= N) return;

    const int total_k_tiles = (K + BK - 1) / BK;
    const int split_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int split_k = SPLIT_K ? static_cast<int>(gridDim.y) : 1;
    const int kt_start = SPLIT_K ? (total_k_tiles * split_id) / split_k : 0;
    const int kt_end = SPLIT_K ? (total_k_tiles * (split_id + 1)) / split_k : total_k_tiles;
    const int num_kt = kt_end - kt_start;
    if (num_kt <= 0) return;

    __shared__ __align__(16) uint8_t sA[2][BM * SA_STRIDE];
    __shared__ __align__(16) uint8_t sW[2][BN * SW_STRIDE];
    __shared__ __align__(16) uint8_t sS[2][BN * SS_STRIDE];

    float acc[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.0f;

    const __half kInvSix = __float2half(1.0f / 6.0f);
    const __half2 kInvSix2 = __halves2half2(kInvSix, kInvSix);
    const int k_packed_stride = K >> 1;
    const int k_scale_stride = K >> 4;

    auto issue_load_tile = [&](int buf, int k0) {
        constexpr int A_TOTAL_VEC = BM * A_VEC_PER_ROW;
#pragma unroll
        for (int idx = tid; idx < A_TOTAL_VEC; idx += NUM_THREADS) {
            const int r = idx / A_VEC_PER_ROW;
            const int c_vec = (idx % A_VEC_PER_ROW) << 4;
            const int gm = cta_m + r;
            const int gk = k0 + c_vec;
            const bool pred = (gm < M && gk < K);
            const uint8_t* gptr = pred ? (A_fp8 + static_cast<size_t>(gm) * K + gk) : A_fp8;
            cp_async_cg_16(sA[buf] + r * SA_STRIDE + c_vec, gptr, pred);
        }
        constexpr int W_TOTAL_VEC = BN * W_VEC_PER_ROW;
#pragma unroll
        for (int idx = tid; idx < W_TOTAL_VEC; idx += NUM_THREADS) {
            const int r = idx / W_VEC_PER_ROW;
            const int c_vec = (idx % W_VEC_PER_ROW) << 4;
            const int gn = cta_n + r;
            const int gkp = (k0 >> 1) + c_vec;
            const bool pred = (gn < N && gkp < k_packed_stride);
            const uint8_t* gptr = pred ? (W_packed + static_cast<size_t>(gn) * k_packed_stride + gkp) : W_packed;
            cp_async_cg_16(sW[buf] + r * SW_STRIDE + c_vec, gptr, pred);
        }
        constexpr int S_TOTAL_CHUNKS = BN * S_CHUNKS_PER_ROW;
#pragma unroll
        for (int idx = tid; idx < S_TOTAL_CHUNKS; idx += NUM_THREADS) {
            const int r = idx / S_CHUNKS_PER_ROW;
            const int c_s = (idx % S_CHUNKS_PER_ROW) << 2;
            const int gn = cta_n + r;
            const int gks = (k0 >> 4) + c_s;
            const bool pred = (gn < N && gks < k_scale_stride);
            const uint8_t* gptr = pred ? (W_scale + static_cast<size_t>(gn) * k_scale_stride + gks) : W_scale;
            cp_async_ca_4(sS[buf] + r * SS_STRIDE + c_s, gptr, pred);
        }
    };

    auto compute_tile = [&](int buf) {
        // BK / 32 steps of m16n8k32 per K tile
#pragma unroll
        for (int kk = 0; kk < (BK / 32); ++kk) {
            const int k_byte_off = kk * 32;
            const int wp_off = kk * 16;
            const int ws_off = kk * 2;

            uint32_t b_frag[NI][2];
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int n_idx = warp_n + ni * 8 + group;
                const uint16_t p0 = *reinterpret_cast<const uint16_t*>(
                    sW[buf] + n_idx * SW_STRIDE + wp_off + tid_g * 2);
                const uint16_t p1 = *reinterpret_cast<const uint16_t*>(
                    sW[buf] + n_idx * SW_STRIDE + wp_off + 8 + tid_g * 2);
                const uint16_t s_pair = *reinterpret_cast<const uint16_t*>(
                    sS[buf] + n_idx * SS_STRIDE + ws_off);
                const __half2 s01 = __hmul2(fp8x2_e4m3_to_half2(s_pair), kInvSix2);
                b_frag[ni][0] = decode_4fp4_to_fp8x4_scaled(p0, s01.x);
                b_frag[ni][1] = decode_4fp4_to_fp8x4_scaled(p1, s01.y);
            }

#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int m0 = warp_m + mi * 16 + group;
                const int m1 = m0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(
                    sA[buf] + m0 * SA_STRIDE + k_byte_off + tid_g * 4);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(
                    sA[buf] + m1 * SA_STRIDE + k_byte_off + tid_g * 4);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(
                    sA[buf] + m0 * SA_STRIDE + k_byte_off + 16 + tid_g * 4);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(
                    sA[buf] + m1 * SA_STRIDE + k_byte_off + 16 + tid_g * 4);
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]),
                          "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b_frag[ni][0]), "r"(b_frag[ni][1])
                    );
                }
            }
        }
    };

    int buf = 0;
    issue_load_tile(buf, kt_start * BK);
    asm volatile("cp.async.commit_group;\n" ::);
    if (num_kt > 1) {
        issue_load_tile(buf ^ 1, (kt_start + 1) * BK);
        asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int i = 0; i < num_kt; ++i) {
        if (i + 1 < num_kt) {
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        compute_tile(buf);
        __syncthreads();
        if (i + 2 < num_kt) {
            issue_load_tile(buf, (kt_start + i + 2) * BK);
            asm volatile("cp.async.commit_group;\n" ::);
        }
        buf ^= 1;
    }

    if constexpr (SPLIT_K) {
        const size_t split_base = static_cast<size_t>(split_id) * M * N;
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            const int r0 = cta_m + warp_m + mi * 16 + group;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int c0 = cta_n + warp_n + ni * 8 + tid_g * 2;
                const int c1 = c0 + 1;
                if (r0 < M) {
                    const size_t row0 = split_base + static_cast<size_t>(r0) * N;
                    if (c0 < N) Partial[row0 + c0] = acc[mi][ni][0];
                    if (c1 < N) Partial[row0 + c1] = acc[mi][ni][1];
                }
                if (r1 < M) {
                    const size_t row1 = split_base + static_cast<size_t>(r1) * N;
                    if (c0 < N) Partial[row1 + c0] = acc[mi][ni][2];
                    if (c1 < N) Partial[row1 + c1] = acc[mi][ni][3];
                }
            }
        }
    } else {
        const float combined_scale = 6.0f * (*A_scale_ptr) * (*W_gscale_ptr);
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            const int r0 = cta_m + warp_m + mi * 16 + group;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int c0 = cta_n + warp_n + ni * 8 + tid_g * 2;
                const int c1 = c0 + 1;
                if (r0 < M) {
                    if (c0 < N) Out[static_cast<size_t>(r0) * N + c0] = __float2bfloat16(acc[mi][ni][0] * combined_scale);
                    if (c1 < N) Out[static_cast<size_t>(r0) * N + c1] = __float2bfloat16(acc[mi][ni][1] * combined_scale);
                }
                if (r1 < M) {
                    if (c0 < N) Out[static_cast<size_t>(r1) * N + c0] = __float2bfloat16(acc[mi][ni][2] * combined_scale);
                    if (c1 < N) Out[static_cast<size_t>(r1) * N + c1] = __float2bfloat16(acc[mi][ni][3] * combined_scale);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) nvfp4_splitk_reduce_sm89_kernel(
    const float* __restrict__ Partial,
    const float* __restrict__ A_scale_ptr,
    const float* __restrict__ W_gscale_ptr,
    __nv_bfloat16* __restrict__ Out,
    int M,
    int N,
    int split_k) {
    const float combined_scale = 6.0f * (*A_scale_ptr) * (*W_gscale_ptr);
    const size_t total = static_cast<size_t>(M) * N;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool aligned_out = ((reinterpret_cast<uintptr_t>(Out) & 3u) == 0u);
    if ((N & 1) == 0 && aligned_out) {
        const size_t total2 = total >> 1;
        const auto* p2 = reinterpret_cast<const float2*>(Partial);
        auto* out2 = reinterpret_cast<__nv_bfloat162*>(Out);
        for (size_t i = tid; i < total2; i += stride) {
            float s0 = 0.0f;
            float s1 = 0.0f;
            for (int k = 0; k < split_k; ++k) {
                const float2 v = p2[static_cast<size_t>(k) * total2 + i];
                s0 += v.x;
                s1 += v.y;
            }
            out2[i] = __floats2bfloat162_rn(s0 * combined_scale, s1 * combined_scale);
        }
    } else {
        for (size_t i = tid; i < total; i += stride) {
            float s = 0.0f;
            for (int k = 0; k < split_k; ++k) {
                s += Partial[static_cast<size_t>(k) * total + i];
            }
            Out[i] = __float2bfloat16(s * combined_scale);
        }
    }
}

// Pure FP8 GEMM on pre-decoded NVFP4 weights (same k-order mma as fused kernel).
template <int BM, int BN, int BK, int WARPS_M, int WARPS_N>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32) nvfp4_fp8_gemm_decoded_sm89_kernel(
    const uint8_t* __restrict__ A_fp8,
    const float* __restrict__ A_scale_ptr,
    const uint8_t* __restrict__ W_fp8,        // [N, K] pre-decoded with scale/6 folded
    const float* __restrict__ W_gscale_ptr,
    __nv_bfloat16* __restrict__ Out,
    int M,
    int N,
    int K) {
    constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int MI = WM / 16;
    constexpr int NI = WN / 8;
    constexpr int SA_STRIDE = BK + 16;
    constexpr int SB_STRIDE = BK + 16;
    constexpr int VECS_PER_ROW = BK / 16;
    static_assert(BK == 64 && MI > 0 && NI > 0 && (NI % 2) == 0, "unsupported decoded config");

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int mat = lane >> 3;
    const int mat_row = lane & 7;

    const int warp_m = (warp_id / WARPS_N) * WM;
    const int warp_n = (warp_id % WARPS_N) * WN;

    const int pid = blockIdx.x;
    const int grid_m = (M + BM - 1) / BM;
    const int grid_n = (N + BN - 1) / BN;
    constexpr int GROUP_M = 32;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    const int tile_m = first_pid_m + (pid % group_size_m);
    const int tile_n = (pid % num_pid_in_group) / group_size_m;
    const int cta_m = tile_m * BM;
    const int cta_n = tile_n * BN;
    if (cta_m >= M || cta_n >= N) return;

    __shared__ __align__(16) uint8_t sA[2][BM * SA_STRIDE];
    __shared__ __align__(16) uint8_t sB[2][BN * SB_STRIDE];

    float acc[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.0f;

    const int num_k_tiles = (K + BK - 1) / BK;

    const uint32_t sa_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA));
    const uint32_t sb_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB));

    auto issue_load_tile = [&](int buf, int k0) {
        constexpr int A_TOTAL_VEC = BM * VECS_PER_ROW;
#pragma unroll
        for (int idx = tid; idx < A_TOTAL_VEC; idx += NUM_THREADS) {
            const int r = idx >> 2;
            const int c_vec = (idx & 3) << 4;
            const int gm = cta_m + r;
            const int gk = k0 + c_vec;
            const bool pred = (gm < M && gk < K);
            const uint8_t* gptr = pred ? (A_fp8 + static_cast<size_t>(gm) * K + gk) : A_fp8;
            cp_async_cg_16(sA[buf] + r * SA_STRIDE + c_vec, gptr, pred);
        }
        constexpr int B_TOTAL_VEC = BN * VECS_PER_ROW;
#pragma unroll
        for (int idx = tid; idx < B_TOTAL_VEC; idx += NUM_THREADS) {
            const int r = idx >> 2;
            const int c_vec = (idx & 3) << 4;
            const int gn = cta_n + r;
            const int gk = k0 + c_vec;
            const bool pred = (gn < N && gk < K);
            const uint8_t* gptr = pred ? (W_fp8 + static_cast<size_t>(gn) * K + gk) : W_fp8;
            cp_async_cg_16(sB[buf] + r * SB_STRIDE + c_vec, gptr, pred);
        }
    };

    auto compute_tile = [&](int buf) {
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int k_byte_off = kk * 32;
            uint32_t b_frag[NI][2];
#pragma unroll
            for (int j = 0; j < NI / 2; ++j) {
                const int row = warp_n + j * 16 + (mat & 1) * 8 + mat_row;
                const int col = k_byte_off + (mat >> 1) * 16;
                const uint32_t addr = sb_base + buf * (BN * SB_STRIDE) +
                    row * SB_STRIDE + col;
                uint32_t r0, r1, r2, r3;
                ldmatrix_x4(addr, r0, r1, r2, r3);
                b_frag[j * 2][0] = r0;
                b_frag[j * 2 + 1][0] = r1;
                b_frag[j * 2][1] = r2;
                b_frag[j * 2 + 1][1] = r3;
            }
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int row = warp_m + mi * 16 + (mat & 1) * 8 + mat_row;
                const int col = k_byte_off + (mat >> 1) * 16;
                const uint32_t addr = sa_base + buf * (BM * SA_STRIDE) +
                    row * SA_STRIDE + col;
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(addr, a0, a1, a2, a3);
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]),
                          "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b_frag[ni][0]), "r"(b_frag[ni][1])
                    );
                }
            }
        }
    };

    const bool interior = (cta_m + BM <= M) && (cta_n + BN <= N) && (K % BK == 0);
    if (interior) {
        constexpr int A_ROWS = BM / (NUM_THREADS / VECS_PER_ROW);
        constexpr int B_ROWS = BN / (NUM_THREADS / VECS_PER_ROW);
        static_assert(NUM_THREADS % VECS_PER_ROW == 0, "bad thread/vector layout");
        constexpr int ROW_STEP = NUM_THREADS / VECS_PER_ROW;
        const int rbase = tid >> 2;
        const int cvec = (tid & 3) << 4;
        const uint8_t* aptr[A_ROWS];
        const uint8_t* bptr[B_ROWS];
#pragma unroll
        for (int i = 0; i < A_ROWS; ++i)
            aptr[i] = A_fp8 + static_cast<size_t>(cta_m + rbase + i * ROW_STEP) * K + cvec;
#pragma unroll
        for (int i = 0; i < B_ROWS; ++i)
            bptr[i] = W_fp8 + static_cast<size_t>(cta_n + rbase + i * ROW_STEP) * K + cvec;
        uint32_t sa0[A_ROWS], sb0[B_ROWS];
#pragma unroll
        for (int i = 0; i < A_ROWS; ++i)
            sa0[i] = sa_base + (rbase + i * ROW_STEP) * SA_STRIDE + cvec;
#pragma unroll
        for (int i = 0; i < B_ROWS; ++i)
            sb0[i] = sb_base + (rbase + i * ROW_STEP) * SB_STRIDE + cvec;

        for (int buf_i = 0, k0 = 0; buf_i < 2 && buf_i < num_k_tiles; ++buf_i, k0 += BK) {
            const uint32_t abuf = buf_i * (BM * SA_STRIDE);
            const uint32_t bbuf = buf_i * (BN * SB_STRIDE);
#pragma unroll
            for (int i = 0; i < A_ROWS; ++i)
                cp_async_cg_16_ptr(sa0[i] + abuf, aptr[i] + k0);
#pragma unroll
            for (int i = 0; i < B_ROWS; ++i)
                cp_async_cg_16_ptr(sb0[i] + bbuf, bptr[i] + k0);
            asm volatile("cp.async.commit_group;\n" ::);
        }

        int buf = 0;
        int k_next = 2 * BK;
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            if (kt + 1 < num_k_tiles) {
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
            compute_tile(buf);
            __syncthreads();
            if (kt + 2 < num_k_tiles) {
                const uint32_t abuf = buf * (BM * SA_STRIDE);
                const uint32_t bbuf = buf * (BN * SB_STRIDE);
#pragma unroll
                for (int i = 0; i < A_ROWS; ++i)
                    cp_async_cg_16_ptr(sa0[i] + abuf, aptr[i] + k_next);
#pragma unroll
                for (int i = 0; i < B_ROWS; ++i)
                    cp_async_cg_16_ptr(sb0[i] + bbuf, bptr[i] + k_next);
                asm volatile("cp.async.commit_group;\n" ::);
                k_next += BK;
            }
            buf ^= 1;
        }
    } else {
        int buf = 0;
        issue_load_tile(buf, 0);
        asm volatile("cp.async.commit_group;\n" ::);
        if (num_k_tiles > 1) {
            issue_load_tile(buf ^ 1, BK);
            asm volatile("cp.async.commit_group;\n" ::);
        }
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            if (kt + 1 < num_k_tiles) {
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
            compute_tile(buf);
            __syncthreads();
            if (kt + 2 < num_k_tiles) {
                issue_load_tile(buf, (kt + 2) * BK);
                asm volatile("cp.async.commit_group;\n" ::);
            }
            buf ^= 1;
        }
    }

    const float combined_scale = 6.0f * (*A_scale_ptr) * (*W_gscale_ptr);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
        const int r0 = cta_m + warp_m + mi * 16 + group;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            const int c0 = cta_n + warp_n + ni * 8 + tid_g * 2;
            const int c1 = c0 + 1;
            if (r0 < M) {
                if (c0 < N) Out[static_cast<size_t>(r0) * N + c0] = __float2bfloat16(acc[mi][ni][0] * combined_scale);
                if (c1 < N) Out[static_cast<size_t>(r0) * N + c1] = __float2bfloat16(acc[mi][ni][1] * combined_scale);
            }
            if (r1 < M) {
                if (c0 < N) Out[static_cast<size_t>(r1) * N + c0] = __float2bfloat16(acc[mi][ni][2] * combined_scale);
                if (c1 < N) Out[static_cast<size_t>(r1) * N + c1] = __float2bfloat16(acc[mi][ni][3] * combined_scale);
            }
        }
    }
}

}  // namespace

static int get_sm_count() {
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

// shortcut: per-GPU static scratch buffers reused by the caller stream; falls back if undersized during CUDA Graph capture.
static uint8_t* get_device_scratch(
    uint8_t** buffers, size_t* sizes, size_t needed, size_t min_alloc, cudaStream_t stream) {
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
    const size_t alloc_bytes = max(needed, min_alloc);
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, alloc_bytes) != cudaSuccess) return nullptr;
    buffers[device] = static_cast<uint8_t*>(ptr);
    sizes[device] = alloc_bytes;
    return buffers[device];
}

static uint8_t* get_decode_scratch(size_t needed, cudaStream_t stream) {
    static uint8_t* buffers[16] = {};
    static size_t sizes[16] = {};
    return get_device_scratch(buffers, sizes, needed, needed, stream);
}

static float* get_splitk_scratch(size_t needed, cudaStream_t stream) {
    static uint8_t* buffers[16] = {};
    static size_t sizes[16] = {};
    constexpr size_t kMinSplitKAlloc = 4u * 1024u * 1024u;
    return reinterpret_cast<float*>(
        get_device_scratch(buffers, sizes, needed, kMinSplitKAlloc, stream));
}

template <int BM, int BN, int BK, int WARPS_M, int WARPS_N, bool ALLOW_SPLIT_K = true>
static void launch_gemm_adaptive(
    const uint8_t* A,
    const float* As,
    const uint8_t* Wp,
    const uint8_t* Ws,
    const float* Wgs,
    __nv_bfloat16* O,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    const int grid_m = (M + BM - 1) / BM;
    const int grid_n = (N + BN - 1) / BN;
    const int num_tiles = grid_m * grid_n;
    const int total_k_tiles = (K + BK - 1) / BK;
    const int sm_count = get_sm_count();
    int split_k = 1;
    if constexpr (ALLOW_SPLIT_K) {
        if (num_tiles < 5 * sm_count && K >= 2048) {
            const int max_splits_by_k = max(1, total_k_tiles / max(4, 1024 / BK));
            const int target_ctas = 10 * sm_count;
            split_k = (target_ctas + num_tiles - 1) / num_tiles;
            split_k = min(8, min(max_splits_by_k, max(1, split_k)));
        }
    }
    float* partial = nullptr;
    if (split_k > 1) {
        const size_t needed = static_cast<size_t>(split_k) * M * N * sizeof(float);
        partial = get_splitk_scratch(needed, stream);
        if (partial == nullptr) split_k = 1;
    }
    const dim3 block(WARPS_M * WARPS_N * 32, 1, 1);
    if (split_k > 1) {
        const dim3 grid(num_tiles, split_k, 1);
        nvfp4_fp8_gemm_sm89_kernel<BM, BN, BK, WARPS_M, WARPS_N, true>
            <<<grid, block, 0, stream>>>(A, As, Wp, Ws, Wgs, O, partial, M, N, K);
        const size_t total = static_cast<size_t>(M) * N;
        const size_t work =
            ((N & 1) == 0 && ((reinterpret_cast<uintptr_t>(O) & 3u) == 0u)) ? (total >> 1) : total;
        const int red_blocks = static_cast<int>(min(static_cast<size_t>(4096), (work + 255) / 256));
        nvfp4_splitk_reduce_sm89_kernel<<<red_blocks, 256, 0, stream>>>(
            partial, As, Wgs, O, M, N, split_k);
    } else {
        nvfp4_fp8_gemm_sm89_kernel<BM, BN, BK, WARPS_M, WARPS_N, false>
            <<<dim3(num_tiles, 1, 1), block, 0, stream>>>(
                A, As, Wp, Ws, Wgs, O, nullptr, M, N, K);
    }
}

extern "C" int finfer_adallm_fp8_activation_quantize_v2(
    const void* input, void* output, float* workspace, int workspace_words, int pairs, cudaStream_t stream) {
    if (pairs <= 0 || workspace_words < 1) return -1;
    if (pairs <= kSingleBlockMaxPairs) {
        fp8_activation_quantize_1blk_sm89_kernel<<<1, kQuant1BlkThreads, 0, stream>>>(
            static_cast<const uint32_t*>(input), static_cast<uint16_t*>(output), workspace, pairs);
        return 0;
    }
    const int blocks = pairs <= 32768 ? 32 : (pairs <= 65536 ? 64 : 96);
    if (workspace_words < blocks + 1) return -1;
    auto* amax = reinterpret_cast<unsigned*>(workspace + 1);
    fp8_activation_amax_sm89_kernel<<<blocks, kQuantThreads, 0, stream>>>(
        static_cast<const uint32_t*>(input), amax, pairs);
    fp8_activation_cast_sm89_kernel<<<blocks, kQuantThreads, 0, stream>>>(
        static_cast<const uint32_t*>(input), static_cast<uint16_t*>(output), workspace, amax, pairs);
    return 0;
}

extern "C" int finfer_adallm_nvfp4_fp8_linear(
    const void* a_fp8,
    const void* a_scale,
    const void* w_packed,
    const void* w_scale,
    const void* w_gscale,
    void* out_bf16,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0) {
        return -1;
    }

    const auto* A = static_cast<const uint8_t*>(a_fp8);
    const auto* As = static_cast<const float*>(a_scale);
    const auto* Wp = static_cast<const uint8_t*>(w_packed);
    const auto* Ws = static_cast<const uint8_t*>(w_scale);
    const auto* Wgs = static_cast<const float*>(w_gscale);
    auto* O = static_cast<__nv_bfloat16*>(out_bf16);

    if (M <= 4) {
        constexpr int WARPS = 4;
        constexpr int ROWS = 2;
        const dim3 grid((N + WARPS * ROWS - 1) / (WARPS * ROWS), 1, 1);
        const dim3 block(WARPS * 32, 1, 1);
        if (M == 1) {
            nvfp4_fp8_gemv_sm89_kernel<1, WARPS, ROWS><<<grid, block, 0, stream>>>(A, As, Wp, Ws, Wgs, O, N, K);
        } else if (M == 2) {
            nvfp4_fp8_gemv_sm89_kernel<2, WARPS, ROWS><<<grid, block, 0, stream>>>(A, As, Wp, Ws, Wgs, O, N, K);
        } else if (M == 3) {
            nvfp4_fp8_gemv_sm89_kernel<3, WARPS, ROWS><<<grid, block, 0, stream>>>(A, As, Wp, Ws, Wgs, O, N, K);
        } else {
            nvfp4_fp8_gemv_sm89_kernel<4, WARPS, ROWS><<<grid, block, 0, stream>>>(A, As, Wp, Ws, Wgs, O, N, K);
        }
    } else if (M <= 7) {
        constexpr int WARPS = 4;
        constexpr int ROWS = 1;
        const dim3 grid((N + WARPS * ROWS - 1) / (WARPS * ROWS), 1, 1);
        const dim3 block(WARPS * 32, 1, 1);
        if (M == 5) {
            nvfp4_fp8_gemv_sm89_kernel<5, WARPS, ROWS><<<grid, block, 0, stream>>>(A, As, Wp, Ws, Wgs, O, N, K);
        } else if (M == 6) {
            nvfp4_fp8_gemv_sm89_kernel<6, WARPS, ROWS><<<grid, block, 0, stream>>>(A, As, Wp, Ws, Wgs, O, N, K);
        } else {
            nvfp4_fp8_gemv_sm89_kernel<7, WARPS, ROWS><<<grid, block, 0, stream>>>(A, As, Wp, Ws, Wgs, O, N, K);
        }
    } else if (M <= 16) {
        launch_gemm_adaptive<16, 32, 128, 1, 4, false>(A, As, Wp, Ws, Wgs, O, M, N, K, stream);
    } else if (M <= 32) {
        if (N <= 2560) {
            launch_gemm_adaptive<32, 32, 256, 1, 4>(A, As, Wp, Ws, Wgs, O, M, N, K, stream);
        } else {
            launch_gemm_adaptive<32, 64, 128, 1, 4>(A, As, Wp, Ws, Wgs, O, M, N, K, stream);
        }
    } else if (M <= 96) {
        if (N >= 15360) {
            // Wide gate/up projections already fill the device without split-K.
            if (M <= 64) {
                launch_gemm_adaptive<64, 64, 128, 1, 4, false>(A, As, Wp, Ws, Wgs, O, M, N, K, stream);
            } else {
                launch_gemm_adaptive<96, 64, 128, 1, 4, false>(A, As, Wp, Ws, Wgs, O, M, N, K, stream);
            }
        } else if (N <= 2560) {
            launch_gemm_adaptive<64, 64, 128, 1, 4>(A, As, Wp, Ws, Wgs, O, M, N, K, stream);
        } else {
            launch_gemm_adaptive<64, 128, 128, 1, 8>(A, As, Wp, Ws, Wgs, O, M, N, K, stream);
        }
    } else if (M <= 384) {
        // Up to three M tiles, decoding in registers avoids a full FP8 weight round trip.
        launch_gemm_adaptive<128, 64, 64, 1, 4, false>(A, As, Wp, Ws, Wgs, O, M, N, K, stream);
    } else {
        constexpr int BM = 64;
        constexpr int BN = 128;
        constexpr int BK = 64;
        const size_t needed = static_cast<size_t>(N) * static_cast<size_t>(K);
        uint8_t* scratch = (N <= 65535) ? get_decode_scratch(needed, stream) : nullptr;
        if (scratch != nullptr) {
            constexpr int DTHREADS = 32;
            const int kb_total = K >> 4;
            const dim3 dgrid((kb_total + DTHREADS - 1) / DTHREADS, N, 1);
            nvfp4_decode_weights_sm89_kernel<<<dgrid, DTHREADS, 0, stream>>>(Wp, Ws, scratch, N, K);
            const int num_ctas = ((N + BN - 1) / BN) * ((M + BM - 1) / BM);
            nvfp4_fp8_gemm_decoded_sm89_kernel<BM, BN, BK, 1, 8><<<dim3(num_ctas, 1, 1), dim3(8 * 32, 1, 1), 0, stream>>>(
                A, As, scratch, Wgs, O, M, N, K);
        } else {
            constexpr int BM2 = 128;
            constexpr int BN2 = 128;
            constexpr int BK2 = 64;
            const int num_ctas = ((N + BN2 - 1) / BN2) * ((M + BM2 - 1) / BM2);
            nvfp4_fp8_gemm_sm89_kernel<BM2, BN2, BK2, 2, 4, false><<<dim3(num_ctas, 1, 1), dim3(8 * 32, 1, 1), 0, stream>>>(
                A, As, Wp, Ws, Wgs, O, nullptr, M, N, K);
        }
    }
    return 0;
}
