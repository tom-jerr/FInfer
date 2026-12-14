// SM89 (Ada Lovelace) NVFP4 (E2M1 + FP8 E4M3 block-16) x FP8 E4M3 Internal-Dequant GEMV & Tensor-Core GEMM
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

// Register-only E2M1 nibble-pair -> IEEE FP16x2 decoder (zero constant-cache serialization).
__device__ __forceinline__ __half2 decode_2fp4_to_half2_raw(uint32_t byte_val) {
    // Upper bytes of IEEE FP16 for E2M1 magnitudes 0..7:
    //   0: 0x00 (+0.0), 1: 0x38 (+0.5), 2: 0x3C (+1.0), 3: 0x3E (+1.5)
    //   4: 0x40 (+2.0), 5: 0x42 (+3.0), 6: 0x44 (+4.0), 7: 0x46 (+6.0)
    const uint32_t u0 = byte_val & 0x7u;
    const uint32_t u1 = (byte_val >> 4) & 0x7u;
    const uint32_t sel = (u0 << 4) | (u1 << 12);
    const uint32_t mag = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
    const uint32_t sgn = ((byte_val & 0x08u) << 12) | ((byte_val & 0x80u) << 24);
    const uint32_t packed = mag | sgn;
    return *reinterpret_cast<const __half2*>(&packed);
}

__device__ __forceinline__ __half2 fp8x2_e4m3_to_half2(uint16_t bits2) {
    __half2_raw hr2 = __nv_cvt_fp8x2_to_halfraw2(bits2, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr2);
}

__device__ __forceinline__ uint32_t decode_4fp4_to_fp8x4_scaled(uint16_t p4, __half s_div6) {
    const __half2 s2 = __halves2half2(s_div6, s_div6);
    const __half2 h01 = __hmul2(decode_2fp4_to_half2_raw(p4 & 0xFFu), s2);
    const __half2 h23 = __hmul2(decode_2fp4_to_half2_raw(p4 >> 8), s2);
    const uint16_t f01 = static_cast<uint16_t>(
        __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h01), __NV_SATFINITE, __NV_E4M3));
    const uint16_t f23 = static_cast<uint16_t>(
        __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h23), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(f01) | (static_cast<uint32_t>(f23) << 16);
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
// Kernel A: Memory-bound NVFP4 x FP8 Multi-Row GEMV (1 <= M <= 8)
// Each warp (32 lanes) computes 1 output row n across K using 128-bit __ldg loads,
// __half2 vectorized block-16 dot products (max 8 terms * 6 * 448 = 21504 < 65504),
// and FP32 block-scaled accumulation.
// ============================================================================
template <int MAX_M, int WARPS_PER_BLOCK>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32) nvfp4_fp8_gemv_sm89_kernel(
    const uint8_t* __restrict__ A_fp8,        // [M, K]
    const float* __restrict__ A_scale_ptr,    // scalar
    const uint8_t* __restrict__ W_packed,     // [N, K / 2]
    const uint8_t* __restrict__ W_scale,      // [N, K / 16]
    const float* __restrict__ W_gscale_ptr,   // scalar
    __nv_bfloat16* __restrict__ Out,          // [M, N]
    int M,
    int N,
    int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (n >= N) return;

    const int k_packed_stride = K >> 1;
    const int k_scale_stride = K >> 4;
    const uint8_t* W_row = W_packed + static_cast<size_t>(n) * k_packed_stride;
    const uint8_t* S_row = W_scale + static_cast<size_t>(n) * k_scale_stride;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    // Each lane processes 32 K-elements (two block-16 chunks, 16 bytes of W_packed) per step.
    for (int k_base = lane * 32; k_base < K; k_base += 1024) {
        const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(W_row + (k_base >> 1)));
        const uint16_t s_pair = __ldg(reinterpret_cast<const uint16_t*>(S_row + (k_base >> 4)));
        const __half2 s_pair_h2 = fp8x2_e4m3_to_half2(s_pair);
        const float2 s_f2 = __half22float2(s_pair_h2);
        const float scales[2] = {s_f2.x, s_f2.y};
        const uint32_t w_words[4] = {w4.x, w4.y, w4.z, w4.w};

#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            __half2 w_h2[8];
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const uint32_t ww = w_words[blk * 2 + wi];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    w_h2[wi * 4 + b] = decode_2fp4_to_half2_raw((ww >> (b * 8)) & 0xFFu);
                }
            }
            const float sv = scales[blk];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const uint4 a4 = __ldg(reinterpret_cast<const uint4*>(
                        A_fp8 + static_cast<size_t>(m) * K + k_base + blk * 16));
                    const uint32_t a_words[4] = {a4.x, a4.y, a4.z, a4.w};
                    __half2 sum2 = __float2half2_rn(0.0f);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t aw = a_words[i];
                        const __half2 a0 = fp8x2_e4m3_to_half2(static_cast<uint16_t>(aw & 0xFFFFu));
                        const __half2 a1 = fp8x2_e4m3_to_half2(static_cast<uint16_t>(aw >> 16));
                        sum2 = __hfma2(w_h2[i * 2], a0, sum2);
                        sum2 = __hfma2(w_h2[i * 2 + 1], a1, sum2);
                    }
                    const float2 sf2 = __half22float2(sum2);
                    acc[m] = fmaf(sv, sf2.x + sf2.y, acc[m]);
                }
            }
        }
    }

    const float combined_scale = (*A_scale_ptr) * (*W_gscale_ptr);
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            }
            if (lane == 0) {
                Out[static_cast<size_t>(m) * N + n] = __float2bfloat16(v * combined_scale);
            }
        }
    }
}

// ============================================================================
// Kernel B: Compute-bound NVFP4 x FP8 Tensor Core GEMM (M > 8)
// Uses SM89 mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 with
// asynchronous cp.async double buffering and in-register FP4 -> scaled FP8 decode.
// ============================================================================
template <int BM, int BN, int BK, int WARPS_M, int WARPS_N>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32) nvfp4_fp8_gemm_sm89_kernel(
    const uint8_t* __restrict__ A_fp8,        // [M, K]
    const float* __restrict__ A_scale_ptr,    // scalar
    const uint8_t* __restrict__ W_packed,     // [N, K / 2]
    const uint8_t* __restrict__ W_scale,      // [N, K / 16]
    const float* __restrict__ W_gscale_ptr,   // scalar
    __nv_bfloat16* __restrict__ Out,          // [M, N]
    int M,
    int N,
    int K) {
    constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int MI = WM / 16;
    constexpr int NI = WN / 8;
    constexpr int SA_STRIDE = BK + 16;       // 80 bytes (16B aligned)
    constexpr int SW_STRIDE = (BK / 2) + 16; // 48 bytes (16B aligned)
    constexpr int SS_STRIDE = (BK / 16) + 4; // 8 bytes  (4B aligned)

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
        constexpr int A_TOTAL_VEC = BM * (BK / 16);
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
        constexpr int W_TOTAL_VEC = BN * (BK / 32);
#pragma unroll
        for (int idx = tid; idx < W_TOTAL_VEC; idx += NUM_THREADS) {
            const int r = idx >> 1;
            const int c_vec = (idx & 1) << 4;
            const int gn = cta_n + r;
            const int gkp = (k0 >> 1) + c_vec;
            const bool pred = (gn < N && gkp < k_packed_stride);
            const uint8_t* gptr = pred ? (W_packed + static_cast<size_t>(gn) * k_packed_stride + gkp) : W_packed;
            cp_async_cg_16(sW[buf] + r * SW_STRIDE + c_vec, gptr, pred);
        }
#pragma unroll
        for (int r = tid; r < BN; r += NUM_THREADS) {
            const int gn = cta_n + r;
            const int gks = k0 >> 4;
            const bool pred = (gn < N && gks < k_scale_stride);
            const uint8_t* gptr = pred ? (W_scale + static_cast<size_t>(gn) * k_scale_stride + gks) : W_scale;
            cp_async_ca_4(sS[buf] + r * SS_STRIDE, gptr, pred);
        }
    };

    const int num_k_tiles = (K + BK - 1) / BK;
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

        // Two m16n8k32 steps per BK=64 tile (kk = 0, 32)
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int k_byte_off = kk * 32;
            const int wp_off = kk * 16;
            const int ws_off = kk * 2;

            uint32_t a_frag[MI][4];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int m0 = warp_m + mi * 16 + group;
                const int m1 = m0 + 8;
                a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(
                    sA[buf] + m0 * SA_STRIDE + k_byte_off + tid_g * 4);
                a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(
                    sA[buf] + m1 * SA_STRIDE + k_byte_off + tid_g * 4);
                a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(
                    sA[buf] + m0 * SA_STRIDE + k_byte_off + 16 + tid_g * 4);
                a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(
                    sA[buf] + m1 * SA_STRIDE + k_byte_off + 16 + tid_g * 4);
            }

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
                const uint32_t b0 = decode_4fp4_to_fp8x4_scaled(p0, s01.x);
                const uint32_t b1 = decode_4fp4_to_fp8x4_scaled(p1, s01.y);
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]),
                          "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]),
                          "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                          "r"(b0), "r"(b1)
                    );
                }
            }
        }

        __syncthreads();
        if (kt + 2 < num_k_tiles) {
            issue_load_tile(buf, (kt + 2) * BK);
            asm volatile("cp.async.commit_group;\n" ::);
        }
        buf ^= 1;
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
        const dim3 grid((N + WARPS - 1) / WARPS, 1, 1);
        const dim3 block(WARPS * 32, 1, 1);
        if (M == 1) {
            nvfp4_fp8_gemv_sm89_kernel<1, WARPS><<<grid, block, 0, stream>>>(A, As, Wp, Ws, Wgs, O, M, N, K);
        } else if (M == 2) {
            nvfp4_fp8_gemv_sm89_kernel<2, WARPS><<<grid, block, 0, stream>>>(A, As, Wp, Ws, Wgs, O, M, N, K);
        } else {
            nvfp4_fp8_gemv_sm89_kernel<4, WARPS><<<grid, block, 0, stream>>>(A, As, Wp, Ws, Wgs, O, M, N, K);
        }
    } else if (M <= 16) {
        constexpr int BM = 16;
        constexpr int BN = 128;
        constexpr int BK = 64;
        const int num_ctas = ((N + BN - 1) / BN) * ((M + BM - 1) / BM);
        nvfp4_fp8_gemm_sm89_kernel<BM, BN, BK, 1, 4><<<dim3(num_ctas, 1, 1), dim3(4 * 32, 1, 1), 0, stream>>>(
            A, As, Wp, Ws, Wgs, O, M, N, K);
    } else if (M <= 96) {
        if (N <= 2560) {
            constexpr int BM = 64;
            constexpr int BN = 64;
            constexpr int BK = 64;
            const int num_ctas = ((N + BN - 1) / BN) * ((M + BM - 1) / BM);
            nvfp4_fp8_gemm_sm89_kernel<BM, BN, BK, 2, 2><<<dim3(num_ctas, 1, 1), dim3(4 * 32, 1, 1), 0, stream>>>(
                A, As, Wp, Ws, Wgs, O, M, N, K);
        } else {
            constexpr int BM = 64;
            constexpr int BN = 128;
            constexpr int BK = 64;
            const int num_ctas = ((N + BN - 1) / BN) * ((M + BM - 1) / BM);
            nvfp4_fp8_gemm_sm89_kernel<BM, BN, BK, 1, 4><<<dim3(num_ctas, 1, 1), dim3(4 * 32, 1, 1), 0, stream>>>(
                A, As, Wp, Ws, Wgs, O, M, N, K);
        }
    } else {
        constexpr int BM = 128;
        constexpr int BN = 128;
        constexpr int BK = 64;
        const int num_ctas = ((N + BN - 1) / BN) * ((M + BM - 1) / BM);
        nvfp4_fp8_gemm_sm89_kernel<BM, BN, BK, 2, 4><<<dim3(num_ctas, 1, 1), dim3(8 * 32, 1, 1), 0, stream>>>(
            A, As, Wp, Ws, Wgs, O, M, N, K);
    }
    return 0;
}
