#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace finfer_kda {

constexpr int kGdnChunk = 64;
constexpr int kGdnHeadDim = 128;

// Symmetric workspace query (returns minimum bytes needed for given T, H, D)
size_t gdn_baseline_workspace_bytes(int T, int H, int D);
size_t gdn_solution_workspace_bytes(int T, int H, int D);

// Symmetric entrypoints:
//   qkv:     [T, 3 * H * D] BF16 (row-major per token: [Q(H*D), K(H*D), V(H*D)])
//   ab_in:   [T, 2 * H] BF16 (row-major per token: [a(H), b(H)])
//   A_log:   [H] FP32
//   dt_bias: [H] BF16
//   S_state: [H, D, D] FP32 (in-place updated recurrent state)
//   O_out:   [T, H, D] BF16 (output)
void gdn_baseline_run(const __nv_bfloat16* qkv, const __nv_bfloat16* ab_in,
                      const float* A_log, const __nv_bfloat16* dt_bias,
                      float* S_state, __nv_bfloat16* O_out,
                      int T, int H, int D,
                      void* workspace, size_t workspace_bytes,
                      cublasHandle_t cublas, cudaStream_t stream);

void gdn_solution_run(const __nv_bfloat16* qkv, const __nv_bfloat16* ab_in,
                      const float* A_log, const __nv_bfloat16* dt_bias,
                      float* S_state, __nv_bfloat16* O_out,
                      int T, int H, int D,
                      void* workspace, size_t workspace_bytes,
                      cublasHandle_t cublas, cudaStream_t stream);

}  // namespace finfer_kda
