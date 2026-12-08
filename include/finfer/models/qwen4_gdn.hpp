#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "finfer/core/types.hpp"
#include "finfer/hal/cuda_backend.hpp"

namespace finfer::qwen4 {

struct GdnDims {
  int hk = 0;       // K heads
  int hv = 0;       // V heads
  int d = 0;        // head dim (multiple of 32)
  int qkv_dim = 0;  // 2*hk*d + hv*d
  int z_dim = 0;    // hv*d
  int h = 0;        // hidden size (in_proj K, out_proj N)
};

// Device buffers for one GDN layer: in_qkv [qkv_dim, h], in_z [z_dim, h],
// in_a/in_b [hv, h], conv_w [qkv_dim, 4], a_log/dt_bias [hv], norm_w [d],
// out_proj [h, z_dim].
struct GdnLayerWeights {
  cuda::CudaBuffer in_qkv, in_z, in_a, in_b, conv_w, a_log, dt_bias, norm_w, out_proj;
};

// One GDN layer over T tokens on `stream`: projections, causal conv+SiLU,
// delta rule, RMSNormGated+sigmoid, out_proj. `state` is [hv, d, d] FP32, slot-local.
Status qwen4_gdn_forward(const GdnLayerWeights& w, const GdnDims& dims,
                         const __nv_bfloat16* x, __nv_bfloat16* out,
                         int T, float* state, cudaStream_t stream);

}  // namespace finfer::qwen4
