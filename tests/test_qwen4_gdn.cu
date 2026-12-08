#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "test_util.hpp"
#include "finfer/hal/cuda_backend.hpp"
#include "finfer/models/qwen4_checkpoint.hpp"

using bf16 = __nv_bfloat16;
using finfer::cuda::CudaBuffer;
using finfer::qwen4::Qwen4Checkpoint;

namespace {

constexpr int kH = 2048;
constexpr int kQkv = 8192;
constexpr int kZ = 4096;
constexpr int kHk = 16;
constexpr int kHv = 32;
constexpr int kD = 128;
constexpr int kConvW = 4;

__host__ __device__ __forceinline__ float b2f(bf16 v) { return __bfloat162float(v); }
__host__ __device__ __forceinline__ bf16 f2b(float v) { return __float2bfloat16(v); }

__global__ void k_conv1d_silu(const bf16* x, const bf16* w, bf16* y, int T) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(T) * kQkv) return;
  const int t = static_cast<int>(i / kQkv);
  const int c = static_cast<int>(i % kQkv);
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < kConvW; ++k) {
    const int tt = t - (kConvW - 1 - k);
    if (tt >= 0) acc += b2f(x[static_cast<size_t>(tt) * kQkv + c]) * b2f(w[c * kConvW + k]);
  }
  y[i] = f2b(acc / (1.0f + __expf(-acc)));
}

// One warp per (V head, 32-column tile); S stays in 16 KiB SMEM for all T.
__global__ void k_gdn_recurrent(const bf16* conv, const bf16* a_in, const bf16* b_in,
                                const bf16* A_log, const bf16* dt_bias, float* state, float* out,
                                int T) {
  const int blk = blockIdx.x;
  const int tile = blk & 3;
  const int h = blk >> 2;  // V head 0..31
  const int lane = threadIdx.x;
  const int vg = tile * 32 + lane;
  const int hk = h >> 1;  // V head -> K head (repeat 2)
  float* S = state + static_cast<size_t>(h) * kD * kD;

  __shared__ float s_tile[kD][32];
  __shared__ float sq[kD];
  __shared__ float sk[kD];

#pragma unroll 4
  for (int k = 0; k < kD; ++k) s_tile[k][lane] = S[k * kD + vg];

  const float inv_sqrt_d = rsqrtf(static_cast<float>(kD));
  const float neg_exp_a = -__expf(b2f(A_log[h]));
  const float dtb = b2f(dt_bias[h]);

  for (int t = 0; t < T; ++t) {
    const bf16* row = conv + static_cast<size_t>(t) * kQkv;
    float q4[4], k4[4];
    float q2 = 0.0f, k2 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = i * 32 + lane;
      q4[i] = b2f(row[hk * kD + idx]);
      k4[i] = b2f(row[kHk * kD + hk * kD + idx]);
      q2 += q4[i] * q4[i];
      k2 += k4[i] * k4[i];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      q2 += __shfl_xor_sync(0xffffffff, q2, off);
      k2 += __shfl_xor_sync(0xffffffff, k2, off);
    }
    const float q_scale = rsqrtf(q2 + 1e-6f) * inv_sqrt_d;
    const float k_scale = rsqrtf(k2 + 1e-6f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = i * 32 + lane;
      sq[idx] = q4[i] * q_scale;
      sk[idx] = k4[i] * k_scale;
    }
    __syncwarp();

    const float a = b2f(a_in[static_cast<size_t>(t) * kHv + h]);
    const float bv = b2f(b_in[static_cast<size_t>(t) * kHv + h]);
    const float x = a + dtb;
    const float sp = (x > 20.0f) ? x : log1pf(__expf(x));
    const float dec = __expf(neg_exp_a * sp);
    const float bet = 1.0f / (1.0f + __expf(-bv));
    const float vv = b2f(row[2 * kHk * kD + h * kD + vg]);

    float kv_mem = 0.0f;
#pragma unroll 4
    for (int k = 0; k < kD; ++k) kv_mem += s_tile[k][lane] * sk[k];
    const float delta = (vv - kv_mem * dec) * bet;

    float o_val = 0.0f;
#pragma unroll 4
    for (int k = 0; k < kD; ++k) {
      const float s_new = s_tile[k][lane] * dec + sk[k] * delta;
      s_tile[k][lane] = s_new;
      o_val += s_new * sq[k];
    }
    out[static_cast<size_t>(t) * kZ + h * kD + vg] = o_val;
  }

#pragma unroll 4
  for (int k = 0; k < kD; ++k) S[k * kD + vg] = s_tile[k][lane];
}

__global__ void k_rmsnorm_gate(const float* o, const bf16* z, const bf16* w, bf16* out, int T) {
  const int idx = blockIdx.x;  // t * 32 + head
  const int t = idx / kHv;
  const int h = idx % kHv;
  const int lane = threadIdx.x;

  float v[4];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = o[static_cast<size_t>(t) * kZ + h * kD + lane + i * 32];
    ss += v[i] * v[i];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
  const float rms = rsqrtf(ss / static_cast<float>(kD) + 1e-6f);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane + i * 32;
    const size_t off = static_cast<size_t>(t) * kZ + h * kD + d;
    const float gate = 1.0f / (1.0f + __expf(-b2f(z[off])));
    out[off] = f2b(v[i] * rms * b2f(w[d]) * gate);
  }
}

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return {};
  ifs.seekg(0, std::ios::end);
  const auto n = static_cast<size_t>(ifs.tellg());
  ifs.seekg(0);
  std::vector<uint8_t> buf(n);
  ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n));
  return buf;
}

CudaBuffer load_tensor(const Qwen4Checkpoint& c, const std::string& name) {
  const auto* ti = c.info(name);
  FINFER_CHECK(ti != nullptr);
  auto buf = CudaBuffer::alloc(ti->byte_size);
  FINFER_CHECK(buf.ok());
  FINFER_CHECK(buf.value().copy_from_host(c.data(name), ti->byte_size).ok());
  return std::move(buf.value());
}

void run_case(const Qwen4Checkpoint& ckpt, const std::string& ref_dir, int T, float& y_max) {
  auto ctx_res = finfer::cuda::CudaContext::create(0);
  FINFER_CHECK(ctx_res.ok());
  auto& ctx = *ctx_res.value();
  const auto cs = static_cast<cudaStream_t>(ctx.stream());

  const std::string p = "model.language_model.layers.0.linear_attn.";
  auto w_qkv = load_tensor(ckpt, p + "in_proj_qkv.weight");
  auto w_z = load_tensor(ckpt, p + "in_proj_z.weight");
  auto w_a = load_tensor(ckpt, p + "in_proj_a.weight");
  auto w_b = load_tensor(ckpt, p + "in_proj_b.weight");
  auto w_out = load_tensor(ckpt, p + "out_proj.weight");
  auto w_conv = load_tensor(ckpt, p + "conv1d.weight");
  auto A_log = load_tensor(ckpt, p + "A_log");
  auto dt_bias = load_tensor(ckpt, p + "dt_bias");
  auto norm_w = load_tensor(ckpt, p + "norm.weight");

  auto x_host = read_file(ref_dir + "/x.bin");
  auto y_ref_host = read_file(ref_dir + "/y.bin");
  auto qkv_ref_host = read_file(ref_dir + "/qkv_proj.bin");
  auto conv_ref_host = read_file(ref_dir + "/conv.bin");
  auto o_ref_host = read_file(ref_dir + "/o_gated.bin");
  FINFER_CHECK(x_host.size() == static_cast<size_t>(T) * kH * 2);
  FINFER_CHECK(y_ref_host.size() == static_cast<size_t>(T) * kH * 2);

  auto x = CudaBuffer::alloc(x_host.size());
  auto qkv = CudaBuffer::alloc(static_cast<size_t>(T) * kQkv * 2);
  auto z = CudaBuffer::alloc(static_cast<size_t>(T) * kZ * 2);
  auto a = CudaBuffer::alloc(static_cast<size_t>(T) * kHv * 2);
  auto b = CudaBuffer::alloc(static_cast<size_t>(T) * kHv * 2);
  auto conv = CudaBuffer::alloc(static_cast<size_t>(T) * kQkv * 2);
  auto state = CudaBuffer::alloc_zeroed(static_cast<size_t>(kHv) * kD * kD * sizeof(float));
  auto o_f32 = CudaBuffer::alloc(static_cast<size_t>(T) * kZ * sizeof(float));
  auto o_gated = CudaBuffer::alloc(static_cast<size_t>(T) * kZ * 2);
  auto y = CudaBuffer::alloc(static_cast<size_t>(T) * kH * 2);
  FINFER_CHECK(x.ok() && qkv.ok() && z.ok() && a.ok() && b.ok() && conv.ok() && state.ok() &&
               o_f32.ok() && o_gated.ok() && y.ok());
  FINFER_CHECK(x.value().copy_from_host(x_host.data(), x_host.size()).ok());

  auto gemm = [&](const CudaBuffer& A, const CudaBuffer& B, CudaBuffer& C, int M, int N, int K) {
    FINFER_CHECK(ctx.gemm_bf16_tn(A.ptr, B.ptr, C.ptr, M, N, K).ok());
  };
  gemm(x.value(), w_qkv, qkv.value(), T, kQkv, kH);
  gemm(x.value(), w_z, z.value(), T, kZ, kH);
  gemm(x.value(), w_a, a.value(), T, kHv, kH);
  gemm(x.value(), w_b, b.value(), T, kHv, kH);

  const int conv_threads = 256;
  const int conv_blocks =
      static_cast<int>((static_cast<size_t>(T) * kQkv + conv_threads - 1) / conv_threads);
  k_conv1d_silu<<<conv_blocks, conv_threads, 0, cs>>>(
      static_cast<const bf16*>(qkv.value().ptr), static_cast<const bf16*>(w_conv.ptr),
      static_cast<bf16*>(conv.value().ptr), T);
  k_gdn_recurrent<<<kHv * 4, 32, 0, cs>>>(
      static_cast<const bf16*>(conv.value().ptr), static_cast<const bf16*>(a.value().ptr),
      static_cast<const bf16*>(b.value().ptr), static_cast<const bf16*>(A_log.ptr),
      static_cast<const bf16*>(dt_bias.ptr), static_cast<float*>(state.value().ptr),
      static_cast<float*>(o_f32.value().ptr), T);
  k_rmsnorm_gate<<<T * kHv, 32, 0, cs>>>(
      static_cast<const float*>(o_f32.value().ptr), static_cast<const bf16*>(z.value().ptr),
      static_cast<const bf16*>(norm_w.ptr), static_cast<bf16*>(o_gated.value().ptr), T);
  gemm(o_gated.value(), w_out, y.value(), T, kH, kZ);
  FINFER_CHECK(ctx.synchronize().ok());

  auto cmp = [&](const CudaBuffer& dev, const std::vector<uint8_t>& ref, const char* name,
                 float& max_diff) {
    std::vector<uint8_t> got(ref.size());
    FINFER_CHECK(dev.copy_to_host(got.data(), got.size()).ok());
    const bf16* ga = reinterpret_cast<const bf16*>(got.data());
    const bf16* ra = reinterpret_cast<const bf16*>(ref.data());
    max_diff = 0.0f;
    for (size_t i = 0; i < ref.size() / 2; ++i) {
      max_diff = std::max(max_diff, std::fabs(b2f(ga[i]) - b2f(ra[i])));
    }
    std::printf("  T=%d %-12s max_abs=%.5f\n", T, name, max_diff);
  };

  float qkv_max = 0.0f, conv_max = 0.0f, o_max = 0.0f;
  cmp(qkv.value(), qkv_ref_host, "qkv_proj", qkv_max);
  cmp(conv.value(), conv_ref_host, "conv", conv_max);
  cmp(o_gated.value(), o_ref_host, "o_gated", o_max);
  cmp(y.value(), y_ref_host, "y", y_max);
}

}  // namespace

FINFER_TEST(qwen4_gdn_layer0_matches_pytorch_reference) {
  const std::string ref_root = FINFER_QWEN4_GDN_REF_DIR;
  auto ckpt = Qwen4Checkpoint::open(FINFER_QWEN4_MODEL_DIR);
  FINFER_CHECK(ckpt.ok());
  auto& c = ckpt.value();
  auto valid = c.validate();
  if (!valid.ok()) std::fprintf(stderr, "%s\n", valid.message.c_str());
  FINFER_CHECK(valid.ok());

  float y1 = 0.0f, y512 = 0.0f;
  run_case(c, ref_root + "/t1", 1, y1);
  run_case(c, ref_root + "/t512", 512, y512);
  FINFER_CHECK(y1 < 2e-2f);
  FINFER_CHECK(y512 < 2e-2f);
}
