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
#include "finfer/models/qwen4_gdn.hpp"

using bf16 = __nv_bfloat16;
using finfer::cuda::CudaBuffer;
using finfer::qwen4::GdnDims;
using finfer::qwen4::GdnLayerWeights;
using finfer::qwen4::Qwen4Checkpoint;

namespace {

constexpr int kH = 2048;
constexpr int kQkv = 8192;
constexpr int kZ = 4096;
constexpr int kHk = 16;
constexpr int kHv = 32;
constexpr int kD = 128;

__host__ __device__ __forceinline__ float b2f(bf16 v) { return __bfloat162float(v); }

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
  GdnLayerWeights w;
  w.in_qkv = load_tensor(ckpt, p + "in_proj_qkv.weight");
  w.in_z = load_tensor(ckpt, p + "in_proj_z.weight");
  w.in_a = load_tensor(ckpt, p + "in_proj_a.weight");
  w.in_b = load_tensor(ckpt, p + "in_proj_b.weight");
  w.out_proj = load_tensor(ckpt, p + "out_proj.weight");
  w.conv_w = load_tensor(ckpt, p + "conv1d.weight");
  w.a_log = load_tensor(ckpt, p + "A_log");
  w.dt_bias = load_tensor(ckpt, p + "dt_bias");
  w.norm_w = load_tensor(ckpt, p + "norm.weight");

  auto x_host = read_file(ref_dir + "/x.bin");
  auto y_ref_host = read_file(ref_dir + "/y.bin");
  FINFER_CHECK(x_host.size() == static_cast<size_t>(T) * kH * 2);
  FINFER_CHECK(y_ref_host.size() == static_cast<size_t>(T) * kH * 2);

  auto x = CudaBuffer::alloc(x_host.size());
  auto state = CudaBuffer::alloc_zeroed(static_cast<size_t>(kHv) * kD * kD * sizeof(float));
  auto y = CudaBuffer::alloc(static_cast<size_t>(T) * kH * 2);
  FINFER_CHECK(x.ok() && state.ok() && y.ok());
  FINFER_CHECK(x.value().copy_from_host(x_host.data(), x_host.size()).ok());

  const GdnDims dims{kHk, kHv, kD, kQkv, kZ, kH};
  FINFER_CHECK(finfer::qwen4::qwen4_gdn_forward(
                   w, dims, static_cast<const bf16*>(x.value().ptr),
                   static_cast<bf16*>(y.value().ptr), T, static_cast<float*>(state.value().ptr), cs)
                   .ok());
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

// A forgotten GdnDims::h must fail loudly instead of returning Ok with `out` untouched.
FINFER_TEST(qwen4_gdn_rejects_zero_hidden) {
  GdnLayerWeights w;
  const GdnDims dims{kHk, kHv, kD, kQkv, kZ};  // h omitted -> 0
  const auto st = finfer::qwen4::qwen4_gdn_forward(w, dims, nullptr, nullptr, 1, nullptr, nullptr);
  FINFER_CHECK(!st.ok());
  FINFER_CHECK(st.code == finfer::ErrorCode::InvalidArg);
}
