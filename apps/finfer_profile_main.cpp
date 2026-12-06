#include <cuda_runtime.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>

#include "finfer/core/json.hpp"
#include "finfer/hal/cuda_backend.hpp"

int main(int argc, char** argv) {
  int gpu = 0;
  std::string out_path;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--gpu" && i + 1 < argc) gpu = std::stoi(argv[++i]);
    else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
  }

  auto ctx_res = finfer::cuda::CudaContext::create(gpu);
  if (!ctx_res.ok()) {
    std::cerr << "CUDA init failed: " << ctx_res.status().message << "\n";
    return 1;
  }
  std::unique_ptr<finfer::cuda::CudaContext> ctx(ctx_res.value());
  const auto& info = ctx->info();

  // 1. Measure empirical sustained BF16 (FP32-acc) GEMM peak (4096^3)
  constexpr int M = 4096, N = 4096, K = 4096;
  auto dA = finfer::cuda::CudaBuffer::alloc_zeroed(static_cast<size_t>(M) * K * 2);
  auto dB = finfer::cuda::CudaBuffer::alloc_zeroed(static_cast<size_t>(N) * K * 2);
  auto dC = finfer::cuda::CudaBuffer::alloc_zeroed(static_cast<size_t>(M) * N * 2);
  if (!dA.ok() || !dB.ok() || !dC.ok()) return 1;
  double gemm_us = ctx->bench_us(
      [&]() { ctx->gemm_bf16_tn(dA.value().ptr, dB.value().ptr, dC.value().ptr, M, N, K); },
      /*iters=*/20, /*warmup=*/10, /*cold_l2=*/false);
  double bf16_tflops = (2.0 * M * N * K) / (gemm_us * 1e6);

  // 2. Measure empirical cold HBM bandwidth (256 MiB D2D copy = 512 MiB traffic)
  constexpr size_t kCopyBytes = 256ull << 20;
  auto dSrc = finfer::cuda::CudaBuffer::alloc_zeroed(kCopyBytes);
  auto dDst = finfer::cuda::CudaBuffer::alloc_zeroed(kCopyBytes);
  if (!dSrc.ok() || !dDst.ok()) return 1;
  auto cs = static_cast<cudaStream_t>(ctx->stream());
  double bw_us = ctx->bench_us(
      [&]() { cudaMemcpyAsync(dDst.value().ptr, dSrc.value().ptr, kCopyBytes, cudaMemcpyDeviceToDevice, cs); },
      /*iters=*/20, /*warmup=*/5, /*cold_l2=*/true);
  double hbm_gbps = (2.0 * static_cast<double>(kCopyBytes)) / (bw_us * 1e3);

  // 3. Measure CUDA graph replay overhead (tiny 1-op graph)
  finfer::cuda::CudaGraphExec tiny_g;
  tiny_g.capture(ctx->stream(), [&]() {
    cudaMemsetAsync(dC.value().ptr, 0, 256, cs);
  });
  double graph_us = ctx->bench_us([&]() { tiny_g.replay(ctx->stream()); }, 40, 10, false);

  finfer::JsonValue::Object root;
  root["name"] = info.name + " (sm_" + std::to_string(info.major) + std::to_string(info.minor) + " finfer-profile)";
  root["vram_gb"] = static_cast<double>(info.total_vram_bytes) / static_cast<double>(1ull << 30);
  root["comm_reserve_gb"] = 0.5;
  root["peak_bf16_tflops"] = bf16_tflops;
  root["peak_fp8_tflops"] = bf16_tflops * 4.0;
  root["hbm_bw_gbps"] = hbm_gbps;
  root["link_bw_gbps"] = 16.0;
  root["link_alpha_us"] = 15.0;
  root["eager_launch_us"] = 6.36;
  root["graph_launch_us"] = graph_us;
  root["graph_op_launch_us"] = 2.0;
  root["compute_eff"] = 1.0;
  root["bw_eff"] = 1.0;
  root["calibrated_tables"] = finfer::JsonValue::Object{};

  std::string dumped = finfer::dump_json(finfer::JsonValue(std::move(root)), 2);
  if (!out_path.empty()) {
    std::ofstream ofs(out_path);
    ofs << dumped << "\n";
  }
  std::cout << std::fixed << std::setprecision(2)
            << "device    " << info.name << " · sm_" << info.major << info.minor
            << " · " << info.sm_count << " SMs · L2 " << (info.l2_cache_bytes >> 20) << " MiB\n"
            << "bf16      " << bf16_tflops << " TFLOPS (" << gemm_us << " us @ 4096^3)\n"
            << "hbm_bw    " << hbm_gbps << " GB/s (" << bw_us << " us @ 256 MiB D2D)\n"
            << "graph     " << graph_us << " us replay overhead\n";
  if (!out_path.empty()) std::cout << "out       " << out_path << "\n";
  return 0;
}
