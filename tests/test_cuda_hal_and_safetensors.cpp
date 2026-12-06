#include <memory>
#include <vector>

#include "test_util.hpp"
#include "finfer/hal/cuda_backend.hpp"
#include "finfer/hal/vendor_stubs.hpp"
#include "finfer/runtime/safetensors.hpp"

FINFER_TEST(vendor_hal_stubs_enforce_contract) {
  finfer::RocmBackendStub rocm;
  finfer::AscendBackendStub ascend;
  FINFER_CHECK_EQ(rocm.name(), "rocm-stub");
  FINFER_CHECK_EQ(ascend.name(), "ascend-cann-stub");
  FINFER_CHECK_EQ(rocm.execute_step({}).status().code, finfer::ErrorCode::NotSupported);
  FINFER_CHECK_EQ(ascend.execute_step({}).status().code, finfer::ErrorCode::NotSupported);
}

FINFER_TEST(safetensors_reads_real_qwen35_08b_and_cuda_gemm_graph_runs) {
  auto sf = finfer::SafetensorsFile::open(
      "/home/lzy/models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors");
  FINFER_CHECK(sf.ok());
  const auto* emb = sf.value().info("model.language_model.embed_tokens.weight");
  FINFER_CHECK(emb != nullptr);
  FINFER_CHECK_EQ(emb->shape.size(), 2u);
  FINFER_CHECK_EQ(emb->shape[0], 248320u);
  FINFER_CHECK_EQ(emb->shape[1], 1024u);
  FINFER_CHECK_EQ(emb->byte_size, 248320ull * 1024ull * 2ull);

  auto ctx_res = finfer::cuda::CudaContext::create(0);
  FINFER_CHECK(ctx_res.ok());
  std::unique_ptr<finfer::cuda::CudaContext> ctx(ctx_res.value());
  FINFER_CHECK(ctx->info().sm_count > 0);

  // Load real layer-0 gate_proj [3584, 1024] BF16 to GPU and run CUDA Graph GEMM!
  const auto* w_info = sf.value().info("model.language_model.layers.0.mlp.gate_proj.weight");
  FINFER_CHECK(w_info != nullptr);
  auto d_w = finfer::cuda::CudaBuffer::alloc(w_info->byte_size);
  auto d_x = finfer::cuda::CudaBuffer::alloc_zeroed(16 * 1024 * 2);
  auto d_y = finfer::cuda::CudaBuffer::alloc_zeroed(16 * 3584 * 2);
  FINFER_CHECK(d_w.ok() && d_x.ok() && d_y.ok());
  FINFER_CHECK(d_w.value().copy_from_host(
      sf.value().data_ptr("model.language_model.layers.0.mlp.gate_proj.weight"), w_info->byte_size).ok());

  finfer::cuda::CudaGraphExec graph;
  FINFER_CHECK(graph.capture(ctx->stream(), [&]() {
    ctx->gemm_bf16_tn(d_x.value().ptr, d_w.value().ptr, d_y.value().ptr, 16, 3584, 1024);
  }).ok());
  FINFER_CHECK(graph.replay(ctx->stream()).ok());
  FINFER_CHECK(ctx->synchronize().ok());
}
