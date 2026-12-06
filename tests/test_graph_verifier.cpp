#include <memory>

#include "test_util.hpp"
#include "finfer/graph/model_graph.hpp"

FINFER_TEST(graph_verifier_catches_dtype_mismatch_and_when_gap) {
  // 1. Dtype mismatch caught statically (Review Focus #4)
  {
    finfer::ModelGraphBuilder b("bad_dtype", {});
    auto x = b.add_buffer("x", finfer::DType::BF16, finfer::BufferKind::Input, 1024);
    auto y = b.add_buffer("y", finfer::DType::FP8E4M3, finfer::BufferKind::Output, 1024);
    b.add_program("decode", true, 128, 128);
    finfer::OpNode op;
    op.name = "bad_op";
    op.reads = {{x, finfer::DType::FP8E4M3}};  // mismatch vs BF16
    op.writes = {{y, finfer::DType::FP8E4M3}};
    op.variants = {{finfer::WhenPredicate{}, std::make_shared<finfer::StubKernelImpl>("k")}};
    b.add_op("decode", std::move(op));
    auto res = finfer::GraphVerifier::verify(b.build());
    FINFER_CHECK(!res.ok());
    FINFER_CHECK_EQ(res.status().code, finfer::ErrorCode::VerifyFailed);
  }

  // 2. WhenPredicate gap [17..32] caught statically (Review Focus #4)
  {
    finfer::ModelGraphBuilder b("bad_when", {});
    auto x = b.add_buffer("x", finfer::DType::BF16, finfer::BufferKind::Input, 1024);
    b.add_program("decode", true, 128, 128);
    finfer::OpNode op;
    op.name = "gemm_gapped";
    op.reads = {{x, finfer::DType::BF16}};
    op.variants = {
        {{"tokens", 1, 16}, std::make_shared<finfer::StubKernelImpl>("k_small")},
        {{"tokens", 33, 128}, std::make_shared<finfer::StubKernelImpl>("k_big")},
    };
    b.add_op("decode", std::move(op));
    auto res = finfer::GraphVerifier::verify(b.build());
    FINFER_CHECK(!res.ok());
    FINFER_CHECK_EQ(res.status().code, finfer::ErrorCode::VerifyFailed);
  }

  // 3. Non-graph-safe op in middle partitions graph program into 3 segments: Graph, Eager, Graph
  {
    finfer::ModelGraphBuilder b("segmented", {});
    auto x = b.add_buffer("x", finfer::DType::BF16, finfer::BufferKind::Input, 1024);
    b.add_program("decode", /*graph_enabled=*/true, 128, 128);
    auto make_op = [&](const char* name, bool safe) {
      finfer::OpNode op;
      op.name = name;
      op.reads = {{x, finfer::DType::BF16}};
      op.variants = {{finfer::WhenPredicate{}, std::make_shared<finfer::StubKernelImpl>(name, safe)}};
      return op;
    };
    b.add_op("decode", make_op("op0_safe", true));
    b.add_op("decode", make_op("op1_eager_moe", false));
    b.add_op("decode", make_op("op2_safe", true));
    auto res = finfer::GraphVerifier::verify(b.build());
    FINFER_CHECK(res.ok());
    const auto& segs = res.value().segments.at("decode");
    FINFER_CHECK_EQ(segs.size(), 3u);
    FINFER_CHECK_EQ(segs[0].graph_captured, true);
    FINFER_CHECK_EQ(segs[1].graph_captured, false);
    FINFER_CHECK_EQ(segs[2].graph_captured, true);
  }
}

FINFER_TEST(graph_verifier_workspace_aliasing_respects_liveness) {
  finfer::ModelGraphBuilder b("alias_test", {});
  auto ws_a = b.add_buffer("ws_a", finfer::DType::BF16, finfer::BufferKind::Workspace, 1024);  // 2048 B
  auto ws_b = b.add_buffer("ws_b", finfer::DType::BF16, finfer::BufferKind::Workspace, 1024);  // 2048 B
  auto ws_c = b.add_buffer("ws_c", finfer::DType::BF16, finfer::BufferKind::Workspace, 1024);  // 2048 B
  b.add_program("decode", true, 64, 64);

  auto add_simple = [&](const char* name, std::vector<uint32_t> r, std::vector<uint32_t> w) {
    finfer::OpNode op;
    op.name = name;
    for (uint32_t id : r) op.reads.push_back({id, finfer::DType::BF16});
    for (uint32_t id : w) op.writes.push_back({id, finfer::DType::BF16});
    op.variants = {{finfer::WhenPredicate{}, std::make_shared<finfer::StubKernelImpl>(name)}};
    b.add_op("decode", std::move(op));
  };
  add_simple("op0", {}, {ws_a, ws_b});       // ws_a live [0..1], ws_b live [0..2]
  add_simple("op1", {ws_a}, {});
  add_simple("op2", {ws_b}, {ws_c});         // ws_c live [2..3] -> can alias ws_a!
  add_simple("op3", {ws_c}, {});

  auto res = finfer::GraphVerifier::verify(b.build());
  FINFER_CHECK(res.ok());
  FINFER_CHECK_EQ(res.value().workspace_offsets.at(ws_a), res.value().workspace_offsets.at(ws_c));
  FINFER_CHECK(res.value().workspace_offsets.at(ws_a) != res.value().workspace_offsets.at(ws_b));
  FINFER_CHECK_EQ(res.value().peak_workspace_bytes, 4096u);  // 2 * 2048 instead of 3 * 2048
}
