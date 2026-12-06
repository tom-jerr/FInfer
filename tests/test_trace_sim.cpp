#include <memory>

#include "test_util.hpp"
#include "finfer/sim/trace_driver.hpp"

namespace {

finfer::VerifiedPlan build_small_verified_plan(finfer::ParallelConfig topo) {
  finfer::ModelGraphBuilder b("small_sim_model", topo);
  b.add_state(finfer::StateDesc::paged("kv", 2048, 16));
  b.add_state(finfer::StateDesc::per_seq_slot("gdn", 65536));
  auto x = b.add_buffer("x", finfer::DType::BF16, finfer::BufferKind::Input, 4096);
  b.add_program("prefill", false, 2048, 64);
  b.add_program("decode", true, 64, 64);

  auto add_op = [&](const char* prog, const char* name, finfer::OpKind kind, double flops_tok,
                    uint64_t w_bytes, uint32_t comm_g = 1, uint64_t comm_b = 0) {
    finfer::OpNode op;
    op.name = name;
    op.kind = kind;
    op.reads = {{x, finfer::DType::BF16}};
    op.cost.flops_per_token = flops_tok;
    op.cost.weight_bytes = w_bytes;
    op.cost.comm_group_size = comm_g;
    op.cost.comm_bytes_per_token = comm_b;
    op.variants = {{finfer::WhenPredicate{}, std::make_shared<finfer::StubKernelImpl>(name)}};
    b.add_op(prog, std::move(op));
  };
  add_op("prefill", "prefill_gemm", finfer::OpKind::Gemm, 4e9, 200ull << 20);
  add_op("decode", "decode_gemm", finfer::OpKind::Gemm, 4e9, 200ull << 20);
  if (topo.moe_ep > 1) {
    add_op("prefill", "moe_a2a", finfer::OpKind::MoEAllToAll, 0, 0, topo.moe_ep, 8192);
    add_op("decode", "moe_a2a", finfer::OpKind::MoEAllToAll, 0, 0, topo.moe_ep, 8192);
  }
  return finfer::GraphVerifier::verify(b.build()).value();
}

}  // namespace

FINFER_TEST(trace_driver_deterministic_replay_and_prefix_hit_gain) {
  const std::string jsonl =
      R"({"id":1,"arrival_us":0,"session_id":10,"prompt_tokens":128,"output_tokens":4,"history_boundary_tokens":96,"block_hashes":[1,2,3,4,5,6,7,8]}
{"id":2,"arrival_us":50000,"session_id":10,"prompt_tokens":160,"output_tokens":4,"history_boundary_tokens":128,"block_hashes":[1,2,3,4,5,6,9,10,11,12]}
)";
  auto trace = finfer::TraceDriver::parse_jsonl(jsonl);
  FINFER_CHECK(trace.ok());

  auto run_once = [&]() {
    finfer::ParallelConfig topo{};
    auto vp = build_small_verified_plan(topo);
    finfer::SimBackend backend(vp, finfer::CostModel(finfer::HwProfile::from_analytical_spec({})));
    std::vector<std::unique_ptr<finfer::IStatePool>> pools;
    std::vector<std::unique_ptr<finfer::IPrefixCache>> caches;
    pools.push_back(std::make_unique<finfer::FixedArenaStatePool>(
        finfer::PoolBudget{.total_pages = 128, .total_slots = 16, .page_tokens = 16, .has_slots = true}));
    caches.push_back(std::make_unique<finfer::RadixPrefixCache>(16));
    finfer::SchedulerPolicy pol{.max_seqs_per_dp_rank = 16, .prefill_chunk_tokens = 256, .has_recurrent_state = true};
    finfer::LockstepScheduler sched(topo, pol, std::move(pools), std::move(caches));
    auto rep = finfer::TraceDriver::run(sched, backend, trace.value());
    FINFER_CHECK(rep.ok());
    return rep.value();
  };

  auto r1 = run_once();
  auto r2 = run_once();
  FINFER_CHECK_EQ(r1.completed_requests, 2u);
  FINFER_CHECK_EQ(r1.total_steps, r2.total_steps);
  FINFER_CHECK_EQ(r1.total_wall_ms, r2.total_wall_ms);
  FINFER_CHECK_EQ(r1.ttft_p50_ms, r2.ttft_p50_ms);
  FINFER_CHECK(r1.prefix_hit_rate > 0.3);  // 96 / (128 + 160) = 0.333
  FINFER_CHECK(r1.request_ttft_ms.at(2) < r1.request_ttft_ms.at(1));

  auto toml = finfer::export_workload_toml(r1.workload_buckets, 16);
  FINFER_CHECK(toml.find("[[sweep]]") != std::string::npos);
  uint64_t total_w = 0;
  for (const auto& b : r1.workload_buckets) total_w += b.weight;
  FINFER_CHECK_EQ(total_w, r1.total_steps);
}

FINFER_TEST(sim_backend_dp_attn_ep_straggler_barrier) {
  // Pinning Review Focus #3: Rank 0 processes 512 tokens while Rank 1 runs 1-token dummy pad
  finfer::ParallelConfig topo{.world_size = 2, .attn_tp = 1, .attn_dp = 2, .dcp = 1, .moe_ep = 2, .moe_tp = 1};
  auto vp = build_small_verified_plan(topo);
  finfer::SimBackend backend(vp, finfer::CostModel(finfer::HwProfile::from_analytical_spec({})));

  finfer::StepPlan step;
  step.step_id = 1;
  step.mode = finfer::BatchMode::ChunkedPrefill;
  step.program_id = "prefill";
  step.rank_orders = {
      {.rank = 0, .program_id = "prefill", .mode = finfer::BatchMode::ChunkedPrefill,
       .active_seqs = 1, .active_rows = 512, .padded_rows = 512, .max_ctx_len = 512, .kv_tokens_sum = 512},
      {.rank = 1, .program_id = "prefill", .mode = finfer::BatchMode::ChunkedPrefill,
       .active_seqs = 0, .active_rows = 0, .padded_rows = 1, .max_ctx_len = 1, .kv_tokens_sum = 1},
  };
  auto res = backend.execute_step(step);
  FINFER_CHECK(res.ok());
  FINFER_CHECK(backend.last_rank_us()[0] > backend.last_rank_us()[1]);
  FINFER_CHECK_NEAR(backend.last_step_us(), backend.last_rank_us()[0], 1e-9);
  FINFER_CHECK_NEAR(res.value()[1].elapsed_us, backend.last_rank_us()[0], 1e-9);
}
