from __future__ import annotations

from pathlib import Path
import sys

_PYTHON_ROOT = str(Path(__file__).resolve().parents[1] / "python")
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

import pytest
import torch

from finfer.adapters import (
    FlashInferAttention,
    KVStoreAdapter,
    SamplerAdapter,
    TorchLinearAdapter,
    TorchRefAttention,
)
from finfer.builder import EngineBuilder
from finfer.models.qwen3 import Qwen3
from finfer.parallel import (
    AttentionDP,
    SingleGPU,
    TensorParallel,
    validate_sync_rule,
)
from finfer.specs import (
    CollectiveKind,
    CollectivePhase,
    CollectiveSchedule,
    IdlePolicy,
    ModelConfig,
    PrefixReusePolicy,
    RollbackPolicy,
    StateKind,
    SyncRule,
)

_MODEL_DIR = "/home/lzy/models/Qwen3-0.6B"


def test_tensor_parallel_weight_sharding_and_wrapping() -> None:
    tp = TensorParallel(tp=4, rank=1)
    assert tp.mesh.world_size == 4
    assert tp.mesh.tp_size == 4
    assert tp.mesh.dp_size == 1

    # qkv_proj / q_proj / k_proj / v_proj / gate_proj / up_proj -> column-shard (dim 0)
    qkv = torch.arange(3072 * 1024, dtype=torch.bfloat16).reshape(3072, 1024)
    qkv_shard = tp.shard_weight("model.layers.0.self_attn.qkv_proj.weight", qkv)
    assert qkv_shard.shape == (3072 // 4, 1024)
    assert torch.equal(qkv_shard, qkv.chunk(4, dim=0)[1])

    q_w = torch.randn(2048, 1024, dtype=torch.bfloat16)
    assert tp.shard_weight("model.layers.0.self_attn.q_proj.weight", q_w).shape == (512, 1024)

    k_w = torch.randn(1024, 1024, dtype=torch.bfloat16)
    assert tp.shard_weight("model.layers.0.self_attn.k_proj.weight", k_w).shape == (256, 1024)

    # o_proj / down_proj -> row-shard (dim 1)
    o_w = torch.arange(1024 * 2048, dtype=torch.bfloat16).reshape(1024, 2048)
    o_shard = tp.shard_weight("model.layers.0.self_attn.o_proj.weight", o_w)
    assert o_shard.shape == (1024, 2048 // 4)
    assert torch.equal(o_shard, o_w.chunk(4, dim=1)[1])

    down_w = torch.randn(1024, 3072, dtype=torch.bfloat16)
    assert tp.shard_weight("model.layers.0.mlp.down_proj.weight", down_w).shape == (1024, 768)

    # Per-head norms & layer norms remain replicated
    q_norm = torch.randn(128, dtype=torch.bfloat16)
    assert tp.shard_weight("model.layers.0.self_attn.q_norm.weight", q_norm).shape == (128,)

    # wrap_linear inserts AllReduce only on row-parallel layers
    col_layer = tp.wrap_linear("qkv_proj", TorchLinearAdapter(qkv_shard))
    row_layer = tp.wrap_linear("o_proj", TorchLinearAdapter(o_shard))
    assert getattr(col_layer, "collective_op", None) is None
    assert getattr(row_layer, "collective_op", None) == CollectiveKind.ALL_REDUCE

    x = torch.randn(2, 1024, dtype=torch.bfloat16)
    assert col_layer(x).shape == (2, 768)
    assert row_layer(torch.randn(2, 512, dtype=torch.bfloat16)).shape == (2, 1024)

    # SyncRule passes static validation
    sync_rule = tp.export_sync_rule()
    assert len(sync_rule.schedules) == 4
    validate_sync_rule(sync_rule, mesh=tp.mesh)


def test_attention_dp_ep_sharding_and_sync_rule() -> None:
    dp_ep = AttentionDP(dp=8, attention_tp=1, moe_ep=8, rank=3)
    assert dp_ep.mesh.world_size == 8
    assert dp_ep.mesh.dp_size == 8
    assert dp_ep.mesh.tp_size == 1
    assert dp_ep.mesh.ep_size == 8

    # attention_tp=1: attention weights are replicated (not sharded across DP)
    qkv = torch.randn(3072, 1024, dtype=torch.bfloat16)
    o_w = torch.randn(1024, 2048, dtype=torch.bfloat16)
    assert dp_ep.shard_weight("model.layers.0.self_attn.qkv_proj.weight", qkv).shape == (3072, 1024)
    assert dp_ep.shard_weight("model.layers.0.self_attn.o_proj.weight", o_w).shape == (1024, 2048)

    # MoE expert weights are sharded along expert axis (dim 0) by moe_ep=8
    experts_w = torch.randn(64, 1024, 512, dtype=torch.bfloat16)
    experts_shard = dp_ep.shard_weight("model.layers.0.mlp.experts.w1.weight", experts_w)
    assert experts_shard.shape == (8, 1024, 512)
    assert torch.equal(experts_shard, experts_w.chunk(8, dim=0)[3])

    # Combined AttentionDP + TP + EP
    dp_tp_ep = AttentionDP(dp=2, attention_tp=4, moe_ep=8, rank=5)
    assert dp_tp_ep.shard_weight("model.layers.0.self_attn.qkv_proj.weight", qkv).shape == (768, 1024)
    assert dp_tp_ep.shard_weight("model.layers.0.self_attn.o_proj.weight", o_w).shape == (1024, 512)
    assert dp_tp_ep.shard_weight("model.layers.0.mlp.experts.w1.weight", experts_w).shape == (8, 1024, 512)

    # Default AttentionDP export_sync_rule uses safe idle participation
    sync_rule = dp_ep.export_sync_rule()
    validate_sync_rule(sync_rule, mesh=dp_ep.mesh)

    # SkipWhenGroupIdle across independent DP schedulers must be rejected statically
    bad_dp = AttentionDP(
        dp=8,
        attention_tp=1,
        moe_ep=8,
        idle_policy=IdlePolicy.SKIP_WHEN_GROUP_IDLE,
    )
    with pytest.raises(ValueError, match="SkipWhenGroupIdle"):
        validate_sync_rule(bad_dp.export_sync_rule(), mesh=bad_dp.mesh)


def test_attention_dp_tp_ep_per_rank_sync_rule_and_deadlock_rejection() -> None:
    dp_tp_ep = AttentionDP(dp=2, attention_tp=2, moe_ep=4, rank=2)
    rule = dp_tp_ep.export_sync_rule()
    assert len(rule.schedules) == 4

    # Ranks 0, 1 belong to TP group 0; ranks 2, 3 belong to TP group 1; all share EP group 2
    assert [g.group_id for g in dp_tp_ep.mesh.groups] == [0, 1, 2]
    for r in (0, 1):
        gids = [p.group_id for p in rule.schedules[r].phases]
        assert gids == [0, 2, 2, 0]
    for r in (2, 3):
        gids = [p.group_id for p in rule.schedules[r].phases]
        assert gids == [1, 2, 2, 1]

    validate_sync_rule(rule, mesh=dp_tp_ep.mesh)

    # Deadlock: rank 1 swaps order of TP group 0 and EP group 2
    bad_schedules = list(rule.schedules)
    bad_schedules[1] = CollectiveSchedule(
        schedule_id=1,
        idle_policy=rule.schedules[1].idle_policy,
        phases=[
            CollectivePhase(group_id=2, op=CollectiveKind.ALL_TO_ALL, order=0),
            CollectivePhase(group_id=0, op=CollectiveKind.ALL_REDUCE, order=1),
            CollectivePhase(group_id=2, op=CollectiveKind.ALL_TO_ALL, order=2),
            CollectivePhase(group_id=0, op=CollectiveKind.ALL_REDUCE, order=3),
        ],
    )
    with pytest.raises(ValueError, match="deadlock|mismatch"):
        validate_sync_rule(SyncRule(schedules=bad_schedules), mesh=dp_tp_ep.mesh)

    # Deadlock across DP replicas: DP replica 1 (ranks 2,3) swaps EP before TP1
    bad_dp_schedules = list(rule.schedules)
    for r in (2, 3):
        bad_dp_schedules[r] = CollectiveSchedule(
            schedule_id=r,
            idle_policy=rule.schedules[r].idle_policy,
            phases=[
                CollectivePhase(group_id=2, op=CollectiveKind.ALL_TO_ALL, order=0),
                CollectivePhase(group_id=1, op=CollectiveKind.ALL_REDUCE, order=1),
                CollectivePhase(group_id=2, op=CollectiveKind.ALL_TO_ALL, order=2),
                CollectivePhase(group_id=1, op=CollectiveKind.ALL_REDUCE, order=3),
            ],
        )
    with pytest.raises(ValueError, match="deadlock|mismatch"):
        validate_sync_rule(SyncRule(schedules=bad_dp_schedules), mesh=dp_tp_ep.mesh)

    # SkipWhenGroupIdle is rejected for AttentionDP(dp=2, attention_tp=2, moe_ep=4)
    bad_idle = AttentionDP(
        dp=2,
        attention_tp=2,
        moe_ep=4,
        idle_policy=IdlePolicy.SKIP_WHEN_GROUP_IDLE,
    )
    with pytest.raises(ValueError, match="SkipWhenGroupIdle"):
        validate_sync_rule(bad_idle.export_sync_rule(), mesh=bad_idle.mesh)


def test_subgroup_process_group_isolation_for_tp_and_ep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch.distributed as dist

    tp0_pg = object()
    tp1_pg = object()
    ep_pg = object()
    pg_map = {0: tp0_pg, 1: tp1_pg, 2: ep_pg}

    all_reduce_calls: list[object] = []
    all_to_all_calls: list[tuple[object, tuple[int, ...]]] = []

    def fake_all_reduce(tensor: torch.Tensor, *args, group=None, **kwargs) -> None:
        del args, kwargs
        all_reduce_calls.append(group)
        tensor.mul_(2)

    def fake_all_to_all_single(
        output: torch.Tensor, input: torch.Tensor, *args, group=None, **kwargs
    ) -> None:
        del args, kwargs
        all_to_all_calls.append((group, tuple(input.shape)))
        output.copy_(input)

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4 if group is None else 2)
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(dist, "all_to_all_single", fake_all_to_all_single)

    # Rank 0 (TP group 0) vs Rank 2 (TP group 1), both sharing EP group 2
    strat_r0 = AttentionDP(dp=2, attention_tp=2, moe_ep=4, rank=0, process_groups=pg_map)
    strat_r2 = AttentionDP(dp=2, attention_tp=2, moe_ep=4, rank=2, process_groups=pg_map)

    lin_tp = TorchLinearAdapter(torch.eye(4, dtype=torch.float32))
    o_r0 = strat_r0.wrap_linear("o_proj", lin_tp)
    o_r2 = strat_r2.wrap_linear("o_proj", lin_tp)
    assert o_r0.process_group is tp0_pg
    assert o_r2.process_group is tp1_pg

    x_tp = torch.ones((2, 4), dtype=torch.float32)
    y0 = o_r0(x_tp)
    y2 = o_r2(x_tp)
    assert torch.equal(y0, torch.full((2, 4), 2.0))
    assert torch.equal(y2, torch.full((2, 4), 2.0))
    assert all_reduce_calls == [tp0_pg, tp1_pg]

    # EP wrapper executes dispatch & combine all_to_all_single over EP subgroup only
    lin_ep = TorchLinearAdapter(torch.eye(4, dtype=torch.float32) * 3.0)
    ep_r0 = strat_r0.wrap_linear("experts", lin_ep)
    assert ep_r0.process_group is ep_pg

    x_ep = torch.ones((4, 4), dtype=torch.float32)
    y_ep = ep_r0(x_ep)
    assert torch.equal(y_ep, torch.full((4, 4), 3.0))
    assert all_to_all_calls == [(ep_pg, (4, 4)), (ep_pg, (4, 4))]

    # Safety guard: missing subgroup process_group when dist.is_initialized() must raise,
    # never falling back to global group=None across DP replicas.
    strat_unbound = AttentionDP(dp=2, attention_tp=2, moe_ep=4, rank=0)
    monkeypatch.setattr(
        dist, "new_group", lambda ranks: (_ for _ in ()).throw(RuntimeError("unexpected new_group"))
    )
    with pytest.raises(RuntimeError, match="new_group|process_group"):
        strat_unbound.wrap_linear("o_proj", lin_tp)

    from finfer.parallel import EPCollectiveLinear, RowParallelLinear, local_rank_sync_rule

    unguarded_row = RowParallelLinear(
        lin_tp, group_id=0, tp_size=2, rank=0, process_group=None, group_ranks=(0, 1)
    )
    with pytest.raises(RuntimeError, match="process_group"):
        unguarded_row(x_tp)
    unguarded_ep = EPCollectiveLinear(
        lin_ep, group_id=2, ep_size=2, rank=0, process_group=None, group_ranks=(0, 1)
    )
    with pytest.raises(RuntimeError, match="process_group"):
        unguarded_ep(x_ep)

    # Local rank projection extracts co-scheduled TP peer schedules for Rust PyEngineCore
    dp_tp_ep_r2 = AttentionDP(dp=2, attention_tp=2, moe_ep=4, rank=2)
    projected = local_rank_sync_rule(dp_tp_ep_r2.export_sync_rule(), dp_tp_ep_r2.mesh)
    assert [s.schedule_id for s in projected.schedules] == [2, 3]
    assert all([p.group_id for p in s.phases] == [1, 2, 2, 1] for s in projected.schedules)


def test_resolve_process_group_initializes_all_subgroups_in_deterministic_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch.distributed as dist

    calls_by_rank: dict[int, list[list[int]]] = {0: [], 2: []}
    created_by_rank: dict[int, dict[tuple[int, ...], object]] = {0: {}, 2: {}}
    active_rank = {"val": 0}

    def fake_new_group(ranks: list[int]) -> object:
        r = active_rank["val"]
        calls_by_rank[r].append(list(ranks))
        pg = (r, tuple(ranks))
        created_by_rank[r][tuple(ranks)] = pg
        return pg

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(dist, "new_group", fake_new_group)

    lin = TorchLinearAdapter(torch.eye(4, dtype=torch.float32))

    # Rank 0 omits process_groups and wraps o_proj then experts
    active_rank["val"] = 0
    strat0 = AttentionDP(dp=2, attention_tp=2, moe_ep=4, rank=0)
    o0 = strat0.wrap_linear("o_proj", lin)
    ep0 = strat0.wrap_linear("experts", lin)

    # Rank 2 omits process_groups and wraps in opposite order (experts then o_proj)
    active_rank["val"] = 2
    strat2 = AttentionDP(dp=2, attention_tp=2, moe_ep=4, rank=2)
    ep2 = strat2.wrap_linear("experts", lin)
    o2 = strat2.wrap_linear("o_proj", lin)

    # Both ranks must invoke dist.new_group for ALL mesh subgroups in exact group_id order
    expected_order = [[0, 1], [2, 3], [0, 1, 2, 3]]
    assert calls_by_rank[0] == expected_order
    assert calls_by_rank[2] == expected_order

    assert o0.process_group == created_by_rank[0][(0, 1)]
    assert ep0.process_group == created_by_rank[0][(0, 1, 2, 3)]
    assert o2.process_group == created_by_rank[2][(2, 3)]
    assert ep2.process_group == created_by_rank[2][(0, 1, 2, 3)]


def test_sync_rule_validation_detects_phase_order_deadlock() -> None:
    r0 = CollectiveSchedule(
        schedule_id=0,
        idle_policy=IdlePolicy.PARTICIPATE_WITH_ZERO_COUNT,
        phases=[
            CollectivePhase(group_id=0, op=CollectiveKind.ALL_REDUCE, order=0),
            CollectivePhase(group_id=1, op=CollectiveKind.ALL_TO_ALL, order=1),
        ],
    )
    r1 = CollectiveSchedule(
        schedule_id=1,
        idle_policy=IdlePolicy.PARTICIPATE_WITH_ZERO_COUNT,
        phases=[
            CollectivePhase(group_id=1, op=CollectiveKind.ALL_TO_ALL, order=0),
            CollectivePhase(group_id=0, op=CollectiveKind.ALL_REDUCE, order=1),
        ],
    )
    with pytest.raises(ValueError, match="order|deadlock|mismatch"):
        validate_sync_rule(SyncRule(schedules=[r0, r1]))


def test_qwen3_config_and_state_spec_match_hf_json() -> None:
    model = Qwen3(_MODEL_DIR, device="cpu")
    cfg = model.config
    assert isinstance(cfg, ModelConfig)
    assert cfg.model_type == "qwen3"
    assert cfg.num_hidden_layers == 28
    assert cfg.num_attention_heads == 16
    assert cfg.num_key_value_heads == 8
    assert cfg.head_dim == 128
    assert cfg.hidden_size == 1024
    assert cfg.intermediate_size == 3072
    assert cfg.rms_norm_eps == pytest.approx(1e-6)
    assert cfg.rope_theta == pytest.approx(1_000_000.0)
    assert cfg.vocab_size == 151936
    assert cfg.tie_word_embeddings is True
    assert cfg.dtype == "bfloat16"

    specs = model.state_specs(page_size=16, num_pages=64)
    assert len(specs) == 1
    kv = specs[0]
    assert kv.name == "paged_kv"
    assert kv.kind == StateKind.APPEND_ONLY
    assert kv.rollback == RollbackPolicy.TRUNCATE
    assert kv.prefix == PrefixReusePolicy.PAGE_ALIGNED
    assert kv.storage.page_size == 16
    assert kv.storage.num_pages == 64
    assert kv.storage.bytes_per_page == 28 * 2 * 16 * 8 * 128 * 2


def test_engine_builder_rejects_invalid_page_size_vram_and_sync_rule() -> None:
    model = Qwen3(_MODEL_DIR, device="cpu")

    # 1. Unsupported page_size for FlashInferAttention
    with pytest.raises(ValueError, match="page_size"):
        EngineBuilder(
            model=model,
            parallel=SingleGPU(),
            attention=FlashInferAttention(device="cpu"),
            page_size=24,
        ).build()

    # 2. Unsupported page_size for TorchRefAttention
    with pytest.raises(ValueError, match="page_size"):
        EngineBuilder(
            model=model,
            parallel=SingleGPU(),
            attention=TorchRefAttention(),
            page_size=256,
        ).build()

    # 3. vram_budget_gb exceeding safe RTX 4060 ceiling (> 5.5 GB)
    with pytest.raises(ValueError, match="vram_budget_gb|4060|5.5"):
        EngineBuilder(
            model=model,
            parallel=SingleGPU(),
            attention=TorchRefAttention(),
            vram_budget_gb=6.0,
        ).build()

    # 4. Explicit max_pages exceeding KV/workspace 4.5 GB ceiling or total vram_budget_gb
    with pytest.raises(ValueError, match="VRAM|budget|ceiling"):
        EngineBuilder(
            model=model,
            parallel=SingleGPU(),
            attention=TorchRefAttention(),
            max_batch=16,
            max_seq_len=4096,
            page_size=16,
            max_pages=3000,  # 3000 * 1.75 MiB = 5.13 GiB > 4.5 GiB
            vram_budget_gb=4.5,
        ).build()

    # 5. Static communicator phase-order deadlock in SyncRule
    class DeadlockParallel(SingleGPU):
        def export_sync_rule(self) -> SyncRule:
            return SyncRule(
                schedules=[
                    CollectiveSchedule(
                        schedule_id=0,
                        idle_policy=IdlePolicy.PARTICIPATE_WITH_ZERO_COUNT,
                        phases=[
                            CollectivePhase(group_id=0, op=CollectiveKind.ALL_REDUCE, order=0),
                            CollectivePhase(group_id=1, op=CollectiveKind.ALL_TO_ALL, order=1),
                        ],
                    ),
                    CollectiveSchedule(
                        schedule_id=1,
                        idle_policy=IdlePolicy.PARTICIPATE_WITH_ZERO_COUNT,
                        phases=[
                            CollectivePhase(group_id=1, op=CollectiveKind.ALL_TO_ALL, order=0),
                            CollectivePhase(group_id=0, op=CollectiveKind.ALL_REDUCE, order=1),
                        ],
                    ),
                ]
            )

    with pytest.raises(ValueError, match="order|deadlock|mismatch"):
        EngineBuilder(
            model=model,
            parallel=DeadlockParallel(),
            attention=TorchRefAttention(),
        ).build()

    # 6. Invalid SkipWhenGroupIdle across independent DP ranks
    bad_dp = AttentionDP(
        dp=8,
        attention_tp=1,
        moe_ep=8,
        idle_policy=IdlePolicy.SKIP_WHEN_GROUP_IDLE,
    )
    with pytest.raises(ValueError, match="SkipWhenGroupIdle"):
        EngineBuilder(
            model=model,
            parallel=bad_dp,
            attention=TorchRefAttention(),
        ).build()

    # 7. Calling forward_step before load_weights raises RuntimeError
    with pytest.raises(RuntimeError, match="not loaded"):
        model.forward_step(None, None, None, None)

    # 8. Pre-initialized FlashInferAttention capacity mismatch rejected at build()
    if torch.cuda.is_available():
        small_attn = FlashInferAttention(
            max_batch=2,
            max_pages=4,
            num_qo_heads=16,
            num_kv_heads=8,
            head_dim=128,
            page_size=16,
            max_total_num_rows=64,
        )
        with pytest.raises(ValueError, match="max_batch"):
            EngineBuilder(
                model=Qwen3(_MODEL_DIR, device="cuda"),
                parallel=SingleGPU(),
                attention=small_attn,
                max_batch=4,
                max_seq_len=128,
            ).build()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_engine_builder_configures_flashinfer_and_runs_preemption_recovery() -> None:
    # Build real Qwen3-0.6B with FlashInferAttention on GPU and verify configured limits
    model = Qwen3(_MODEL_DIR, device="cuda")
    attn = FlashInferAttention()
    engine = EngineBuilder(
        model=model,
        parallel=SingleGPU(),
        attention=attn,
        max_batch=4,
        max_seq_len=512,
        max_prefill_tokens=128,
        page_size=16,
        vram_budget_gb=4.5,
    ).build()
    try:
        assert attn._max_batch >= 4
        assert attn._max_pages >= max(engine.total_pages(), 4 * (512 // 16))
        assert attn.max_total_num_rows >= 128
        assert engine.free_pages() == engine.total_pages()
        assert engine.active_pages() == 0

        # Smoke test submit + step + cancel + free_pages accounting + forward_first_logits
        prompt = [10, 20, 30, 40]
        logits0 = engine.forward_first_logits(prompt)
        assert logits0.shape == (model.config.vocab_size,)
        assert logits0.isfinite().all()
        assert engine.active_pages() == 0
        assert engine.free_pages() == engine.total_pages()

        req1, slot1, gen1 = engine.submit(prompt, max_new_tokens=4)
        req2, slot2, gen2 = engine.submit([10, 20, 30, 40, 50], max_new_tokens=4)
        assert engine.step()
        engine.cancel(slot2, gen2)
        engine.run_until_done()

        out1 = engine.outputs(req1)
        out2 = engine.outputs(req2)
        assert len(out1.token_ids) == 4 or out1.finished
        assert out2.cancelled is True
        assert engine.active_pages() == 0
        assert engine.free_pages() == engine.total_pages()

        gen_outs = engine.generate(["Hello"], max_new_tokens=3)
        assert len(gen_outs) == 1
        assert len(gen_outs[0].token_ids) <= 3
        assert engine.active_pages() == 0
        assert engine.free_pages() == engine.total_pages()
    finally:
        engine.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pre_initialized_flashinfer_cuda_device_canonicalization() -> None:
    """Pre-initialized FlashInferAttention(device='cuda') matches EngineBuilder cuda:0."""
    model = Qwen3(_MODEL_DIR, device="cuda")
    attn = FlashInferAttention(
        max_batch=4,
        max_pages=32,
        num_qo_heads=16,
        num_kv_heads=8,
        head_dim=128,
        page_size=16,
        max_total_num_rows=64,
        device="cuda",
    )
    engine = EngineBuilder(
        model=model,
        parallel=SingleGPU(),
        attention=attn,
        max_batch=4,
        max_seq_len=128,
        max_prefill_tokens=64,
        page_size=16,
        max_pages=32,
        vram_budget_gb=4.5,
    ).build()
    try:
        expected_dev = torch.device("cuda", torch.cuda.current_device())
        assert model.device == expected_dev
        assert attn.device == expected_dev
        assert attn._meta.device == expected_dev
        assert engine.executor.kv_pool.device == expected_dev
        assert engine.executor.kv_store._meta.device == expected_dev
        assert engine.executor.sampler._device == expected_dev

        req_id, _, _ = engine.submit([10, 20, 30, 40], max_new_tokens=2)
        assert engine.step()
        engine.run_until_done()
        out = engine.outputs(req_id)
        assert out.finished and len(out.token_ids) >= 1
    finally:
        engine.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_executor_recompute_preemption_recovery_under_tight_kv_budget() -> None:
    """Forces Rust recompute preemption (Preempted -> Queued) mid-decode on a tiny synthetic model."""
    from finfer.runtime.executor import Executor
    from finfer.runtime.kv_pool import KVPool
    from finfer.runtime.plan_ring import PlanRing
    from finfer.specs import (
        PagedStorageSpec,
        PlanLayoutSpec,
        RuntimeConfigSpec,
        StateSpec,
    )

    class TinyRecomputeModel:
        def __init__(self) -> None:
            self.config = ModelConfig(
                model_type="qwen3",
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=64,
                rms_norm_eps=1e-6,
                rope_theta=1_000_000.0,
                vocab_size=64,
                max_position_embeddings=256,
            )
            self.dtype = torch.bfloat16
            self.device = torch.device("cuda")
            self.eos_token_ids = (63,)

        def forward_step(
            self,
            plan_view,
            kv_pool: KVPool,
            attention_adapter,
            kv_store_adapter,
            positions=None,
            input_ids=None,
        ) -> torch.Tensor:
            del positions, input_ids
            nnz = int(plan_view.num_tokens)
            q = torch.ones((nnz, 2, 64), dtype=self.dtype, device=self.device)
            k = torch.ones((nnz, 2, 64), dtype=self.dtype, device=self.device)
            v = torch.ones((nnz, 2, 64), dtype=self.dtype, device=self.device)
            kv_store_adapter.append_kv(q, k, v, plan_view, kv_pool, layer_idx=0)
            out = torch.empty_like(q)
            attention_adapter.forward(q, k, v, kv_pool, layer_idx=0, out=out)
            # Produce deterministic logits per request peaking at token (seq_len % 50) + 1
            logits = torch.zeros((plan_view.num_requests, 64), dtype=self.dtype, device=self.device)
            for idx in range(plan_view.num_requests):
                seq_len = int(plan_view.seq_lens[idx].item())
                logits[idx, (seq_len % 50) + 1] = 10.0
            return logits

    page_size = 4
    num_pages = 3  # 12 tokens total capacity -> 2 concurrent requests of length 7 force preemption!
    max_batch = 2
    max_pages_per_req = 4
    layout = PlanLayoutSpec.new_core(
        layout_id=1,
        max_batch=max_batch,
        max_tokens=16,
        max_page_updates=16,
        max_state_ops=0,
    )
    kv_spec = StateSpec(
        id=0,
        name="paged_kv",
        kind=StateKind.APPEND_ONLY,
        storage=PagedStorageSpec(page_size=page_size, num_pages=num_pages, bytes_per_page=1024),
        rollback=RollbackPolicy.TRUNCATE,
        prefix=PrefixReusePolicy.PAGE_ALIGNED,
    )
    cfg = RuntimeConfigSpec(
        layout=layout,
        max_prefill_tokens=4,
        max_in_flight=1,
        decode_headroom_pages=0,
        recompute_cost_per_token=1,
        cost_gate_enabled=True,
        states=[kv_spec],
        runtime_generation=1,
    )
    ring = PlanRing(layout)
    kv_pool = KVPool(
        num_layers=1,
        num_kv_heads=2,
        head_dim=64,
        num_pages=num_pages,
        page_size=page_size,
        max_batch=max_batch,
        max_pages_per_req=max_pages_per_req,
        dtype=torch.bfloat16,
        device="cuda",
    )
    attn = FlashInferAttention(
        max_batch=max_batch,
        max_pages=max(num_pages, max_batch * max_pages_per_req),
        num_qo_heads=2,
        num_kv_heads=2,
        head_dim=64,
        page_size=page_size,
        max_total_num_rows=16,
        dtype=torch.bfloat16,
        device="cuda",
    )
    kv_store = KVStoreAdapter(
        rope_theta=1_000_000.0,
        interleave=False,
        max_batch=max_batch,
        max_tokens=16,
        max_pages_per_req=max_pages_per_req,
        device="cuda",
    )
    sampler = SamplerAdapter(max_batch=max_batch, device="cuda")

    executor = Executor(
        runtime_config=cfg,
        plan_ring=ring,
        kv_pool=kv_pool,
        model=TinyRecomputeModel(),
        attention=attn,
        kv_store=kv_store,
        sampler=sampler,
    )
    # Req 1 & Req 2 (prompt 3 tokens, gen 4 -> max 7 tokens = 2 pages each):
    # Both generate 2 tokens (seq_len 4), then crossing seq_len 5 requires 4 pages > 3 ->
    # Req 2 is preempted mid-decode, Req 1 finishes, then Req 2 recomputes prompt + [4, 5] and emits [6, 7].
    r1, _, _ = executor.submit([1, 2, 3], max_new_tokens=4, priority=1)
    r2, _, _ = executor.submit([5, 6, 7], max_new_tokens=4, priority=0)
    executor.run_until_done()

    o1 = executor.outputs(r1)
    o2 = executor.outputs(r2)
    assert o1.finished and len(o1.token_ids) == 4
    assert o2.finished and len(o2.token_ids) == 4
    assert o1.token_ids == [4, 5, 6, 7]
    assert o2.token_ids == [4, 5, 6, 7]
    assert executor.active_pages() == 0
    assert executor.free_pages() == num_pages

    # Chunked prefill + Engine.generate queueing when len(prompts) > max_batch
    from finfer.builder import Engine

    engine = Engine(executor)
    outs = engine.generate(
        [
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],  # 10 > max_prefill_tokens=4 (3 chunks)
            [2, 3, 4, 5, 6],
            [3, 4, 5, 6, 7, 8],
        ],
        max_new_tokens=2,
    )
    assert len(outs) == 3
    assert [o.token_ids for o in outs] == [[11, 12], [6, 7], [7, 8]]
    assert engine.active_pages() == 0
    assert engine.free_pages() == num_pages
