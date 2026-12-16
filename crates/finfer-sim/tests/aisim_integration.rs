use finfer_core::abi::{PlanLayout, PLAN_RING_SLOTS};
use finfer_core::config::RuntimeConfig;
use finfer_core::ids::{ReqId, StateId};
use finfer_core::state::{PrefixReusePolicy, RollbackPolicy, StateKind, StateSpec, StorageSpec};
use finfer_core::sync::SyncRule;
use finfer_sim::aisim_adapter::FinferSimEngine;
use finfer_sim::perf_bridge::{LookupPerfModel, StepPerfModel};
use finfer_sim::replay_harness::{run_replay, ReplayReport, ReplaySpec, TraceRequest};

const KV_STATE: StateId = StateId(0);
const GDN_STATE: StateId = StateId(1);
const CONV_STATE: StateId = StateId(2);

fn make_qwen3_0_6b_paged_config(num_pages: u32, max_batch: u32) -> RuntimeConfig {
    let layout = PlanLayout::new_core(10, max_batch, 512, 512, 16);
    RuntimeConfig {
        layout,
        max_prefill_tokens: 32,
        max_in_flight: 2,
        decode_headroom_pages: 2,
        recompute_cost_per_token: 4,
        cost_gate_enabled: true,
        states: vec![StateSpec {
            id: KV_STATE,
            name: "paged_kv".to_string(),
            kind: StateKind::AppendOnly,
            storage: StorageSpec::Paged {
                page_size: 16,
                num_pages,
                bytes_per_page: 2048,
            },
            rollback: RollbackPolicy::Truncate,
            prefix: PrefixReusePolicy::PageAligned,
            window_size: None,
            ckpt_stride: None,
        }],
        sync_rule: SyncRule::default(),
        runtime_generation: 1,
        decode_verify_width: 1,
    }
}

fn make_qwen3_5_0_8b_hybrid_config(
    num_pages: u32,
    num_slots: u32,
    ckpt_slots: u32,
    max_batch: u32,
) -> RuntimeConfig {
    // 2 FixedSlot states * (BIND_SLOT + RESTORE_CKPT + SAVE_CKPT) * max_batch -> ensure generous headroom.
    let max_state_ops = max_batch * 8;
    let layout = PlanLayout::new_core(20, max_batch, 512, 512, max_state_ops);
    RuntimeConfig {
        layout,
        max_prefill_tokens: 32,
        max_in_flight: 2,
        decode_headroom_pages: 2,
        recompute_cost_per_token: 4,
        cost_gate_enabled: true,
        states: vec![
            StateSpec {
                id: KV_STATE,
                name: "full_kv".to_string(),
                kind: StateKind::AppendOnly,
                storage: StorageSpec::Paged {
                    page_size: 16,
                    num_pages,
                    bytes_per_page: 2048,
                },
                rollback: RollbackPolicy::Truncate,
                prefix: PrefixReusePolicy::PageAligned,
                window_size: None,
                ckpt_stride: None,
            },
            StateSpec {
                id: GDN_STATE,
                name: "gdn_state".to_string(),
                kind: StateKind::Recurrent,
                storage: StorageSpec::FixedSlot {
                    num_slots,
                    bytes_per_slot: 16384,
                    ckpt_slots,
                },
                rollback: RollbackPolicy::CheckpointOrRecompute,
                prefix: PrefixReusePolicy::CheckpointBoundary,
                window_size: None,
                ckpt_stride: Some(16),
            },
            StateSpec {
                id: CONV_STATE,
                name: "conv_state".to_string(),
                kind: StateKind::SlidingWindow,
                storage: StorageSpec::FixedSlot {
                    num_slots,
                    bytes_per_slot: 1024,
                    ckpt_slots,
                },
                rollback: RollbackPolicy::CheckpointOrRecompute,
                prefix: PrefixReusePolicy::CheckpointBoundary,
                window_size: Some(4),
                ckpt_stride: Some(16),
            },
        ],
        sync_rule: SyncRule::default(),
        runtime_generation: 1,
        decode_verify_width: 1,
    }
}

fn shared_prefix_trace(num_requests: usize, arrival_gap_us: u64) -> Vec<TraceRequest> {
    let shared_sys: Vec<u32> = (1..=32).collect();
    (0..num_requests)
        .map(|i| {
            let mut prompt = shared_sys.clone();
            let tail_base = 1000 + (i as u32) * 32;
            prompt.extend(tail_base..(tail_base + 20));
            TraceRequest {
                req_id: ReqId((i + 1) as u64),
                arrival_time_us: (i as u64) * arrival_gap_us,
                prompt_tokens: prompt,
                max_new_tokens: 6,
                priority: (i % 3) as u8,
            }
        })
        .collect()
}

#[test]
fn aisim_single_state_qwen3_0_6b_replay_and_prefix_reuse() {
    let profile_json = include_str!("../../../profiles/rtx4060_laptop_sm89_calibrated.json");
    let perf = LookupPerfModel::from_profile_json(profile_json).expect("valid hardware profile");
    assert!(perf.predict_prefill_us(64, 16) > 0);
    assert!(perf.predict_decode_us(4, 256) > 0);

    let cfg = make_qwen3_0_6b_paged_config(64, 8);
    let mut engine = FinferSimEngine::new(cfg).expect("engine init");
    let spec = ReplaySpec {
        name: "Qwen3-0.6B-paged-kv".to_string(),
        max_steps: 2048,
        ranks: 1,
        eos_token_id: 2,
    };

    let requests = shared_prefix_trace(8, 2_000);
    let report: ReplayReport = run_replay(&spec, requests, &mut engine, &perf);

    assert_eq!(report.completed, 8);
    assert_eq!(report.rejected, 0);
    assert!(report.mean_ttft_us > 0);
    assert!(report.p99_ttft_us >= report.mean_ttft_us);
    assert!(report.mean_tpot_us > 0);
    assert!(
        report.prefix_hit_rate > 0.0,
        "expected positive prefix hit rate, got {}",
        report.prefix_hit_rate
    );
    assert_eq!(report.leaked_pages, 0);
    println!("[aisim] single-state Qwen3-0.6B: {report:?}");
}

#[test]
fn aisim_hybrid_3state_qwen3_5_0_8b_replay_is_deterministic_with_zero_leaks() {
    let perf = LookupPerfModel::from_tables(
        vec![(1, 50), (32, 120), (64, 210), (128, 390)],
        vec![(1, 35), (4, 45), (8, 60), (16, 85)],
        12,
        15,
    );

    let spec = ReplaySpec {
        name: "qwen3.5-0.8B-hybrid-3state".to_string(),
        max_steps: 4096,
        ranks: 2,
        eos_token_id: 2,
    };
    let trace = shared_prefix_trace(10, 1_500);

    let mut engine_a =
        FinferSimEngine::new(make_qwen3_5_0_8b_hybrid_config(64, 6, 16, 6)).expect("engine a");
    let report_a = run_replay(&spec, trace.clone(), &mut engine_a, &perf);

    let mut engine_b =
        FinferSimEngine::new(make_qwen3_5_0_8b_hybrid_config(64, 6, 16, 6)).expect("engine b");
    let report_b = run_replay(&spec, trace, &mut engine_b, &perf);

    assert_eq!(report_a, report_b, "replay must be bit-identical");
    assert_eq!(report_a.completed, 10);
    assert_eq!(report_a.rejected, 0);
    assert!(report_a.mean_ttft_us > 0);
    assert!(report_a.mean_tpot_us > 0);
    assert!(report_a.prefix_hit_rate > 0.0);
    assert_eq!(report_a.leaked_pages, 0);
    println!("[aisim] hybrid-3state qwen3.5-0.8B: {report_a:?}");
}

#[test]
fn aisim_hybrid_preemption_recovery_under_tight_capacity() {
    let perf =
        LookupPerfModel::from_tables(vec![(1, 40), (64, 180)], vec![(1, 30), (8, 55)], 10, 10);

    // Tight capacity: only 20 paged KV pages and 2 FixedSlot entries while 6 requests arrive simultaneously.
    let mut cfg = make_qwen3_5_0_8b_hybrid_config(20, 2, 8, 6);
    cfg.max_in_flight = PLAN_RING_SLOTS.min(2);
    let mut engine = FinferSimEngine::new(cfg).expect("tight engine");

    let spec = ReplaySpec {
        name: "qwen3.5-0.8B-preemption-recovery".to_string(),
        max_steps: 4096,
        ranks: 1,
        eos_token_id: 2,
    };
    let trace = shared_prefix_trace(6, 0);
    let report = run_replay(&spec, trace, &mut engine, &perf);

    assert_eq!(report.completed, 6);
    assert_eq!(report.rejected, 0);
    assert_eq!(report.leaked_pages, 0);
    assert!(report.mean_ttft_us > 0);
    assert!(report.mean_tpot_us > 0);
    println!("[aisim] hybrid-preemption-recovery: {report:?}");
}

#[test]
fn aisim_engine_enforces_max_state_ops_headroom_and_analytical_profile() {
    let analytical_json = include_str!("../../../profiles/rtx4090_sm89_analytical.json");
    let perf = LookupPerfModel::from_profile_json(analytical_json).expect("analytical profile");
    assert!(perf.predict_prefill_us(128, 32) > 0);
    assert!(perf.predict_decode_us(4, 512) > 0);

    // 2 FixedSlot states require at least 4 state ops (2 * 2).
    let mut bad_cfg = make_qwen3_5_0_8b_hybrid_config(32, 4, 8, 4);
    bad_cfg.layout = PlanLayout::new_core(99, 4, 256, 256, 2);
    assert!(FinferSimEngine::new(bad_cfg).is_err());
}
