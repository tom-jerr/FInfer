//! CLI binary running L1/L2 roofline ceiling simulations on traces using `finfer-sim`.

use std::env;
use std::fs;
use std::path::PathBuf;

use finfer_core::abi::PlanLayout;
use finfer_core::config::RuntimeConfig;
use finfer_core::ids::StateId;
use finfer_core::state::{PrefixReusePolicy, RollbackPolicy, StateKind, StateSpec, StorageSpec};
use finfer_core::sync::SyncRule;
use finfer_sim::aisim_adapter::FinferSimEngine;
use finfer_sim::perf_bridge::{DenseGqaRooflineModel, HardwareProfile, StepPerfModel};
use finfer_sim::replay_harness::{run_replay, ReplaySpec, TraceRequest};
use serde::Serialize;

#[derive(Serialize)]
struct StepCeilingRow {
    mode: &'static str,
    batch_or_tokens: u32,
    ctx_or_kv: u32,
    l1_us: u64,
    l2_us: u64,
    l1_tok_s: f64,
    l2_tok_s: f64,
}

#[derive(Serialize)]
struct ModeReplaySummary {
    mode: &'static str,
    completed: usize,
    rejected: usize,
    mean_ttft_ms: f64,
    p99_ttft_ms: f64,
    mean_tpot_ms: f64,
    prefix_hit_rate: f64,
    total_wall_ms: f64,
    output_tokens: u64,
    output_tok_s: f64,
    leaked_pages: u32,
}

#[derive(Serialize)]
struct CeilingReport {
    profile: String,
    step_ceilings: Vec<StepCeilingRow>,
    l1_replay: ModeReplaySummary,
    l2_replay: ModeReplaySummary,
}

fn build_qwen3_config(num_pages: u32, max_batch: u32, max_prefill_tokens: u32) -> RuntimeConfig {
    let max_pages_per_req = 512;
    let max_page_updates = max_batch * max_pages_per_req;
    let layout = PlanLayout::new_core(
        1,
        max_batch,
        max_prefill_tokens.max(max_batch),
        max_page_updates,
        16,
    );
    RuntimeConfig {
        layout,
        max_prefill_tokens,
        max_in_flight: 1,
        decode_headroom_pages: 4,
        recompute_cost_per_token: 4,
        cost_gate_enabled: true,
        states: vec![StateSpec {
            id: StateId(0),
            name: "paged_kv".to_string(),
            kind: StateKind::AppendOnly,
            storage: StorageSpec::Paged {
                page_size: 16,
                num_pages,
                bytes_per_page: 28 * 2 * 16 * 8 * 128 * 2,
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

fn run_mode(
    mode: &'static str,
    requests: &[TraceRequest],
    cfg: &RuntimeConfig,
    perf: &dyn StepPerfModel,
) -> ModeReplaySummary {
    let mut engine = FinferSimEngine::new(cfg.clone()).expect("valid ceiling sim config");
    let spec = ReplaySpec {
        name: format!("qwen3-0.6b-{mode}"),
        max_steps: 200_000,
        ranks: 1,
        eos_token_id: 151_645,
    };
    let report = run_replay(&spec, requests.to_vec(), &mut engine, perf);
    let wall_s = (report.total_wall_us as f64) / 1e6;
    let tok_s = if wall_s > 0.0 {
        (report.output_tokens as f64) / wall_s
    } else {
        0.0
    };
    ModeReplaySummary {
        mode,
        completed: report.completed,
        rejected: report.rejected,
        mean_ttft_ms: (report.mean_ttft_us as f64) / 1000.0,
        p99_ttft_ms: (report.p99_ttft_us as f64) / 1000.0,
        mean_tpot_ms: (report.mean_tpot_us as f64) / 1000.0,
        prefix_hit_rate: report.prefix_hit_rate,
        total_wall_ms: (report.total_wall_us as f64) / 1000.0,
        output_tokens: report.output_tokens,
        output_tok_s: tok_s,
        leaked_pages: report.leaked_pages,
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "Usage: {} <profile.json> <trace.json> [max_batch=8] [num_pages=2048] [max_prefill=2048]",
            args.first().map(String::as_str).unwrap_or("sim_ceiling")
        );
        std::process::exit(2);
    }

    let profile_path = PathBuf::from(&args[1]);
    let trace_path = PathBuf::from(&args[2]);
    let max_batch: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let num_pages: u32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let max_prefill: u32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(2048);

    let profile_json = fs::read_to_string(&profile_path).expect("read hardware profile");
    let profile: HardwareProfile = serde_json::from_str(&profile_json).expect("parse profile");
    let trace_json = fs::read_to_string(&trace_path).expect("read trace json");
    let requests: Vec<TraceRequest> = serde_json::from_str(&trace_json).expect("parse trace");

    let l1 = DenseGqaRooflineModel::qwen3_0_6b_bf16(&profile, false);
    let l2 = DenseGqaRooflineModel::qwen3_0_6b_bf16(&profile, true);

    let mut step_ceilings = Vec::new();
    for &(b, ctx) in &[(1u32, 512u32), (4, 512), (8, 512)] {
        let total_kv = b * ctx;
        let l1_us = l1.predict_decode_us(b, total_kv);
        let l2_us = l2.predict_decode_us(b, total_kv);
        step_ceilings.push(StepCeilingRow {
            mode: "decode",
            batch_or_tokens: b,
            ctx_or_kv: total_kv,
            l1_us,
            l2_us,
            l1_tok_s: (f64::from(b) * 1e6) / (l1_us as f64),
            l2_tok_s: (f64::from(b) * 1e6) / (l2_us as f64),
        });
    }
    for &t in &[512u32, 1024, 2048] {
        let l1_us = l1.predict_prefill_us(t, 0);
        let l2_us = l2.predict_prefill_us(t, 0);
        step_ceilings.push(StepCeilingRow {
            mode: "prefill",
            batch_or_tokens: t,
            ctx_or_kv: 0,
            l1_us,
            l2_us,
            l1_tok_s: (f64::from(t) * 1e6) / (l1_us as f64),
            l2_tok_s: (f64::from(t) * 1e6) / (l2_us as f64),
        });
    }

    let cfg = build_qwen3_config(num_pages, max_batch, max_prefill);
    let l1_replay = run_mode("l1_peak", &requests, &cfg, &l1);
    let l2_replay = run_mode("l2_realistic", &requests, &cfg, &l2);

    let report = CeilingReport {
        profile: profile.name,
        step_ceilings,
        l1_replay,
        l2_replay,
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&report).expect("serialize")
    );
}
