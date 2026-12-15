//! Deterministic virtual-time trace replay harness isomorphic to `aisim_core::replay`.

use std::collections::{HashMap, VecDeque};

use finfer_control::coordinator::StepIntent;
use finfer_control::scheduler::{InFlightSlot, RequestInput, ScheduleError};
use finfer_core::config::StepMode;
use finfer_core::ids::ReqId;
use serde::{Deserialize, Serialize};

use crate::aisim_adapter::FinferSimEngine;
use crate::perf_bridge::StepPerfModel;

/// Configuration parameters for a deterministic replay run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplaySpec {
    pub name: String,
    pub max_steps: usize,
    pub ranks: u16,
    pub eos_token_id: u32,
}

impl Default for ReplaySpec {
    fn default() -> Self {
        Self {
            name: "default-replay".to_string(),
            max_steps: 10_000,
            ranks: 1,
            eos_token_id: 2,
        }
    }
}

/// Single workload trace item arriving at `arrival_time_us`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceRequest {
    pub req_id: ReqId,
    pub arrival_time_us: u64,
    pub prompt_tokens: Vec<u32>,
    pub max_new_tokens: u32,
    pub priority: u8,
}

/// Summary metrics returned by [`run_replay`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayReport {
    pub completed: usize,
    pub rejected: usize,
    pub mean_ttft_us: u64,
    pub p99_ttft_us: u64,
    pub mean_tpot_us: u64,
    pub prefix_hit_rate: f64,
    pub leaked_pages: u32,
    pub total_wall_us: u64,
    pub output_tokens: u64,
}

#[derive(Debug, Clone)]
struct ReqTiming {
    arrival_us: u64,
    prompt_len: u32,
    first_token_us: Option<u64>,
    completion_us: Option<u64>,
    emitted_tokens: u32,
    initial_hit_recorded: bool,
}

#[derive(Debug, Clone, Copy)]
struct InFlightStep {
    step_id: u64,
    ring_slot: usize,
    finish_us: u64,
}

/// Runs a deterministic virtual-time replay using `FinferSimEngine` and `StepPerfModel`.
#[must_use]
pub fn run_replay(
    spec: &ReplaySpec,
    mut requests: Vec<TraceRequest>,
    engine: &mut FinferSimEngine,
    perf: &dyn StepPerfModel,
) -> ReplayReport {
    requests.sort_by_key(|r| (r.arrival_time_us, r.req_id));

    let mut next_arrival_idx = 0usize;
    let mut waiting_submit: VecDeque<TraceRequest> = VecDeque::new();
    let mut in_flight: VecDeque<InFlightStep> = VecDeque::new();
    let mut timings: HashMap<ReqId, ReqTiming> = HashMap::new();

    let mut virtual_time_us: u64 = 0;
    let mut gpu_busy_until_us: u64 = 0;
    let mut completed = 0usize;
    let mut rejected = 0usize;
    let mut total_prompt_tokens = 0u64;
    let mut total_cached_tokens = 0u64;
    let mut steps_executed = 0usize;

    let ranks = spec.ranks.max(1);
    let max_in_flight = engine.scheduler().config().max_in_flight;

    loop {
        while let Some(req) = requests.get(next_arrival_idx) {
            if req.arrival_time_us <= virtual_time_us {
                waiting_submit.push_back(req.clone());
                next_arrival_idx += 1;
            } else {
                break;
            }
        }

        while let Some(req) = waiting_submit.pop_front() {
            let arrival_us = req.arrival_time_us;
            let prompt_len = req.prompt_tokens.len() as u32;
            let req_id = req.req_id;
            match engine.submit(RequestInput {
                req_id,
                prompt_tokens: req.prompt_tokens.clone(),
                max_new_tokens: req.max_new_tokens,
                priority: req.priority,
            }) {
                Ok(_) => {
                    timings.insert(
                        req_id,
                        ReqTiming {
                            arrival_us,
                            prompt_len,
                            first_token_us: None,
                            completion_us: None,
                            emitted_tokens: 0,
                            initial_hit_recorded: false,
                        },
                    );
                }
                Err(ScheduleError::BatchFull) => {
                    waiting_submit.push_front(req);
                    break;
                }
                Err(_) => {
                    rejected += 1;
                }
            }
        }

        while in_flight.len() < max_in_flight && steps_executed < spec.max_steps {
            let active_cnt = engine.live_request_count() as u32;
            if active_cnt == 0 {
                break;
            }
            let intents: Vec<StepIntent> = (0..ranks)
                .map(|rank| StepIntent {
                    rank,
                    mode: StepMode::Prefill,
                    active_requests: active_cnt,
                })
                .collect();

            match engine.step(&intents) {
                Ok(Some(sim_step)) => {
                    steps_executed += 1;
                    for (req_id, _handle, cached_len) in &sim_step.admitted_cached_tokens {
                        if let Some(t) = timings.get_mut(req_id) {
                            if !t.initial_hit_recorded {
                                t.initial_hit_recorded = true;
                                total_prompt_tokens += u64::from(t.prompt_len);
                                total_cached_tokens += u64::from((*cached_len).min(t.prompt_len));
                            }
                        }
                    }

                    let duration_us = match sim_step.step_mode {
                        StepMode::Prefill | StepMode::Mixed => {
                            perf.predict_prefill_us(sim_step.num_tokens, sim_step.cached_tokens)
                        }
                        StepMode::Decode => {
                            perf.predict_decode_us(sim_step.batch_size, sim_step.total_kv_tokens)
                        }
                        StepMode::Idle => 1,
                    }
                    .max(1);

                    let start_us = virtual_time_us.max(gpu_busy_until_us);
                    let finish_us = start_us.saturating_add(duration_us);
                    gpu_busy_until_us = finish_us;

                    in_flight.push_back(InFlightStep {
                        step_id: sim_step.scheduled.header.step_id,
                        ring_slot: sim_step.scheduled.ring_slot,
                        finish_us,
                    });
                }
                Ok(None) | Err(_) => break,
            }
        }

        let next_finish = in_flight.front().map(|s| s.finish_us);
        let next_arrival = requests.get(next_arrival_idx).map(|r| r.arrival_time_us);

        match (next_finish, next_arrival) {
            (Some(fin_us), Some(arr_us)) if arr_us < fin_us => {
                virtual_time_us = virtual_time_us.max(arr_us);
            }
            (Some(fin_us), _) => {
                virtual_time_us = virtual_time_us.max(fin_us);
                let step = in_flight.pop_front().expect("checked Some above");
                let num_entries = match &engine.scheduler().in_flight_slots()[step.ring_slot] {
                    InFlightSlot::InFlight { entries, .. } => entries.len(),
                    InFlightSlot::Free => 0,
                };
                let sampled: Vec<u32> = (0..num_entries)
                    .map(|idx| {
                        let mut tok = ((step.step_id * 131 + idx as u64) % 997) as u32 + 10;
                        if tok == spec.eos_token_id {
                            tok += 1;
                        }
                        tok
                    })
                    .collect();

                if let Ok(outcome) = engine.complete_step(step.step_id, &sampled, 0) {
                    for emission in &outcome.emitted {
                        if let Some(t) = timings.get_mut(&emission.req_id) {
                            if t.first_token_us.is_none() {
                                t.first_token_us = Some(virtual_time_us);
                            }
                            t.emitted_tokens = t.emitted_tokens.saturating_add(1);
                            if emission.finished {
                                t.completion_us = Some(virtual_time_us);
                            }
                        }
                    }
                    for &(req_id, _) in &outcome.finished {
                        completed += 1;
                        if let Some(t) = timings.get_mut(&req_id) {
                            if t.completion_us.is_none() {
                                t.completion_us = Some(virtual_time_us);
                            }
                        }
                    }
                }
            }
            (None, Some(arr_us)) => {
                virtual_time_us = virtual_time_us.max(arr_us);
            }
            (None, None) => {
                if waiting_submit.is_empty() || engine.live_request_count() == 0 {
                    if !waiting_submit.is_empty() && engine.live_request_count() == 0 {
                        // Remaining waiting requests cannot be submitted/scheduled.
                        rejected += waiting_submit.len();
                    }
                    break;
                }
                break;
            }
        }

        if steps_executed >= spec.max_steps && in_flight.is_empty() {
            break;
        }
    }

    let mut ttfts: Vec<u64> = Vec::new();
    let mut decode_time_total = 0u64;
    let mut decode_tokens_total = 0u64;
    let mut output_tokens_total = 0u64;

    for t in timings.values() {
        output_tokens_total = output_tokens_total.saturating_add(u64::from(t.emitted_tokens));
        if let Some(comp_us) = t.completion_us {
            let ttft_base = t.first_token_us.unwrap_or(comp_us);
            ttfts.push(ttft_base.saturating_sub(t.arrival_us));
            if t.emitted_tokens > 1 {
                let first_us = t.first_token_us.unwrap_or(comp_us);
                decode_time_total =
                    decode_time_total.saturating_add(comp_us.saturating_sub(first_us));
                decode_tokens_total =
                    decode_tokens_total.saturating_add(u64::from(t.emitted_tokens - 1));
            }
        }
    }

    ttfts.sort_unstable();
    let mean_ttft_us = if ttfts.is_empty() {
        0
    } else {
        ttfts.iter().sum::<u64>() / (ttfts.len() as u64)
    };
    let p99_ttft_us = if ttfts.is_empty() {
        0
    } else {
        let idx = ((ttfts.len() * 99).div_ceil(100))
            .saturating_sub(1)
            .min(ttfts.len() - 1);
        ttfts[idx]
    };
    let mean_tpot_us = decode_time_total
        .checked_div(decode_tokens_total)
        .unwrap_or(0);
    let prefix_hit_rate = if total_prompt_tokens == 0 {
        0.0
    } else {
        (total_cached_tokens as f64) / (total_prompt_tokens as f64)
    };

    ReplayReport {
        completed,
        rejected,
        mean_ttft_us,
        p99_ttft_us,
        mean_tpot_us,
        prefix_hit_rate,
        leaked_pages: engine.leaked_pages(),
        total_wall_us: virtual_time_us.max(gpu_busy_until_us),
        output_tokens: output_tokens_total,
    }
}
