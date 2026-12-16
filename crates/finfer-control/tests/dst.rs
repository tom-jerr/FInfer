use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::Path;

use finfer_control::cache::{
    unpack_state_op_arg, CacheManager, STATE_OP_BIND_SLOT, STATE_OP_RESTORE_CKPT,
};
use finfer_control::coordinator::{GroupCoordinator, RankAction, StepIntent};
use finfer_control::fsm::{FsmError, FsmEvent, RequestFSM, RequestState};
use finfer_control::scheduler::{
    InFlightSlot, PlanPayload, PlanTarget, RequestInput, ScheduleError, Scheduler, SlotEntry,
};
use finfer_core::abi::{PlanLayout, ABI_VERSION, PLAN_RING_SLOTS};
use finfer_core::config::{RuntimeConfig, StepMode};
use finfer_core::ids::{ReqId, SlotHandle, StateId};
use finfer_core::state::{PrefixReusePolicy, RollbackPolicy, StateKind, StateSpec, StorageSpec};
use finfer_core::sync::{
    CollectiveKind, CollectivePhase, CollectiveSchedule, GroupId, IdlePolicy, SyncRule,
};
use finfer_core::ContractError;
use proptest::prelude::*;

const KV_STATE: StateId = StateId(0);
const GDN_STATE: StateId = StateId(1);
const CONV_STATE: StateId = StateId(2);

struct TestPlanTarget {
    writes: u64,
}

impl TestPlanTarget {
    fn new() -> Self {
        Self { writes: 0 }
    }
}

impl PlanTarget for TestPlanTarget {
    fn write_slot(
        &mut self,
        ring_slot: usize,
        payload: &PlanPayload<'_>,
    ) -> Result<(), ContractError> {
        assert!(ring_slot < PLAN_RING_SLOTS);
        assert_eq!(payload.header.abi_version, ABI_VERSION);
        assert_eq!(
            payload.req_slots.len(),
            payload.header.num_requests as usize
        );
        assert_eq!(
            payload.req_generations.len(),
            payload.header.num_requests as usize
        );
        assert_eq!(payload.q_lens.len(), payload.header.num_requests as usize);
        assert_eq!(payload.seq_lens.len(), payload.header.num_requests as usize);
        assert_eq!(payload.token_ids.len(), payload.header.num_tokens as usize);
        assert_eq!(
            payload.page_delta_req_slots.len(),
            payload.header.num_page_updates as usize
        );
        assert_eq!(
            payload.state_op_codes.len(),
            payload.header.num_state_ops as usize
        );
        let mut bound_pairs: HashSet<(u32, u16)> = HashSet::new();
        for idx in 0..payload.state_op_codes.len() {
            let code = payload.state_op_codes[idx];
            let slot = payload.state_op_slots[idx];
            let (state_id, _) = unpack_state_op_arg(payload.state_op_args[idx]);
            if code == STATE_OP_BIND_SLOT {
                bound_pairs.insert((slot, state_id.0));
            } else if code == STATE_OP_RESTORE_CKPT {
                assert!(
                    bound_pairs.contains(&(slot, state_id.0)),
                    "STATE_OP_RESTORE_CKPT without preceding STATE_OP_BIND_SLOT for slot={slot}, state_id={}",
                    state_id.0
                );
            }
        }
        self.writes += 1;
        Ok(())
    }

    fn write_count(&self) -> u64 {
        self.writes
    }
}

fn make_single_state_config() -> RuntimeConfig {
    let layout = PlanLayout::new_core(1, 4, 64, 64, 16);
    RuntimeConfig {
        layout,
        max_prefill_tokens: 16,
        max_in_flight: PLAN_RING_SLOTS,
        decode_headroom_pages: 1,
        recompute_cost_per_token: 4,
        cost_gate_enabled: true,
        states: vec![StateSpec {
            id: KV_STATE,
            name: "paged_kv".to_string(),
            kind: StateKind::AppendOnly,
            storage: StorageSpec::Paged {
                page_size: 4,
                num_pages: 20,
                bytes_per_page: 512,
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

fn make_hybrid_3state_config() -> RuntimeConfig {
    // 2 FixedSlot states * (BIND_SLOT + RESTORE_CKPT + SAVE_CKPT) * max_batch(6) = 36; use 64 for headroom.
    let layout = PlanLayout::new_core(2, 6, 128, 128, 64);
    RuntimeConfig {
        layout,
        max_prefill_tokens: 24,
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
                    page_size: 8,
                    num_pages: 32,
                    bytes_per_page: 1024,
                },
                rollback: RollbackPolicy::Truncate,
                prefix: PrefixReusePolicy::PageAligned,
                window_size: None,
                ckpt_stride: None,
            },
            StateSpec {
                id: GDN_STATE,
                name: "recurrent_state".to_string(),
                kind: StateKind::Recurrent,
                storage: StorageSpec::FixedSlot {
                    num_slots: 4,
                    bytes_per_slot: 4096,
                    ckpt_slots: 6,
                },
                rollback: RollbackPolicy::CheckpointOrRecompute,
                prefix: PrefixReusePolicy::CheckpointBoundary,
                window_size: None,
                ckpt_stride: Some(8),
            },
            StateSpec {
                id: CONV_STATE,
                name: "window_state".to_string(),
                kind: StateKind::SlidingWindow,
                storage: StorageSpec::FixedSlot {
                    num_slots: 4,
                    bytes_per_slot: 512,
                    ckpt_slots: 6,
                },
                rollback: RollbackPolicy::CheckpointOrRecompute,
                prefix: PrefixReusePolicy::CheckpointBoundary,
                window_size: Some(4),
                ckpt_stride: Some(8),
            },
        ],
        sync_rule: SyncRule::default(),
        runtime_generation: 1,
        decode_verify_width: 1,
    }
}

fn build_prompt(prefix_group: u8, prompt_len: u8) -> Vec<u32> {
    if prompt_len == 0 {
        return Vec::new();
    }
    let len = usize::from(prompt_len);
    let prefix_seed = u32::from(prefix_group % 4) * 1000;
    let shared_len = len.min(16);
    let mut tokens = Vec::with_capacity(len);
    for i in 0..shared_len {
        tokens.push(prefix_seed + (i as u32) + 1);
    }
    for i in shared_len..len {
        tokens.push(5000 + u32::from(prefix_group) * 100 + (i as u32));
    }
    tokens
}

#[derive(Debug, Clone)]
enum DstOp {
    Submit {
        prefix_group: u8,
        prompt_len: u8,
        max_new_tokens: u8,
        priority: u8,
    },
    ScheduleStep,
    CompleteStep {
        step_pick: u8,
        eos_mask: u64,
        simultaneous_cancel_and_eos: bool,
    },
    Cancel {
        handle_pick: u8,
        use_retired: bool,
    },
    Preempt {
        handle_pick: u8,
    },
    SaveCheckpoint {
        handle_pick: u8,
        pos_mul: u8,
    },
    AgreeEpoch {
        idle_mask: u8,
        policy_idx: u8,
    },
}

fn arb_dst_op() -> impl Strategy<Value = DstOp> {
    prop_oneof![
        4 => (
            any::<u8>(),
            prop_oneof![1 => Just(0u8), 5 => 4u8..=40u8],
            0u8..=10u8,
            0u8..=3u8
        ).prop_map(|(prefix_group, prompt_len, max_new_tokens, priority)| DstOp::Submit {
            prefix_group,
            prompt_len,
            max_new_tokens,
            priority,
        }),
        6 => Just(DstOp::ScheduleStep),
        5 => (any::<u8>(), any::<u64>(), any::<bool>()).prop_map(
            |(step_pick, eos_mask, simultaneous_cancel_and_eos)| DstOp::CompleteStep {
                step_pick,
                eos_mask,
                simultaneous_cancel_and_eos,
            }
        ),
        2 => (any::<u8>(), any::<bool>()).prop_map(|(handle_pick, use_retired)| DstOp::Cancel {
            handle_pick,
            use_retired,
        }),
        2 => any::<u8>().prop_map(|handle_pick| DstOp::Preempt { handle_pick }),
        2 => (any::<u8>(), 0u8..=6u8).prop_map(|(handle_pick, pos_mul)| DstOp::SaveCheckpoint {
            handle_pick,
            pos_mul,
        }),
        2 => (any::<u8>(), 0u8..=3u8).prop_map(|(idle_mask, policy_idx)| DstOp::AgreeEpoch {
            idle_mask,
            policy_idx,
        }),
    ]
}

fn arb_fsm_event() -> impl Strategy<Value = FsmEvent> {
    prop_oneof![
        Just(FsmEvent::Admit),
        Just(FsmEvent::Reject),
        Just(FsmEvent::StartPrefill),
        Just(FsmEvent::StartDecode),
        Just(FsmEvent::Preempt),
        Just(FsmEvent::Requeue),
        Just(FsmEvent::Finish),
        Just(FsmEvent::Cancel),
    ]
}

fn expected_fsm_transition(state: RequestState, event: FsmEvent) -> Option<RequestState> {
    match (state, event) {
        (RequestState::Queued, FsmEvent::Admit) => Some(RequestState::Admitted),
        (RequestState::Queued, FsmEvent::Reject) => Some(RequestState::Rejected),
        (RequestState::Queued, FsmEvent::Cancel) => Some(RequestState::Cancelled),
        (RequestState::Admitted, FsmEvent::StartPrefill) => Some(RequestState::Prefilling),
        (RequestState::Admitted, FsmEvent::Cancel) => Some(RequestState::Cancelled),
        (RequestState::Prefilling, FsmEvent::StartDecode) => Some(RequestState::Decoding),
        (RequestState::Prefilling, FsmEvent::Preempt) => Some(RequestState::Preempted),
        (RequestState::Prefilling, FsmEvent::Finish) => Some(RequestState::Finished),
        (RequestState::Prefilling, FsmEvent::Cancel) => Some(RequestState::Cancelled),
        (RequestState::Decoding, FsmEvent::Preempt) => Some(RequestState::Preempted),
        (RequestState::Decoding, FsmEvent::Finish) => Some(RequestState::Finished),
        (RequestState::Decoding, FsmEvent::Cancel) => Some(RequestState::Cancelled),
        (RequestState::Preempted, FsmEvent::Requeue) => Some(RequestState::Queued),
        (RequestState::Preempted, FsmEvent::Cancel) => Some(RequestState::Cancelled),
        _ => None,
    }
}

fn assert_pool_invariants(cache: &CacheManager) {
    for spec in cache.specs() {
        match spec.storage {
            StorageSpec::Paged { num_pages, .. } => {
                let free = cache.free_pages(spec.id).expect("paged free");
                let evictable = cache.evictable_pages(spec.id).expect("paged evictable");
                let active = cache.active_pages(spec.id).expect("paged active");
                let total = cache.total_pages(spec.id).expect("paged total");
                assert_eq!(total, num_pages);
                assert_eq!(free + evictable + active, total);
                assert_eq!(cache.available_pages(spec.id), Some(free + evictable));
            }
            StorageSpec::FixedSlot {
                num_slots,
                ckpt_slots,
                ..
            } => {
                let free = cache.free_slots(spec.id).expect("fixed free");
                let active = cache.active_slots(spec.id).expect("fixed active");
                assert_eq!(free + active, num_slots);
                let free_ckpt = cache.free_ckpt_slots(spec.id).expect("ckpt free");
                let pinned_ckpt = cache.pinned_ckpt_slots(spec.id).expect("ckpt pinned");
                assert!(free_ckpt <= ckpt_slots);
                assert!(pinned_ckpt <= ckpt_slots);
            }
        }
    }
}

fn active_in_flight_entries(
    scheduler: &Scheduler<CacheManager>,
    step_id: u64,
) -> Option<Vec<SlotEntry>> {
    scheduler
        .in_flight_slots()
        .iter()
        .find_map(|slot| match slot {
            InFlightSlot::InFlight {
                step_id: id,
                entries,
                ..
            } if *id == step_id => Some(entries.clone()),
            _ => None,
        })
}

fn run_dst_sequence(config: RuntimeConfig, ops: Vec<DstOp>) {
    let cache = CacheManager::try_new(config.states.clone(), config.cost_gate_enabled)
        .expect("valid cache config");
    let mut scheduler = Scheduler::try_new(config, cache).expect("valid scheduler config");
    let mut coordinator = GroupCoordinator::new();
    let mut target = TestPlanTarget::new();

    let mut next_req_id: u64 = 1;
    let mut live_handles: Vec<SlotHandle> = Vec::new();
    let mut live_set: HashSet<SlotHandle> = HashSet::new();
    let mut retired_handles: Vec<SlotHandle> = Vec::new();
    let mut in_flight_steps: VecDeque<(u64, usize, Vec<SlotEntry>)> = VecDeque::new();
    let mut sampled_seq: u32 = 100;

    for op in ops {
        match op {
            DstOp::Submit {
                prefix_group,
                prompt_len,
                max_new_tokens,
                priority,
            } => {
                let req_id = ReqId(next_req_id);
                next_req_id += 1;
                let prompt_tokens = build_prompt(prefix_group, prompt_len);
                let writes_before = target.write_count();
                let res = scheduler.submit(RequestInput {
                    req_id,
                    prompt_tokens: prompt_tokens.clone(),
                    max_new_tokens: u32::from(max_new_tokens),
                    priority,
                });
                assert_eq!(target.write_count(), writes_before);

                if prompt_tokens.is_empty() {
                    assert!(matches!(res, Err(ScheduleError::InvalidRequest(_))));
                } else if live_handles.len() >= scheduler.config().layout.max_batch as usize {
                    assert!(matches!(res, Err(ScheduleError::BatchFull)));
                } else {
                    let handle = res.expect("valid submit within batch capacity");
                    assert_eq!(scheduler.request_state(handle), Some(RequestState::Queued));
                    assert!(!live_set.contains(&handle));
                    live_handles.push(handle);
                    live_set.insert(handle);
                }
            }
            DstOp::ScheduleStep => {
                let writes_before = target.write_count();
                let epoch = coordinator.next_epoch();
                let res = scheduler
                    .schedule_step(epoch, &mut target)
                    .expect("schedule_step must not fail with well-sized layout");
                if let Some(step) = res {
                    assert_eq!(target.write_count(), writes_before + 1);
                    let entries = active_in_flight_entries(&scheduler, step.header.step_id)
                        .expect("scheduled step must be recorded in_flight_slots");
                    assert_eq!(entries.len(), step.header.num_requests as usize);
                    for e in &entries {
                        let expected_state = if e.was_prefill {
                            RequestState::Prefilling
                        } else {
                            RequestState::Decoding
                        };
                        assert_eq!(scheduler.request_state(e.handle), Some(expected_state));
                    }
                    in_flight_steps.push_back((step.header.step_id, step.ring_slot, entries));
                } else {
                    assert_eq!(target.write_count(), writes_before);
                }
            }
            DstOp::CompleteStep {
                step_pick,
                eos_mask,
                simultaneous_cancel_and_eos,
            } => {
                if in_flight_steps.is_empty() {
                    let err = scheduler.complete_step(999_999, &[], 0).unwrap_err();
                    assert!(matches!(err, ScheduleError::UnknownStep(999_999)));
                } else {
                    let idx = usize::from(step_pick) % in_flight_steps.len();
                    let (step_id, ring_slot, entries) =
                        in_flight_steps.remove(idx).expect("valid index");

                    let mut sim_cancel_target: Option<(usize, SlotHandle)> = None;
                    let mut effective_eos = eos_mask;
                    if simultaneous_cancel_and_eos {
                        if let Some((e_idx, e)) = entries
                            .iter()
                            .enumerate()
                            .find(|(_, e)| live_set.contains(&e.handle))
                        {
                            scheduler
                                .cancel(e.handle)
                                .expect("live in-flight handle cancel must succeed");
                            live_set.remove(&e.handle);
                            live_handles.retain(|h| *h != e.handle);
                            retired_handles.push(e.handle);
                            sim_cancel_target = Some((e_idx, e.handle));
                            effective_eos |= 1u64 << e_idx;
                        }
                    }

                    let mut sampled = Vec::with_capacity(entries.len());
                    for _ in &entries {
                        sampled.push(sampled_seq);
                        sampled_seq = sampled_seq.wrapping_add(1);
                    }

                    let outcome = scheduler
                        .complete_step(step_id, &sampled, effective_eos)
                        .expect("complete_step must succeed");
                    assert_eq!(outcome.step_id, step_id);
                    assert!(matches!(
                        scheduler.in_flight_slots()[ring_slot],
                        InFlightSlot::Free
                    ));

                    if let Some((_, cancelled_handle)) = sim_cancel_target {
                        assert!(outcome
                            .cancelled
                            .iter()
                            .any(|&(_, h)| h == cancelled_handle));
                        assert!(!outcome.finished.iter().any(|&(_, h)| h == cancelled_handle));
                        assert!(!outcome
                            .emitted
                            .iter()
                            .any(|em| em.handle == cancelled_handle));
                    }

                    for &(_, fin_h) in &outcome.finished {
                        assert_eq!(scheduler.request_state(fin_h), None);
                        if live_set.remove(&fin_h) {
                            live_handles.retain(|h| *h != fin_h);
                            retired_handles.push(fin_h);
                        }
                    }
                    for &(_, can_h) in &outcome.cancelled {
                        assert_eq!(scheduler.request_state(can_h), None);
                        assert!(!live_set.contains(&can_h));
                    }
                    for em in &outcome.emitted {
                        if !em.finished {
                            assert_eq!(
                                scheduler.request_state(em.handle),
                                Some(RequestState::Decoding)
                            );
                        }
                    }
                }
            }
            DstOp::Cancel {
                handle_pick,
                use_retired,
            } => {
                if use_retired && !retired_handles.is_empty() {
                    let h = retired_handles[usize::from(handle_pick) % retired_handles.len()];
                    let err = scheduler.cancel(h).unwrap_err();
                    assert!(matches!(err, ScheduleError::InvalidSlotHandle(bad) if bad == h));
                } else if !live_handles.is_empty() {
                    let idx = usize::from(handle_pick) % live_handles.len();
                    let h = live_handles.remove(idx);
                    live_set.remove(&h);
                    scheduler.cancel(h).expect("cancel live handle");
                    assert_eq!(scheduler.request_state(h), None);
                    retired_handles.push(h);
                }
            }
            DstOp::Preempt { handle_pick } => {
                if !live_handles.is_empty() {
                    let h = live_handles[usize::from(handle_pick) % live_handles.len()];
                    let prev_state = scheduler.request_state(h).expect("live handle has state");
                    let is_in_flight = in_flight_steps
                        .iter()
                        .any(|(_, _, entries)| entries.iter().any(|e| e.handle == h));
                    let res = scheduler.preempt(h);
                    if is_in_flight {
                        assert!(
                            matches!(res, Err(ScheduleError::RequestInFlight(bad)) if bad == h)
                        );
                    } else if matches!(
                        prev_state,
                        RequestState::Prefilling | RequestState::Decoding
                    ) {
                        res.expect("preempt Prefilling|Decoding non-in-flight");
                        assert_eq!(scheduler.request_state(h), Some(RequestState::Queued));
                    } else {
                        assert!(matches!(res, Err(ScheduleError::Fsm(_))));
                        assert_eq!(scheduler.request_state(h), Some(prev_state));
                    }
                }
            }
            DstOp::SaveCheckpoint {
                handle_pick,
                pos_mul,
            } => {
                if !live_handles.is_empty() {
                    let h = live_handles[usize::from(handle_pick) % live_handles.len()];
                    let pos = u32::from(pos_mul) * 8;
                    let _ = scheduler.cache_mut().maybe_save_checkpoint(h, pos);
                }
            }
            DstOp::AgreeEpoch {
                idle_mask,
                policy_idx,
            } => {
                let policy = match policy_idx % 4 {
                    0 => IdlePolicy::SkipWhenGroupIdle,
                    1 => IdlePolicy::ParticipateWithZeroCount,
                    2 => IdlePolicy::ParticipateWithDummyBatch,
                    _ => IdlePolicy::ParticipateWithPadding,
                };
                let schedule = CollectiveSchedule {
                    schedule_id: 1,
                    idle_policy: policy,
                    phases: vec![CollectivePhase {
                        group_id: GroupId(0),
                        op: CollectiveKind::AllReduce,
                        order: 0,
                    }],
                };
                let intents: Vec<StepIntent> = (0u16..4)
                    .map(|r| {
                        let is_idle = (idle_mask & (1 << r)) != 0;
                        StepIntent {
                            rank: r,
                            mode: if is_idle {
                                StepMode::Idle
                            } else {
                                StepMode::Decode
                            },
                            active_requests: if is_idle { 0 } else { 1 },
                        }
                    })
                    .collect();
                let any_idle = intents
                    .iter()
                    .any(|i| i.mode == StepMode::Idle || i.active_requests == 0);
                let all_idle = intents
                    .iter()
                    .all(|i| i.mode == StepMode::Idle || i.active_requests == 0);
                let prev_epoch = coordinator.next_epoch();
                let decision = coordinator.agree_epoch(&schedule, &intents);
                if matches!(policy, IdlePolicy::SkipWhenGroupIdle) && any_idle && !all_idle {
                    assert!(matches!(
                        decision,
                        Err(ContractError::PartialGroupIdleSkip { schedule_id: 1 })
                    ));
                    assert_eq!(coordinator.next_epoch(), prev_epoch);
                } else {
                    let dec = decision.expect("valid epoch agreement");
                    assert_eq!(dec.collective_epoch, prev_epoch);
                    assert_eq!(coordinator.next_epoch(), prev_epoch + 1);
                    assert_eq!(dec.actions.len(), 4);
                    for (idx, action) in dec.actions.iter().enumerate() {
                        assert_eq!(action.rank(), idx as u16);
                        if intents[idx].active_requests == 0 {
                            assert!(!matches!(action, RankAction::Active { .. }));
                        } else {
                            assert!(matches!(action, RankAction::Active { .. }));
                        }
                    }
                }
            }
        }

        assert_pool_invariants(scheduler.cache());
    }

    // Drain phase: complete all remaining in-flight steps and run remaining live requests to completion.
    let mut drain_iters = 0usize;
    while !live_handles.is_empty() || !in_flight_steps.is_empty() {
        drain_iters += 1;
        assert!(
            drain_iters < 4096,
            "drain loop exceeded iteration budget (live={}, in_flight={})",
            live_handles.len(),
            in_flight_steps.len()
        );

        while let Some((step_id, _, entries)) = in_flight_steps.pop_front() {
            let sampled: Vec<u32> = (0..entries.len()).map(|i| 900 + i as u32).collect();
            let outcome = scheduler
                .complete_step(step_id, &sampled, 0)
                .expect("drain complete_step");
            for &(_, fin_h) in &outcome.finished {
                if live_set.remove(&fin_h) {
                    live_handles.retain(|h| *h != fin_h);
                    retired_handles.push(fin_h);
                }
            }
        }

        if live_handles.is_empty() {
            break;
        }

        let epoch = coordinator.next_epoch();
        match scheduler.schedule_step(epoch, &mut target) {
            Ok(Some(step)) => {
                let entries = active_in_flight_entries(&scheduler, step.header.step_id)
                    .expect("drain in-flight entries");
                in_flight_steps.push_back((step.header.step_id, step.ring_slot, entries));
            }
            Ok(None) => {
                // If a single request cannot fit even alone, cancel one request to guarantee termination.
                if let Some(h) = live_handles.pop() {
                    live_set.remove(&h);
                    scheduler.cancel(h).expect("cancel unschedulable request");
                    retired_handles.push(h);
                }
            }
            Err(e) => panic!("unexpected schedule_step error during drain: {e}"),
        }
    }

    // Final terminal leak & ABA assertions.
    assert_pool_invariants(scheduler.cache());
    assert_eq!(scheduler.cache().active_request_count(), 0);
    assert_eq!(scheduler.cache().leaked_pages(), 0);
    assert!(scheduler
        .in_flight_slots()
        .iter()
        .all(|s| matches!(s, InFlightSlot::Free)));

    for spec in scheduler.cache().specs() {
        match spec.storage {
            StorageSpec::Paged { num_pages, .. } => {
                assert_eq!(scheduler.cache().active_pages(spec.id), Some(0));
                let free = scheduler.cache().free_pages(spec.id).unwrap();
                let evictable = scheduler.cache().evictable_pages(spec.id).unwrap();
                assert_eq!(free + evictable, num_pages);
            }
            StorageSpec::FixedSlot { num_slots, .. } => {
                assert_eq!(scheduler.cache().active_slots(spec.id), Some(0));
                assert_eq!(scheduler.cache().free_slots(spec.id), Some(num_slots));
                assert_eq!(scheduler.cache().pinned_ckpt_slots(spec.id), Some(0));
            }
        }
    }

    // Verify ABA safety: every retired handle remains rejected even if SlotId was reused.
    let seen_retired: HashSet<SlotHandle> = retired_handles.into_iter().collect();
    for stale in seen_retired {
        assert_eq!(scheduler.request_state(stale), None);
        assert!(matches!(
            scheduler.cancel(stale),
            Err(ScheduleError::InvalidSlotHandle(h)) if h == stale
        ));
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 1024,
        .. ProptestConfig::default()
    })]

    #[test]
    fn proptest_fsm_transitions_1024_cases(events in prop::collection::vec(arb_fsm_event(), 1..40)) {
        let mut fsm = RequestFSM::new();
        assert_eq!(fsm.state(), RequestState::Queued);

        for ev in events {
            let before = fsm.state();
            let res = fsm.transition(ev);
            match expected_fsm_transition(before, ev) {
                Some(expected_next) => {
                    prop_assert_eq!(res, Ok(expected_next));
                    prop_assert_eq!(fsm.state(), expected_next);
                }
                None => {
                    prop_assert_eq!(res, Err(FsmError::InvalidTransition { from: before, event: ev }));
                    prop_assert_eq!(fsm.state(), before);
                }
            }
            if before.is_terminal() {
                prop_assert!(res.is_err());
                prop_assert!(fsm.is_terminal());
            }
        }
    }

    #[test]
    fn proptest_single_state_dst_1024_cases(ops in prop::collection::vec(arb_dst_op(), 1..48)) {
        run_dst_sequence(make_single_state_config(), ops);
    }

    #[test]
    fn proptest_hybrid_3state_dst_1024_cases(ops in prop::collection::vec(arb_dst_op(), 1..48)) {
        run_dst_sequence(make_hybrid_3state_config(), ops);
    }
}

fn collect_rs_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    let entries = fs::read_dir(dir).expect("read_dir");
    for entry in entries {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

#[test]
fn finfer_core_and_control_src_contain_zero_model_or_backend_tokens() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src_dirs = [
        manifest_dir.join("src"),
        manifest_dir.join("../finfer-core/src"),
    ];
    let forbidden = ["qwen", "deepseek", "llama", "kv_indptr", "flashinfer"];

    let mut files = Vec::new();
    for dir in &src_dirs {
        assert!(dir.exists(), "expected src dir {}", dir.display());
        collect_rs_files(dir, &mut files);
    }
    assert!(!files.is_empty());

    let mut checked_paths: HashMap<String, usize> = HashMap::new();
    for path in files {
        let content = fs::read_to_string(&path).expect("read source file");
        let lower = content.to_ascii_lowercase();
        for token in forbidden {
            assert!(
                !lower.contains(token),
                "forbidden token '{token}' found in {}",
                path.display()
            );
        }
        checked_paths.insert(path.display().to_string(), content.len());
    }
    assert!(checked_paths.len() >= 10);
}
