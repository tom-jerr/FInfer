use std::collections::HashMap;

use finfer_control::coordinator::{EpochDecision, GroupCoordinator, RankAction, StepIntent};
use finfer_control::fsm::{FsmError, FsmEvent, RequestFSM, RequestState};
use finfer_control::scheduler::{
    CacheError, CachePort, DecodeCompletion, InFlightSlot, PageDelta, PlanPayload, PlanTarget,
    RequestInput, ScheduleError, Scheduler, SlotEntry, StepCachePlan, StepReserveItem,
};
use finfer_core::abi::{PlanFlags, PlanHeader, PlanLayout, ABI_VERSION, PLAN_RING_SLOTS};
use finfer_core::config::{RuntimeConfig, StepMode};
use finfer_core::ids::{Generation, ReqId, SlotHandle, SlotId};
use finfer_core::state::RestorePlan;
use finfer_core::sync::{
    CollectiveKind, CollectivePhase, CollectiveSchedule, GroupId, IdlePolicy, SyncRule,
};
use finfer_core::ContractError;

struct RecordingTarget {
    writes: u64,
    last_slot: Option<usize>,
    last_header: Option<PlanHeader>,
    last_req_slots: Vec<u32>,
    last_req_generations: Vec<u32>,
    last_q_lens: Vec<u32>,
    last_seq_lens: Vec<u32>,
    last_token_ids: Vec<u32>,
    last_page_deltas: Vec<(u32, u32, u32)>,
}

impl RecordingTarget {
    fn new() -> Self {
        Self {
            writes: 0,
            last_slot: None,
            last_header: None,
            last_req_slots: Vec::new(),
            last_req_generations: Vec::new(),
            last_q_lens: Vec::new(),
            last_seq_lens: Vec::new(),
            last_token_ids: Vec::new(),
            last_page_deltas: Vec::new(),
        }
    }
}

impl PlanTarget for RecordingTarget {
    fn write_slot(
        &mut self,
        ring_slot: usize,
        payload: &PlanPayload<'_>,
    ) -> Result<(), ContractError> {
        self.writes += 1;
        self.last_slot = Some(ring_slot);
        self.last_header = Some(*payload.header);
        self.last_req_slots = payload.req_slots.to_vec();
        self.last_req_generations = payload.req_generations.to_vec();
        self.last_q_lens = payload.q_lens.to_vec();
        self.last_seq_lens = payload.seq_lens.to_vec();
        self.last_token_ids = payload.token_ids.to_vec();
        self.last_page_deltas = payload
            .page_delta_req_slots
            .iter()
            .zip(payload.page_delta_logical_pages.iter())
            .zip(payload.page_delta_physical_pages.iter())
            .map(|((&s, &l), &p)| (s, l, p))
            .collect();
        Ok(())
    }

    fn write_count(&self) -> u64 {
        self.writes
    }
}

struct FailingTarget {
    writes: u64,
}

impl FailingTarget {
    fn new() -> Self {
        Self { writes: 0 }
    }
}

impl PlanTarget for FailingTarget {
    fn write_slot(
        &mut self,
        _ring_slot: usize,
        _payload: &PlanPayload<'_>,
    ) -> Result<(), ContractError> {
        Err(ContractError::OutOfBounds {
            field: "mock",
            offset: 0,
            len_bytes: 4,
            slot_bytes: 0,
        })
    }

    fn write_count(&self) -> u64 {
        self.writes
    }
}

struct MockCache {
    page_size: u32,
    total_pages: u32,
    free_pages: Vec<u32>,
    req_pages: HashMap<SlotHandle, Vec<u32>>,
    release_counts: HashMap<SlotHandle, u32>,
    prefix_match_len: u32,
    commit_calls: Vec<(SlotHandle, u32, Vec<u32>)>,
    trim_calls: Vec<(SlotHandle, u32)>,
}

impl MockCache {
    fn new(page_size: u32, total_pages: u32) -> Self {
        Self {
            page_size,
            total_pages,
            free_pages: (0..total_pages).rev().collect(),
            req_pages: HashMap::new(),
            release_counts: HashMap::new(),
            prefix_match_len: 0,
            commit_calls: Vec::new(),
            trim_calls: Vec::new(),
        }
    }

    fn last_commit(&self) -> Option<&(SlotHandle, u32, Vec<u32>)> {
        self.commit_calls.last()
    }

    fn free_page_count(&self) -> u32 {
        self.free_pages.len() as u32
    }

    fn active_page_count(&self) -> u32 {
        self.req_pages.values().map(|v| v.len() as u32).sum()
    }

    fn release_count(&self, handle: SlotHandle) -> u32 {
        *self.release_counts.get(&handle).unwrap_or(&0)
    }

    fn set_free_limit(&mut self, keep_free: usize) {
        self.free_pages.truncate(keep_free);
    }

    fn restore_free_capacity(&mut self) {
        let mut used = vec![false; self.total_pages as usize];
        for pages in self.req_pages.values() {
            for &p in pages {
                used[p as usize] = true;
            }
        }
        self.free_pages.clear();
        for p in (0..self.total_pages).rev() {
            if !used[p as usize] {
                self.free_pages.push(p);
            }
        }
    }
}

impl CachePort for MockCache {
    fn match_prefix(&mut self, tokens: &[u32], recompute_cost_per_token: u64) -> RestorePlan {
        let matched = self.prefix_match_len.min(tokens.len() as u32);
        RestorePlan {
            matched_tokens: matched,
            resume_position: matched,
            restore_ops: 0,
            recompute_from: matched,
            estimated_reuse_cost: 0,
            estimated_recompute_cost: (tokens.len() as u64)
                .saturating_mul(recompute_cost_per_token),
        }
    }

    fn match_prefix_bounded(
        &mut self,
        tokens: &[u32],
        recompute_cost_per_token: u64,
        max_resume_pos: u32,
    ) -> RestorePlan {
        let mut plan = self.match_prefix(tokens, recompute_cost_per_token);
        if plan.resume_position > max_resume_pos {
            let aligned = (max_resume_pos / self.page_size) * self.page_size;
            plan.resume_position = aligned;
            plan.recompute_from = aligned;
        }
        plan
    }

    fn bind_prefix(
        &mut self,
        handle: SlotHandle,
        _tokens: &[u32],
        resume_pos: u32,
    ) -> Result<Vec<PageDelta>, CacheError> {
        let needed_pages = if resume_pos == 0 {
            0
        } else {
            resume_pos.div_ceil(self.page_size)
        };
        if (self.free_pages.len() as u32) < needed_pages {
            return Err(CacheError::OutOfMemory {
                needed: needed_pages,
                available: self.free_pages.len() as u32,
            });
        }
        let mut deltas = Vec::with_capacity(needed_pages as usize);
        let entry = self.req_pages.entry(handle).or_default();
        for logical in 0..needed_pages {
            let physical = self.free_pages.pop().expect("checked length");
            entry.push(physical);
            deltas.push(PageDelta {
                slot: handle.slot,
                logical_page: logical,
                physical_page: physical,
            });
        }
        Ok(deltas)
    }

    fn reserve_step(
        &mut self,
        items: &[StepReserveItem],
        decode_headroom_pages: u32,
    ) -> Result<StepCachePlan, CacheError> {
        let mut per_item_needed = Vec::with_capacity(items.len());
        let mut total_needed: u32 = 0;
        let mut has_new_admission = false;

        for item in items {
            if item.is_new_admission {
                has_new_admission = true;
            }
            let old_pages = if item.prev_seq_len == 0 {
                0
            } else {
                item.prev_seq_len.div_ceil(self.page_size)
            };
            let new_pages = if item.new_seq_len == 0 {
                0
            } else {
                item.new_seq_len.div_ceil(self.page_size)
            };
            let add = new_pages.saturating_sub(old_pages);
            total_needed = total_needed.saturating_add(add);
            per_item_needed.push((item.handle, old_pages, add));
        }

        let required_available = if has_new_admission {
            total_needed.saturating_add(decode_headroom_pages)
        } else {
            total_needed
        };

        let available = self.free_pages.len() as u32;
        if available < required_available {
            return Err(CacheError::OutOfMemory {
                needed: required_available,
                available,
            });
        }

        let mut page_deltas = Vec::with_capacity(total_needed as usize);
        for (handle, old_pages, add) in per_item_needed {
            let pages = self.req_pages.entry(handle).or_default();
            for offset in 0..add {
                let physical = self.free_pages.pop().expect("checked available");
                pages.push(physical);
                page_deltas.push(PageDelta {
                    slot: handle.slot,
                    logical_page: old_pages + offset,
                    physical_page: physical,
                });
            }
        }

        Ok(StepCachePlan {
            page_deltas,
            state_ops: Vec::new(),
        })
    }

    fn rollback_step(&mut self, items: &[StepReserveItem], plan: &StepCachePlan) {
        for delta in &plan.page_deltas {
            if let Some(item) = items.iter().find(|i| i.handle.slot == delta.slot) {
                if let Some(pages) = self.req_pages.get_mut(&item.handle) {
                    if let Some(pos) = pages.iter().position(|&p| p == delta.physical_page) {
                        pages.remove(pos);
                        self.free_pages.push(delta.physical_page);
                    }
                }
            }
        }
    }

    fn commit_step(&mut self, handle: SlotHandle, committed_len: u32, step_tokens: &[u32]) {
        self.commit_calls
            .push((handle, committed_len, step_tokens.to_vec()));
    }

    fn trim_uncommitted(&mut self, handle: SlotHandle, committed_len: u32) {
        self.trim_calls.push((handle, committed_len));
        let target = committed_len.div_ceil(self.page_size) as usize;
        let mut freed = Vec::new();
        if let Some(pages) = self.req_pages.get_mut(&handle) {
            while pages.len() > target {
                freed.push(pages.pop().expect("len > target"));
            }
        }
        self.free_pages.extend(freed);
    }

    fn release_request(&mut self, handle: SlotHandle) {
        *self.release_counts.entry(handle).or_insert(0) += 1;
        if let Some(pages) = self.req_pages.remove(&handle) {
            self.free_pages.extend(pages);
        }
    }
}

fn test_config(max_batch: u32, max_prefill_tokens: u32, max_in_flight: usize) -> RuntimeConfig {
    RuntimeConfig {
        layout: PlanLayout::new_core(0, max_batch, 512, 64, 16),
        max_prefill_tokens,
        max_in_flight,
        decode_headroom_pages: 0,
        recompute_cost_per_token: 10,
        cost_gate_enabled: true,
        states: Vec::new(),
        sync_rule: SyncRule::default(),
        runtime_generation: 7,
        decode_verify_width: 1,
    }
}

fn test_config_with_width(
    max_batch: u32,
    max_prefill_tokens: u32,
    max_in_flight: usize,
    width: u32,
) -> RuntimeConfig {
    let mut cfg = test_config(max_batch, max_prefill_tokens, max_in_flight);
    cfg.decode_verify_width = width;
    let max_tokens = max_prefill_tokens.max(max_batch * width);
    cfg.layout = PlanLayout::new_core(1, max_batch, max_tokens, 16, 0);
    cfg
}

#[test]
fn fsm_transitions_legal_and_illegal() {
    // 1. Standard completion lifecycle
    let mut fsm = RequestFSM::new();
    assert_eq!(fsm.state(), RequestState::Queued);
    assert_eq!(fsm.transition(FsmEvent::Admit), Ok(RequestState::Admitted));
    assert_eq!(
        fsm.transition(FsmEvent::StartPrefill),
        Ok(RequestState::Prefilling)
    );
    assert_eq!(
        fsm.transition(FsmEvent::StartDecode),
        Ok(RequestState::Decoding)
    );
    assert_eq!(fsm.transition(FsmEvent::Finish), Ok(RequestState::Finished));
    assert!(fsm.is_terminal());

    // 2. Preemption lifecycle: Decoding -> Preempted -> Queued -> Admitted
    let mut preempted = RequestFSM::new();
    assert_eq!(
        preempted.transition(FsmEvent::Admit),
        Ok(RequestState::Admitted)
    );
    assert_eq!(
        preempted.transition(FsmEvent::StartPrefill),
        Ok(RequestState::Prefilling)
    );
    assert_eq!(
        preempted.transition(FsmEvent::StartDecode),
        Ok(RequestState::Decoding)
    );
    assert_eq!(
        preempted.transition(FsmEvent::Preempt),
        Ok(RequestState::Preempted)
    );
    assert_eq!(
        preempted.transition(FsmEvent::Requeue),
        Ok(RequestState::Queued)
    );
    assert_eq!(
        preempted.transition(FsmEvent::Admit),
        Ok(RequestState::Admitted)
    );
    assert_eq!(
        preempted.transition(FsmEvent::StartPrefill),
        Ok(RequestState::Prefilling)
    );
    assert_eq!(
        preempted.transition(FsmEvent::Finish),
        Ok(RequestState::Finished)
    );

    // 3. Prefill preemption & cancellations
    let mut prefill_preempt = RequestFSM::new();
    prefill_preempt.transition(FsmEvent::Admit).unwrap();
    prefill_preempt.transition(FsmEvent::StartPrefill).unwrap();
    assert_eq!(
        prefill_preempt.transition(FsmEvent::Preempt),
        Ok(RequestState::Preempted)
    );
    assert_eq!(
        prefill_preempt.transition(FsmEvent::Cancel),
        Ok(RequestState::Cancelled)
    );
    assert!(prefill_preempt.is_terminal());

    // 4. Reject from Queued
    let mut rejected = RequestFSM::new();
    assert_eq!(
        rejected.transition(FsmEvent::Reject),
        Ok(RequestState::Rejected)
    );
    assert!(rejected.is_terminal());

    // 5. Illegal transitions leave state untouched
    let mut illegal = RequestFSM::new();
    assert_eq!(
        illegal.transition(FsmEvent::StartDecode),
        Err(FsmError::InvalidTransition {
            from: RequestState::Queued,
            event: FsmEvent::StartDecode,
        })
    );
    assert_eq!(illegal.state(), RequestState::Queued);
    assert!(illegal.transition(FsmEvent::Finish).is_err());
    assert!(illegal.transition(FsmEvent::Preempt).is_err());
    assert!(illegal.transition(FsmEvent::Requeue).is_err());

    illegal.transition(FsmEvent::Admit).unwrap();
    assert!(illegal.transition(FsmEvent::StartDecode).is_err());
    assert!(illegal.transition(FsmEvent::Finish).is_err());
    assert_eq!(illegal.state(), RequestState::Admitted);

    // Terminal states accept no events
    for terminal_event in [
        FsmEvent::Admit,
        FsmEvent::Reject,
        FsmEvent::StartPrefill,
        FsmEvent::StartDecode,
        FsmEvent::Preempt,
        FsmEvent::Requeue,
        FsmEvent::Finish,
        FsmEvent::Cancel,
    ] {
        assert!(fsm.transition(terminal_event).is_err());
        assert!(rejected.transition(terminal_event).is_err());
        assert!(prefill_preempt.transition(terminal_event).is_err());
    }
}

#[test]
fn upfront_rejection_writes_zero_plan_bytes_and_leaves_ring_free() {
    let mut cfg = test_config(4, 64, 1);
    cfg.decode_headroom_pages = 2;
    // Total pages = 3, but request needs 2 pages + 2 headroom = 4 pages.
    let cache = MockCache::new(16, 3);
    let mut sched = Scheduler::new(cfg, cache);
    let mut target = RecordingTarget::new();

    let h = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: (1..=20).collect(),
            max_new_tokens: 4,
            priority: 1,
        })
        .unwrap();

    let step = sched.schedule_step(0, &mut target).unwrap();
    assert!(step.is_none());
    assert_eq!(target.write_count(), 0);
    assert!(sched
        .in_flight_slots()
        .iter()
        .all(|s| matches!(s, InFlightSlot::Free)));
    assert_eq!(sched.request_state(h), Some(RequestState::Queued));
    assert_eq!(sched.cache().free_page_count(), 3);
    assert_eq!(sched.cache().active_page_count(), 0);

    // Also test decode-batch OOM: 2 active decoding requests crossing a page boundary with 1 free page
    let cfg_decode = test_config(4, 64, 1);
    let cache_decode = MockCache::new(4, 4); // 4 pages of 4 tokens
    let mut sched2 = Scheduler::new(cfg_decode, cache_decode);
    let h1 = sched2
        .submit(RequestInput {
            req_id: ReqId(10),
            prompt_tokens: vec![1, 2, 3, 4],
            max_new_tokens: 4,
            priority: 2,
        })
        .unwrap();
    let h2 = sched2
        .submit(RequestInput {
            req_id: ReqId(11),
            prompt_tokens: vec![5, 6, 7, 8],
            max_new_tokens: 4,
            priority: 1,
        })
        .unwrap();

    let mut t2 = RecordingTarget::new();
    let s1 = sched2.schedule_step(0, &mut t2).unwrap().unwrap();
    assert_eq!(s1.header.step_mode, StepMode::Prefill as u32);
    assert_eq!(s1.header.num_requests, 2);
    sched2
        .complete_step(s1.header.step_id, &[101, 102], 0)
        .unwrap();

    // Now restrict free pages to 1 (both h1 and h2 need +1 page on decode 4 -> 5).
    sched2.cache_mut().set_free_limit(1);
    let writes_before = t2.write_count();
    let s2 = sched2.schedule_step(1, &mut t2).unwrap().unwrap();
    // Low-priority h2 is preempted cleanly to Queued, survivor h1 decodes with the 1 free page.
    assert_eq!(s2.header.step_mode, StepMode::Decode as u32);
    assert_eq!(s2.header.num_requests, 1);
    assert_eq!(t2.write_count(), writes_before + 1);
    assert_eq!(sched2.request_state(h1), Some(RequestState::Decoding));
    assert_eq!(sched2.request_state(h2), Some(RequestState::Queued));
    sched2.complete_step(s2.header.step_id, &[103], 0).unwrap();

    // Single decoding request hitting 0 free pages on page boundary -> upfront rejection, 0 writes.
    sched2.cache_mut().set_free_limit(0);
    // Advance h1 until it hits page boundary (seq_len=8 -> 9 needs page 2)
    for epoch in 2..=4 {
        let step = sched2.schedule_step(epoch, &mut t2).unwrap().unwrap();
        sched2
            .complete_step(step.header.step_id, &[104], 0)
            .unwrap();
    }
    // Wait: h1 had max_new_tokens=4 (generated 101, 103, 104, 104, 104 -> finished).
    // Let's submit a single request that reaches a page boundary with 0 free pages:
    sched2.cache_mut().restore_free_capacity();
    let mut t3 = RecordingTarget::new();
    let h3 = sched2
        .submit(RequestInput {
            req_id: ReqId(12),
            prompt_tokens: vec![1, 2, 3, 4],
            max_new_tokens: 4,
            priority: 1,
        })
        .unwrap();
    // Cancel h2 so only h3 exists
    sched2.cancel(h2).unwrap();
    let p3 = sched2.schedule_step(5, &mut t3).unwrap().unwrap();
    sched2.complete_step(p3.header.step_id, &[201], 0).unwrap();
    assert_eq!(sched2.request_state(h3), Some(RequestState::Decoding));
    sched2.cache_mut().set_free_limit(0);
    let writes_pre_oom = t3.write_count();
    let oom_step = sched2.schedule_step(6, &mut t3).unwrap();
    assert!(oom_step.is_none());
    assert_eq!(t3.write_count(), writes_pre_oom);
    assert!(sched2
        .in_flight_slots()
        .iter()
        .all(|s| matches!(s, InFlightSlot::Free)));
}

#[test]
fn slot_aba_and_stale_completion_rejection() {
    let cfg = test_config(2, 32, 2);
    let cache = MockCache::new(16, 8);
    let mut sched = Scheduler::new(cfg, cache);
    let mut target = RecordingTarget::new();

    // 1. Submit A -> (slot=0, gen=1)
    let a = sched
        .submit(RequestInput {
            req_id: ReqId(100),
            prompt_tokens: vec![10, 11, 12, 13],
            max_new_tokens: 4,
            priority: 1,
        })
        .unwrap();
    assert_eq!(a, SlotHandle::new(SlotId(0), Generation(1)));

    // 2. schedule_step puts A InFlight
    let step_a = sched.schedule_step(0, &mut target).unwrap().unwrap();
    let step_a_id = step_a.header.step_id;
    assert!(matches!(
        sched.in_flight_slots()[0],
        InFlightSlot::InFlight {
            step_id,
            cancel_mask: 0,
            ..
        } if step_id == step_a_id
    ));

    // 3. cancel(A) marks cancel_mask and frees/bumps slot 0 to gen=2
    sched.cancel(a).unwrap();
    assert!(matches!(
        sched.in_flight_slots()[0],
        InFlightSlot::InFlight {
            step_id,
            cancel_mask: 1,
            ..
        } if step_id == step_a_id
    ));
    // Re-cancelling stale handle A must fail
    assert!(sched.cancel(a).is_err());

    // 4. Submit B -> reuses slot 0 with gen=2 while A's step is still in-flight
    let b = sched
        .submit(RequestInput {
            req_id: ReqId(200),
            prompt_tokens: vec![20, 21, 22, 23],
            max_new_tokens: 4,
            priority: 1,
        })
        .unwrap();
    assert_eq!(b, SlotHandle::new(SlotId(0), Generation(2)));
    assert_eq!(sched.request_state(b), Some(RequestState::Queued));

    // Also schedule B into ring_slot=1 before A's stale completion arrives!
    let step_b = sched.schedule_step(1, &mut target).unwrap().unwrap();
    assert_eq!(step_b.ring_slot, 1);
    assert_eq!(sched.request_state(b), Some(RequestState::Prefilling));

    // 5. Late completion for A arrives -> drops A's output, releases A once, leaves B untouched
    let outcome_a = sched.complete_step(step_a_id, &[999], 0).unwrap();
    assert!(outcome_a.emitted.is_empty());
    assert!(outcome_a.finished.is_empty());
    assert_eq!(outcome_a.cancelled, vec![(ReqId(100), a)]);
    assert_eq!(sched.cache().release_count(a), 1);
    assert_eq!(sched.cache().release_count(b), 0);
    assert_eq!(sched.request_state(b), Some(RequestState::Prefilling));

    // 6. Duplicate/stale completion for A's step_id is rejected without double-freeing or touching B
    assert!(matches!(
        sched.complete_step(step_a_id, &[999], 0),
        Err(ScheduleError::UnknownStep(id)) if id == step_a_id
    ));
    assert_eq!(sched.cache().release_count(a), 1);
    assert_eq!(sched.request_state(b), Some(RequestState::Prefilling));

    // 7. Complete B normally
    let outcome_b = sched
        .complete_step(step_b.header.step_id, &[555], 0)
        .unwrap();
    assert_eq!(outcome_b.emitted.len(), 1);
    assert_eq!(outcome_b.emitted[0].req_id, ReqId(200));
    assert_eq!(outcome_b.emitted[0].handle, b);
    assert_eq!(outcome_b.emitted[0].token_id, 555);
    assert_eq!(sched.request_state(b), Some(RequestState::Decoding));
}

#[test]
fn simultaneous_eos_and_cancel_ends_as_cancelled_with_single_release() {
    let cfg = test_config(2, 32, 1);
    let cache = MockCache::new(16, 4);
    let mut sched = Scheduler::new(cfg, cache);
    let mut target = RecordingTarget::new();

    let a = sched
        .submit(RequestInput {
            req_id: ReqId(77),
            prompt_tokens: vec![1, 2, 3, 4],
            max_new_tokens: 8,
            priority: 1,
        })
        .unwrap();

    let step = sched.schedule_step(0, &mut target).unwrap().unwrap();
    sched.cancel(a).unwrap();

    // Simultaneous eos_mask = 1 and cancel_mask bit 0 = 1
    let outcome = sched.complete_step(step.header.step_id, &[888], 1).unwrap();
    assert!(outcome.emitted.is_empty());
    assert!(outcome.finished.is_empty());
    assert_eq!(outcome.cancelled, vec![(ReqId(77), a)]);
    assert_eq!(sched.cache().release_count(a), 1);
    assert_eq!(sched.cache().active_page_count(), 0);
    assert_eq!(sched.cache().free_page_count(), 4);
    assert!(sched
        .in_flight_slots()
        .iter()
        .all(|s| matches!(s, InFlightSlot::Free)));
    assert_eq!(sched.request_state(a), None);
}

#[test]
fn group_coordinator_epoch_and_idle_policies() {
    let mut coord = GroupCoordinator::new();

    let make_schedule = |policy: IdlePolicy| CollectiveSchedule {
        schedule_id: 42,
        idle_policy: policy,
        phases: vec![CollectivePhase {
            group_id: GroupId(0),
            op: CollectiveKind::AllReduce,
            order: 0,
        }],
    };

    let mixed_intents = vec![
        StepIntent {
            rank: 0,
            mode: StepMode::Decode,
            active_requests: 3,
        },
        StepIntent {
            rank: 1,
            mode: StepMode::Idle,
            active_requests: 0,
        },
    ];

    // DummyBatch policy turns idle rank into Dummy
    let d0: EpochDecision = coord
        .agree_epoch(
            &make_schedule(IdlePolicy::ParticipateWithDummyBatch),
            &mixed_intents,
        )
        .unwrap();
    assert_eq!(d0.collective_epoch, 0);
    assert_eq!(
        d0.actions,
        vec![
            RankAction::Active {
                rank: 0,
                mode: StepMode::Decode
            },
            RankAction::Dummy { rank: 1 },
        ]
    );

    // ZeroCount policy turns idle rank into ZeroCount
    let d1 = coord
        .agree_epoch(
            &make_schedule(IdlePolicy::ParticipateWithZeroCount),
            &mixed_intents,
        )
        .unwrap();
    assert_eq!(d1.collective_epoch, 1);
    assert_eq!(
        d1.actions,
        vec![
            RankAction::Active {
                rank: 0,
                mode: StepMode::Decode
            },
            RankAction::ZeroCount { rank: 1 },
        ]
    );

    // SkipWhenGroupIdle rejects partial idle (must NOT advance epoch)
    let skip_sched = make_schedule(IdlePolicy::SkipWhenGroupIdle);
    assert!(matches!(
        coord.agree_epoch(&skip_sched, &mixed_intents),
        Err(ContractError::PartialGroupIdleSkip { schedule_id: 42 })
    ));

    // SkipWhenGroupIdle allows all-idle -> Skip
    let all_idle = vec![
        StepIntent {
            rank: 0,
            mode: StepMode::Idle,
            active_requests: 0,
        },
        StepIntent {
            rank: 1,
            mode: StepMode::Idle,
            active_requests: 0,
        },
    ];
    let d2 = coord.agree_epoch(&skip_sched, &all_idle).unwrap();
    assert_eq!(d2.collective_epoch, 2);
    assert_eq!(
        d2.actions,
        vec![RankAction::Skip { rank: 0 }, RankAction::Skip { rank: 1 }]
    );

    // SkipWhenGroupIdle allows all-active -> Active
    let all_active = vec![
        StepIntent {
            rank: 0,
            mode: StepMode::Prefill,
            active_requests: 1,
        },
        StepIntent {
            rank: 1,
            mode: StepMode::Decode,
            active_requests: 2,
        },
    ];
    let d3 = coord.agree_epoch(&skip_sched, &all_active).unwrap();
    assert_eq!(d3.collective_epoch, 3);
    assert_eq!(
        d3.actions,
        vec![
            RankAction::Active {
                rank: 0,
                mode: StepMode::Prefill
            },
            RankAction::Active {
                rank: 1,
                mode: StepMode::Decode
            },
        ]
    );
}

#[test]
fn colocated_decode_and_chunked_prefill_share_a_step() {
    let mut config = test_config(4, 4, 1);
    config.layout = PlanLayout::new_core(0, 4, 4, 64, 16);
    let mut sched = Scheduler::new(config, MockCache::new(4, 16));
    let mut target = RecordingTarget::new();
    let decode = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: vec![1, 2],
            max_new_tokens: 4,
            priority: 0,
        })
        .unwrap();
    let first = sched.schedule_step(0, &mut target).unwrap().unwrap();
    sched.complete_step(first.header.step_id, &[3], 0).unwrap();
    let prefill = sched
        .submit(RequestInput {
            req_id: ReqId(2),
            prompt_tokens: vec![10, 11, 12, 13],
            max_new_tokens: 2,
            priority: 0,
        })
        .unwrap();

    let step = sched
        .schedule_step_with_mixed(0, &mut target, true)
        .unwrap()
        .unwrap();
    assert_eq!(step.header.step_mode, StepMode::Mixed as u32);
    assert_eq!(
        step.header.plan_flags(),
        PlanFlags::HAS_PREFILL | PlanFlags::HAS_DECODE
    );
    assert_eq!(target.last_req_slots, vec![decode.slot.0, prefill.slot.0]);
    assert_eq!(target.last_q_lens, vec![1, 3]);
    assert_eq!(target.last_token_ids, vec![3, 10, 11, 12]);
    let out = sched
        .complete_step(step.header.step_id, &[4, 99], 0b10)
        .unwrap();
    assert_eq!(out.emitted.len(), 1);
    assert_eq!(out.emitted[0].token_id, 4);
    assert_eq!(sched.request_state(prefill), Some(RequestState::Prefilling));

    let tail = sched
        .schedule_step_with_mixed(0, &mut target, true)
        .unwrap()
        .unwrap();
    assert_eq!(tail.header.step_mode, StepMode::Mixed as u32);
    assert_eq!(target.last_q_lens, vec![1, 1]);
    assert_eq!(target.last_token_ids, vec![4, 13]);
    assert!(sched.complete_decode_deferred(tail.header.step_id).is_err());
    let out = sched
        .complete_step(tail.header.step_id, &[5, 14], 0)
        .unwrap();
    assert_eq!(
        out.emitted.iter().map(|e| e.token_id).collect::<Vec<_>>(),
        vec![5, 14]
    );
}

#[test]
fn mixed_reservation_failure_falls_back_to_decode_without_leaking() {
    let mut sched = Scheduler::new(test_config(2, 4, 1), MockCache::new(4, 1));
    let mut target = RecordingTarget::new();
    let decode = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: vec![1, 2],
            max_new_tokens: 3,
            priority: 0,
        })
        .unwrap();
    let first = sched.schedule_step(0, &mut target).unwrap().unwrap();
    sched.complete_step(first.header.step_id, &[3], 0).unwrap();
    let prefill = sched
        .submit(RequestInput {
            req_id: ReqId(2),
            prompt_tokens: vec![10, 11, 12, 13],
            max_new_tokens: 2,
            priority: 0,
        })
        .unwrap();

    let step = sched
        .schedule_step_with_mixed(0, &mut target, true)
        .unwrap()
        .unwrap();
    assert_eq!(target.write_count(), 2);
    assert_eq!(step.header.step_mode, StepMode::Decode as u32);
    assert_eq!(target.last_req_slots, vec![decode.slot.0]);
    assert_eq!(sched.request_state(prefill), Some(RequestState::Queued));
    assert_eq!(sched.cache().active_page_count(), 1);
    assert_eq!(sched.cache().free_page_count(), 0);
}

#[test]
fn chunked_prefill_decode_separation_and_ring_wraparound() {
    let cfg = test_config(4, 4, 1); // max_prefill_tokens = 4, max_in_flight = 1
    let cache = MockCache::new(4, 16);
    let mut sched = Scheduler::new(cfg, cache);
    let mut target = RecordingTarget::new();

    let h = sched
        .submit(RequestInput {
            req_id: ReqId(5),
            prompt_tokens: (10..20).collect(), // 10 tokens => chunks 4, 4, 2
            max_new_tokens: 3,
            priority: 1,
        })
        .unwrap();

    // Chunk 1: [10, 11, 12, 13]
    let s0 = sched.schedule_step(0, &mut target).unwrap().unwrap();
    assert_eq!(s0.ring_slot, 0);
    assert_eq!(s0.header.abi_version, ABI_VERSION);
    assert_eq!(s0.header.step_mode, StepMode::Prefill as u32);
    assert_eq!(s0.header.plan_flags(), PlanFlags::HAS_PREFILL);
    assert_eq!(target.last_q_lens, vec![4]);
    assert_eq!(target.last_seq_lens, vec![4]);
    assert_eq!(target.last_token_ids, vec![10, 11, 12, 13]);
    let o0 = sched.complete_step(s0.header.step_id, &[0], 0).unwrap();
    assert!(o0.emitted.is_empty());
    assert_eq!(sched.request_state(h), Some(RequestState::Prefilling));

    // Chunk 2: [14, 15, 16, 17]
    let s1 = sched.schedule_step(1, &mut target).unwrap().unwrap();
    assert_eq!(s1.ring_slot, 1);
    assert_eq!(s1.header.step_mode, StepMode::Prefill as u32);
    assert_eq!(target.last_q_lens, vec![4]);
    assert_eq!(target.last_seq_lens, vec![8]);
    assert_eq!(target.last_token_ids, vec![14, 15, 16, 17]);
    let o1 = sched.complete_step(s1.header.step_id, &[0], 0).unwrap();
    assert!(o1.emitted.is_empty());

    // Chunk 3 (final prefill): [18, 19] -> emits first token 100 and moves to Decoding
    let s2 = sched.schedule_step(2, &mut target).unwrap().unwrap();
    assert_eq!(s2.ring_slot, 2);
    assert_eq!(s2.header.step_mode, StepMode::Prefill as u32);
    assert_eq!(target.last_q_lens, vec![2]);
    assert_eq!(target.last_seq_lens, vec![10]);
    assert_eq!(target.last_token_ids, vec![18, 19]);
    let o2 = sched.complete_step(s2.header.step_id, &[100], 0).unwrap();
    assert_eq!(o2.emitted.len(), 1);
    assert_eq!(o2.emitted[0].token_id, 100);
    assert!(!o2.emitted[0].finished);
    assert_eq!(sched.request_state(h), Some(RequestState::Decoding));

    // Decode 1 (ring_slot = 3): input token 100 -> emits 101
    let s3 = sched.schedule_step(3, &mut target).unwrap().unwrap();
    assert_eq!(s3.ring_slot, 3);
    assert_eq!(s3.header.step_mode, StepMode::Decode as u32);
    assert_eq!(s3.header.plan_flags(), PlanFlags::HAS_DECODE);
    assert_eq!(target.last_q_lens, vec![1]);
    assert_eq!(target.last_seq_lens, vec![11]);
    assert_eq!(target.last_token_ids, vec![100]);
    let o3 = sched.complete_step(s3.header.step_id, &[101], 0).unwrap();
    assert_eq!(o3.emitted[0].token_id, 101);
    assert!(!o3.emitted[0].finished);

    // Decode 2 (ring_slot wraps to 0): input token 101 -> emits 102 -> max_new_tokens=3 reached -> Finished
    let s4 = sched.schedule_step(4, &mut target).unwrap().unwrap();
    assert_eq!(s4.ring_slot, 0 % PLAN_RING_SLOTS);
    assert_eq!(target.last_token_ids, vec![101]);
    let o4 = sched.complete_step(s4.header.step_id, &[102], 0).unwrap();
    assert_eq!(o4.emitted[0].token_id, 102);
    assert!(o4.emitted[0].finished);
    assert_eq!(o4.finished, vec![(ReqId(5), h)]);
    assert_eq!(sched.cache().active_page_count(), 0);
    assert_eq!(sched.cache().free_page_count(), 16);
}

#[test]
fn recompute_preemption_preserves_tokens_and_rejects_invalid_submissions() {
    let cfg = test_config(1, 32, 1); // max_batch = 1
    let mut cache = MockCache::new(4, 8);
    cache.prefix_match_len = 0;
    let mut sched = Scheduler::new(cfg, cache);
    let mut target = RecordingTarget::new();

    // Empty prompt rejected upfront
    assert!(matches!(
        sched.submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: Vec::new(),
            max_new_tokens: 4,
            priority: 0,
        }),
        Err(ScheduleError::InvalidRequest(_))
    ));

    let h = sched
        .submit(RequestInput {
            req_id: ReqId(2),
            prompt_tokens: vec![10, 20, 30, 40],
            max_new_tokens: 3,
            priority: 1,
        })
        .unwrap();

    // Batch full rejected upfront
    assert!(matches!(
        sched.submit(RequestInput {
            req_id: ReqId(3),
            prompt_tokens: vec![50, 60],
            max_new_tokens: 1,
            priority: 1,
        }),
        Err(ScheduleError::BatchFull)
    ));

    // Prefill -> emits 100 -> Decoding
    let s1 = sched.schedule_step(0, &mut target).unwrap().unwrap();
    let o1 = sched.complete_step(s1.header.step_id, &[100], 0).unwrap();
    assert_eq!(o1.emitted[0].token_id, 100);
    assert_eq!(sched.request_state(h), Some(RequestState::Decoding));

    // Explicit preempt while Decoding -> releases pages, preserves prompt + generated, returns to Queued
    sched.preempt(h).unwrap();
    assert_eq!(sched.request_state(h), Some(RequestState::Queued));
    assert_eq!(sched.generated_tokens(h), Some(&[100][..]));
    assert_eq!(sched.cache().active_page_count(), 0);
    assert_eq!(sched.cache().release_count(h), 1);

    // Simulate prefix match hitting the original 4 prompt tokens on re-admission
    sched.cache_mut().prefix_match_len = 4;
    let s2 = sched.schedule_step(1, &mut target).unwrap().unwrap();
    assert_eq!(s2.header.step_mode, StepMode::Prefill as u32);
    // Only the preserved generated token [100] at position 4 needs recompute
    assert_eq!(target.last_q_lens, vec![1]);
    assert_eq!(target.last_seq_lens, vec![5]);
    assert_eq!(target.last_token_ids, vec![100]);

    let o2 = sched.complete_step(s2.header.step_id, &[101], 0).unwrap();
    assert_eq!(o2.emitted[0].token_id, 101);
    assert_eq!(sched.generated_tokens(h), Some(&[100, 101][..]));

    // Final decode step emits 102 and finishes cleanly
    let s3 = sched.schedule_step(2, &mut target).unwrap().unwrap();
    let o3 = sched.complete_step(s3.header.step_id, &[102], 0).unwrap();
    assert!(o3.emitted[0].finished);
    assert_eq!(o3.finished, vec![(ReqId(2), h)]);
    assert_eq!(sched.cache().active_page_count(), 0);
}

#[test]
fn multi_prefilling_oom_preemption_recovery_under_max_in_flight_gt_1() {
    let cfg = test_config(4, 4, 2); // max_prefill_tokens = 4, max_in_flight = 2
    let cache = MockCache::new(4, 2); // Only 2 pages total
    let mut sched = Scheduler::new(cfg, cache);
    let mut target = RecordingTarget::new();

    let a = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: vec![1, 2, 3, 4, 5, 6, 7, 8],
            max_new_tokens: 1,
            priority: 2,
        })
        .unwrap();
    let b = sched
        .submit(RequestInput {
            req_id: ReqId(2),
            prompt_tokens: vec![11, 12, 13, 14, 15, 16, 17, 18],
            max_new_tokens: 1,
            priority: 1,
        })
        .unwrap();

    // Admit A chunk 1 -> uses page 0
    let s0 = sched.schedule_step(0, &mut target).unwrap().unwrap();
    assert_eq!(target.last_req_slots, vec![a.slot.0]);
    // Admit B chunk 1 while A is in-flight -> uses page 1 (0 free pages remain)
    let s1 = sched.schedule_step(1, &mut target).unwrap().unwrap();
    assert_eq!(target.last_req_slots, vec![b.slot.0]);

    sched.complete_step(s0.header.step_id, &[0], 0).unwrap();
    sched.complete_step(s1.header.step_id, &[0], 0).unwrap();
    assert_eq!(sched.request_state(a), Some(RequestState::Prefilling));
    assert_eq!(sched.request_state(b), Some(RequestState::Prefilling));
    assert_eq!(sched.cache().free_page_count(), 0);

    // Step 2: both A and B need 1 more page to finish prefill, 0 free pages, 0 decoding requests.
    // Scheduler must preempt lower-priority B to Queued so A finishes without deadlocking.
    let s2 = sched
        .schedule_step(2, &mut target)
        .unwrap()
        .expect("must preempt B and schedule A instead of deadlocking");
    assert_eq!(target.last_req_slots, vec![a.slot.0]);
    assert_eq!(sched.request_state(b), Some(RequestState::Queued));

    // Complete A (finishes with max_new_tokens = 1, freeing 2 pages)
    let o2 = sched.complete_step(s2.header.step_id, &[99], 0).unwrap();
    assert_eq!(o2.finished, vec![(ReqId(1), a)]);
    assert_eq!(sched.cache().free_page_count(), 2);

    // Now B re-admits and completes cleanly across 2 prefill chunks
    let s3 = sched.schedule_step(3, &mut target).unwrap().unwrap();
    sched.complete_step(s3.header.step_id, &[0], 0).unwrap();
    let s4 = sched.schedule_step(4, &mut target).unwrap().unwrap();
    let o4 = sched.complete_step(s4.header.step_id, &[88], 0).unwrap();
    assert_eq!(o4.finished, vec![(ReqId(2), b)]);
    assert_eq!(sched.cache().free_page_count(), 2);
    assert_eq!(sched.cache().active_page_count(), 0);
}

#[test]
fn write_slot_error_and_layout_overflow_rollback_all_pages() {
    // A. write_slot failure during new admission (bind_prefix + reserve_step) rolls back 100%
    let cfg = test_config(4, 32, 1);
    let mut cache = MockCache::new(4, 8);
    cache.prefix_match_len = 4; // bind_prefix uses 1 page, reserve_step uses 1 page
    let mut sched = Scheduler::new(cfg, cache);
    let mut failing = FailingTarget::new();

    let h = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: vec![1, 2, 3, 4, 5, 6, 7, 8],
            max_new_tokens: 4,
            priority: 1,
        })
        .unwrap();

    let err = sched.schedule_step(0, &mut failing).unwrap_err();
    assert!(matches!(err, ScheduleError::Contract(_)));
    assert_eq!(sched.cache().free_page_count(), 8);
    assert_eq!(sched.cache().active_page_count(), 0);
    assert_eq!(sched.request_state(h), Some(RequestState::Queued));
    assert!(sched
        .in_flight_slots()
        .iter()
        .all(|s| matches!(s, InFlightSlot::Free)));

    // B. write_slot failure during active Decoding crossing page boundary rolls back new page only
    sched.cache_mut().prefix_match_len = 0;
    let h_active = sched
        .submit(RequestInput {
            req_id: ReqId(2),
            prompt_tokens: vec![10, 11, 12, 13],
            max_new_tokens: 4,
            priority: 2,
        })
        .unwrap();
    // Cancel queued h so only h_active runs
    sched.cancel(h).unwrap();
    let mut recorder = RecordingTarget::new();
    let p0 = sched.schedule_step(1, &mut recorder).unwrap().unwrap();
    sched.complete_step(p0.header.step_id, &[100], 0).unwrap();
    assert_eq!(sched.request_state(h_active), Some(RequestState::Decoding));
    assert_eq!(sched.cache().free_page_count(), 7); // 1 page held by h_active

    let err_decode = sched.schedule_step(2, &mut failing).unwrap_err();
    assert!(matches!(err_decode, ScheduleError::Contract(_)));
    assert_eq!(sched.cache().free_page_count(), 7);
    assert_eq!(sched.cache().active_page_count(), 1);
    assert_eq!(sched.cache().release_count(h_active), 0);
    assert_eq!(sched.request_state(h_active), Some(RequestState::Decoding));
    assert!(sched
        .in_flight_slots()
        .iter()
        .all(|s| matches!(s, InFlightSlot::Free)));

    // C. Post-reserve_step LayoutCapacityExceeded (max_page_updates = 1) rolls back all pages
    let mut cfg_small = test_config(4, 32, 1);
    cfg_small.layout = PlanLayout::new_core(0, 4, 32, 1, 4); // max_page_updates = 1
    let mut cache_small = MockCache::new(4, 8);
    cache_small.prefix_match_len = 4; // bind_prefix (1 delta) + reserve_step (1 delta) = 2 > 1
    let mut sched_small = Scheduler::new(cfg_small, cache_small);
    let mut rec_small = RecordingTarget::new();

    let h_new = sched_small
        .submit(RequestInput {
            req_id: ReqId(10),
            prompt_tokens: vec![1, 2, 3, 4, 5, 6, 7, 8],
            max_new_tokens: 2,
            priority: 1,
        })
        .unwrap();
    let err_ovf_new = sched_small.schedule_step(0, &mut rec_small).unwrap_err();
    assert!(matches!(
        err_ovf_new,
        ScheduleError::LayoutCapacityExceeded("page_deltas")
    ));
    assert_eq!(sched_small.cache().free_page_count(), 8);
    assert_eq!(sched_small.cache().active_page_count(), 0);
    assert_eq!(sched_small.request_state(h_new), Some(RequestState::Queued));
    assert_eq!(rec_small.write_count(), 0);

    // D. Post-reserve_step LayoutCapacityExceeded on 2 already-active Decoding requests
    sched_small.cancel(h_new).unwrap();
    sched_small.cache_mut().prefix_match_len = 0;
    let d1 = sched_small
        .submit(RequestInput {
            req_id: ReqId(11),
            prompt_tokens: vec![1, 2, 3, 4],
            max_new_tokens: 8,
            priority: 1,
        })
        .unwrap();
    let s_d1 = sched_small
        .schedule_step(1, &mut rec_small)
        .unwrap()
        .unwrap();
    sched_small
        .complete_step(s_d1.header.step_id, &[50], 0)
        .unwrap();
    for epoch in 2..=5 {
        let step = sched_small
            .schedule_step(epoch, &mut rec_small)
            .unwrap()
            .unwrap();
        sched_small
            .complete_step(step.header.step_id, &[51], 0)
            .unwrap();
    }

    let d2 = sched_small
        .submit(RequestInput {
            req_id: ReqId(12),
            prompt_tokens: vec![5, 6, 7, 8],
            max_new_tokens: 8,
            priority: 1,
        })
        .unwrap();
    let s_d2 = sched_small
        .schedule_step(6, &mut rec_small)
        .unwrap()
        .unwrap();
    assert_eq!(s_d2.header.step_mode, StepMode::Prefill as u32);
    sched_small
        .complete_step(s_d2.header.step_id, &[60], 0)
        .unwrap();

    assert_eq!(sched_small.request_state(d1), Some(RequestState::Decoding));
    assert_eq!(sched_small.request_state(d2), Some(RequestState::Decoding));
    assert_eq!(sched_small.cache().free_page_count(), 5); // 3 pages held (2 by d1, 1 by d2)

    let writes_before = rec_small.write_count();
    let err_ovf_dec = sched_small.schedule_step(7, &mut rec_small).unwrap_err();
    assert!(matches!(
        err_ovf_dec,
        ScheduleError::LayoutCapacityExceeded("page_deltas")
    ));
    // Both newly reserved decode pages must be rolled back cleanly
    assert_eq!(sched_small.cache().free_page_count(), 5);
    assert_eq!(sched_small.cache().active_page_count(), 3);
    assert_eq!(rec_small.write_count(), writes_before);
    assert_eq!(sched_small.request_state(d1), Some(RequestState::Decoding));
    assert_eq!(sched_small.request_state(d2), Some(RequestState::Decoding));
    assert!(sched_small
        .in_flight_slots()
        .iter()
        .all(|s| matches!(s, InFlightSlot::Free)));
}

#[test]
fn finfer_control_contains_no_model_or_backend_specific_names() {
    let sources = [
        include_str!("../src/lib.rs"),
        include_str!("../src/fsm.rs"),
        include_str!("../src/cache.rs"),
        include_str!("../src/coordinator.rs"),
        include_str!("../src/scheduler.rs"),
        include_str!("../src/tree_core.rs"),
    ];
    let forbidden = ["qwen", "deepseek", "llama", "kv_indptr", "flashinfer"];
    for src in sources {
        let lower = src.to_ascii_lowercase();
        for token in forbidden {
            assert!(
                !lower.contains(token),
                "forbidden token '{token}' found in finfer-control source"
            );
        }
    }
}

#[test]
fn scheduler_decode_window_plan_and_block_completion_ledger() {
    let cfg = test_config_with_width(1, 4, 1, 4);
    let mut sched = Scheduler::new(cfg, MockCache::new(4, 8));
    let _h = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: vec![10, 11, 12],
            max_new_tokens: 8,
            priority: 0,
        })
        .unwrap();
    let mut target = RecordingTarget::new();

    let prefill = sched.schedule_step(0, &mut target).unwrap().unwrap();
    let p_out = sched.complete_step(prefill.header.step_id, &[100], 0).unwrap();
    assert_eq!(p_out.emitted[0].token_id, 100);

    let decode = sched.schedule_step(0, &mut target).unwrap().unwrap();
    assert_eq!(target.last_q_lens, vec![4]);
    assert_eq!(target.last_seq_lens, vec![7]); // prompt 3 + W 4
    assert_eq!(target.last_token_ids, vec![100, 0, 0, 0]);

    let out = sched
        .complete_decode_step_blocks(
            decode.header.step_id,
            &[DecodeCompletion {
                tokens: vec![201, 202, 203],
                stop: false,
            }],
        )
        .unwrap();
    let emitted: Vec<(u64, u32, bool)> = out
        .emitted
        .iter()
        .map(|e| (e.req_id.0, e.token_id, e.finished))
        .collect();
    assert_eq!(
        emitted,
        vec![(1, 201, false), (1, 202, false), (1, 203, false)]
    );
    assert_eq!(
        sched.cache().last_commit(),
        Some(&(
            SlotHandle::new(SlotId(0), Generation(1)),
            6,
            vec![100, 201, 202]
        ))
    );

    let next = sched.schedule_step(0, &mut target).unwrap().unwrap();
    assert_eq!(target.last_seq_lens, vec![10]); // committed 6 + W 4
    assert_eq!(target.last_token_ids, vec![203, 0, 0, 0]);
    assert!(next.header.num_tokens == 4);
}

#[test]
fn scheduler_decode_block_truncates_at_max_new_tokens_and_finishes() {
    let cfg = test_config_with_width(1, 4, 1, 4);
    let mut sched = Scheduler::new(cfg, MockCache::new(4, 8));
    let h = sched
        .submit(RequestInput {
            req_id: ReqId(2),
            prompt_tokens: vec![1, 2, 3],
            max_new_tokens: 2,
            priority: 0,
        })
        .unwrap();
    let mut target = RecordingTarget::new();
    let prefill = sched.schedule_step(0, &mut target).unwrap().unwrap();
    sched.complete_step(prefill.header.step_id, &[50], 0).unwrap();
    let decode = sched.schedule_step(0, &mut target).unwrap().unwrap();
    let out = sched
        .complete_decode_step_blocks(
            decode.header.step_id,
            &[DecodeCompletion {
                tokens: vec![60, 61, 62],
                stop: false,
            }],
        )
        .unwrap();
    assert_eq!(out.emitted.len(), 1);
    assert_eq!(
        (out.emitted[0].token_id, out.emitted[0].finished),
        (60, true)
    );
    assert!(out.finished.contains(&(ReqId(2), h)));
    assert!(sched.schedule_step(0, &mut target).unwrap().is_none());
}

#[test]
fn scheduler_decode_block_rejects_bad_completions_without_state_loss() {
    let cfg = test_config_with_width(1, 4, 1, 4);
    let mut sched = Scheduler::new(cfg, MockCache::new(4, 8));
    sched
        .submit(RequestInput {
            req_id: ReqId(3),
            prompt_tokens: vec![1, 2, 3],
            max_new_tokens: 8,
            priority: 0,
        })
        .unwrap();
    let mut target = RecordingTarget::new();
    let prefill = sched.schedule_step(0, &mut target).unwrap().unwrap();
    sched.complete_step(prefill.header.step_id, &[50], 0).unwrap();
    let decode = sched.schedule_step(0, &mut target).unwrap().unwrap();

    let step_id = decode.header.step_id;
    assert!(sched
        .complete_decode_step_blocks(
            step_id,
            &[DecodeCompletion {
                tokens: vec![],
                stop: false,
            }],
        )
        .is_err());
    assert!(sched
        .complete_decode_step_blocks(
            step_id,
            &[DecodeCompletion {
                tokens: vec![1, 2, 3, 4, 5],
                stop: false,
            }],
        )
        .is_err());
    assert!(sched
        .complete_decode_step_blocks(
            step_id,
            &[
                DecodeCompletion {
                    tokens: vec![1],
                    stop: false,
                },
                DecodeCompletion {
                    tokens: vec![2],
                    stop: false,
                },
            ],
        )
        .is_err());

    let out = sched
        .complete_decode_step_blocks(
            step_id,
            &[DecodeCompletion {
                tokens: vec![7, 8],
                stop: true,
            }],
        )
        .unwrap();
    assert_eq!(out.emitted.len(), 2);
    assert!(out.emitted.last().unwrap().finished);
}

fn in_flight_entry(sched: &Scheduler<MockCache>, step_id: u64) -> Option<SlotEntry> {
    sched.in_flight_slots().iter().find_map(|slot| match slot {
        InFlightSlot::InFlight {
            step_id: id,
            entries,
            ..
        } if *id == step_id => entries.first().copied(),
        _ => None,
    })
}

fn in_flight_cancel_mask(sched: &Scheduler<MockCache>, step_id: u64) -> Option<u64> {
    sched.in_flight_slots().iter().find_map(|slot| match slot {
        InFlightSlot::InFlight {
            step_id: id,
            cancel_mask,
            ..
        } if *id == step_id => Some(*cancel_mask),
        _ => None,
    })
}

#[test]
fn test_scheduler_deferred_blocks_rebase_successor_and_trim() {
    let cfg = test_config_with_width(1, 4, 1, 4);
    let mut sched = Scheduler::new(cfg, MockCache::new(4, 16));
    let mut target = RecordingTarget::new();
    let h = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: vec![10, 11, 12],
            max_new_tokens: 8,
            priority: 0,
        })
        .unwrap();

    let prefill = sched.schedule_step(0, &mut target).unwrap().unwrap();
    sched.complete_step(prefill.header.step_id, &[100], 0).unwrap();
    assert_eq!(sched.generated_tokens(h), Some(&[100][..]));
    let commits_before = sched.cache().commit_calls.len();

    let step_n = sched.schedule_step(0, &mut target).unwrap().unwrap();
    assert_eq!(step_n.header.step_mode, StepMode::Decode as u32);
    assert_eq!(target.last_seq_lens, vec![7]); // L=3 + W=4
    assert_eq!(target.last_token_ids, vec![100, 0, 0, 0]);
    let n_id = step_n.header.step_id;

    let active = sched.complete_decode_deferred_blocks(n_id).unwrap();
    assert_eq!(active, vec![(ReqId(1), h)]);
    assert_eq!(sched.generated_tokens(h), Some(&[100][..]));
    assert_eq!(sched.cache().commit_calls.len(), commits_before);

    let step_n1 = sched.schedule_step(0, &mut target).unwrap().unwrap();
    assert_eq!(step_n1.header.step_mode, StepMode::Decode as u32);
    assert_eq!(target.last_seq_lens, vec![11]); // L + 2W
    assert_eq!(target.last_token_ids, vec![0, 0, 0, 0]); // provisional placeholder
    let n1_id = step_n1.header.step_id;
    let n1_entry = in_flight_entry(&sched, n1_id).expect("N+1 in flight");
    assert_eq!(n1_entry.prev_seq_len, 7);
    assert_eq!(n1_entry.new_seq_len, 11);
    assert_eq!(n1_entry.dependency_step, Some(n_id));

    let out = sched
        .patch_deferred_decode_blocks(
            n_id,
            &[DecodeCompletion {
                tokens: vec![201, 202],
                stop: false,
            }],
        )
        .unwrap();
    assert_eq!(
        out.emitted
            .iter()
            .map(|e| (e.req_id.0, e.token_id, e.finished))
            .collect::<Vec<_>>(),
        vec![(1, 201, false), (1, 202, false)]
    );
    assert!(out.finished.is_empty());
    let n1_entry = in_flight_entry(&sched, n1_id).expect("N+1 in flight");
    assert_eq!(n1_entry.prev_seq_len, 5); // L + e = 3 + 2
    assert_eq!(n1_entry.new_seq_len, 9); // 5 + W
    assert_eq!(n1_entry.dependency_step, Some(n_id));
    assert_eq!(sched.generated_tokens(h), Some(&[100, 201, 202][..]));
    assert_eq!(sched.cache().last_commit(), Some(&(h, 5, vec![100, 201])));
    assert!(sched.cache().trim_calls.is_empty());

    // Complete N+1 with e=1 via the deferred patch path (no successor -> trim).
    let active_n1 = sched.complete_decode_deferred_blocks(n1_id).unwrap();
    assert_eq!(active_n1, vec![(ReqId(1), h)]);
    let out_n1 = sched
        .patch_deferred_decode_blocks(
            n1_id,
            &[DecodeCompletion {
                tokens: vec![203],
                stop: false,
            }],
        )
        .unwrap();
    assert_eq!(
        out_n1
            .emitted
            .iter()
            .map(|e| e.token_id)
            .collect::<Vec<_>>(),
        vec![203]
    );
    assert_eq!(sched.generated_tokens(h), Some(&[100, 201, 202, 203][..]));
    assert_eq!(sched.cache().last_commit(), Some(&(h, 6, vec![202])));
    assert_eq!(sched.cache().trim_calls, vec![(h, 6)]);
    // 16 total pages, committed 6 -> ceil(6/4)=2 retained, 1 reserved page released.
    assert_eq!(sched.cache().active_page_count(), 2);
    assert_eq!(sched.cache().free_page_count(), 14);
    assert!(sched
        .in_flight_slots()
        .iter()
        .all(|s| matches!(s, InFlightSlot::Free)));
}

#[test]
fn test_scheduler_deferred_block_finish_cancels_successor_once() {
    let cfg = test_config_with_width(1, 4, 1, 4);
    let mut sched = Scheduler::new(cfg, MockCache::new(4, 16));
    let mut target = RecordingTarget::new();
    let h = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: vec![10, 11, 12],
            max_new_tokens: 8,
            priority: 0,
        })
        .unwrap();

    let prefill = sched.schedule_step(0, &mut target).unwrap().unwrap();
    sched.complete_step(prefill.header.step_id, &[100], 0).unwrap();

    let step_n = sched.schedule_step(0, &mut target).unwrap().unwrap();
    let n_id = step_n.header.step_id;
    sched.complete_decode_deferred_blocks(n_id).unwrap();
    let step_n1 = sched.schedule_step(0, &mut target).unwrap().unwrap();
    let n1_id = step_n1.header.step_id;

    let out = sched
        .patch_deferred_decode_blocks(
            n_id,
            &[DecodeCompletion {
                tokens: vec![201],
                stop: true,
            }],
        )
        .unwrap();
    assert_eq!(
        out.emitted
            .iter()
            .map(|e| (e.token_id, e.finished))
            .collect::<Vec<_>>(),
        vec![(201, true)]
    );
    assert!(out.finished.contains(&(ReqId(1), h)));
    assert_eq!(sched.request_state(h), None);
    assert_eq!(sched.cache().release_count(h), 0);
    assert_eq!(in_flight_cancel_mask(&sched, n1_id), Some(1));

    let out_n1 = sched
        .complete_decode_step_blocks(
            n1_id,
            &[DecodeCompletion {
                tokens: vec![999],
                stop: false,
            }],
        )
        .unwrap();
    assert!(out_n1.emitted.is_empty());
    assert_eq!(out_n1.cancelled, vec![(ReqId(1), h)]);
    assert_eq!(sched.cache().release_count(h), 1);
    assert_eq!(sched.cache().active_page_count(), 0);
    assert_eq!(sched.cache().free_page_count(), 16);
}

#[test]
fn test_scheduler_deferred_block_cancel_and_preempt_guards() {
    let cfg = test_config_with_width(2, 4, 1, 4);
    let mut sched = Scheduler::new(cfg, MockCache::new(4, 16));
    let mut target = RecordingTarget::new();
    let h1 = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: vec![10, 11, 12],
            max_new_tokens: 8,
            priority: 0,
        })
        .unwrap();
    let prefill = sched.schedule_step(0, &mut target).unwrap().unwrap();
    sched.complete_step(prefill.header.step_id, &[100], 0).unwrap();
    let commits_before = sched.cache().commit_calls.len();
    let h2 = sched
        .submit(RequestInput {
            req_id: ReqId(2),
            prompt_tokens: vec![20, 21],
            max_new_tokens: 4,
            priority: 1,
        })
        .unwrap();

    let step_n = sched.schedule_step(0, &mut target).unwrap().unwrap();
    assert_eq!(step_n.header.step_mode, StepMode::Decode as u32);
    assert_eq!(target.last_req_slots, vec![h1.slot.0]);
    let n_id = step_n.header.step_id;
    sched.complete_decode_deferred_blocks(n_id).unwrap();

    assert!(sched.preempt(h1).is_err());
    assert_eq!(sched.request_state(h1), Some(RequestState::Decoding));

    // Scheduling while deferred yields only the decode successor, never the queued prefill.
    let step_n1 = sched
        .schedule_step_with_mixed(0, &mut target, true)
        .unwrap()
        .unwrap();
    assert_eq!(step_n1.header.step_mode, StepMode::Decode as u32);
    assert_eq!(target.last_req_slots, vec![h1.slot.0]);
    assert_eq!(target.last_seq_lens, vec![11]);
    assert_eq!(sched.request_state(h2), Some(RequestState::Queued));
    let n1_id = step_n1.header.step_id;

    // Bad patches preserve the deferred state and can be retried.
    assert!(sched.patch_deferred_decode_blocks(n_id, &[]).is_err());
    assert!(sched
        .patch_deferred_decode_blocks(
            n_id,
            &[DecodeCompletion {
                tokens: vec![1, 2, 3, 4, 5],
                stop: false,
            }],
        )
        .is_err());
    assert!(sched
        .patch_deferred_decode_blocks(
            n_id,
            &[DecodeCompletion {
                tokens: Vec::new(),
                stop: false,
            }],
        )
        .is_err());
    assert_eq!(sched.generated_tokens(h1), Some(&[100][..]));
    let n1_entry = in_flight_entry(&sched, n1_id).unwrap();
    assert_eq!(n1_entry.prev_seq_len, 7);
    assert_eq!(n1_entry.new_seq_len, 11);
    assert_eq!(sched.cache().commit_calls.len(), commits_before);

    let out = sched
        .patch_deferred_decode_blocks(
            n_id,
            &[DecodeCompletion {
                tokens: vec![201],
                stop: false,
            }],
        )
        .unwrap();
    assert_eq!(
        out.emitted
            .iter()
            .map(|e| e.token_id)
            .collect::<Vec<_>>(),
        vec![201]
    );
    assert_eq!(in_flight_entry(&sched, n1_id).unwrap().prev_seq_len, 4);

    // Cancel during a deferred step with no in-flight successor releases exactly once.
    sched.complete_decode_deferred_blocks(n1_id).unwrap();
    sched.cancel(h1).unwrap();
    assert_eq!(sched.request_state(h1), None);
    assert_eq!(sched.cache().release_count(h1), 1);
    assert!(sched
        .schedule_step_with_mixed(0, &mut target, true)
        .unwrap()
        .is_none());
    assert_eq!(sched.request_state(h2), Some(RequestState::Queued));

    let out_c = sched
        .patch_deferred_decode_blocks(
            n1_id,
            &[DecodeCompletion {
                tokens: vec![999],
                stop: false,
            }],
        )
        .unwrap();
    assert!(out_c.emitted.is_empty());
    assert_eq!(out_c.cancelled, vec![(ReqId(1), h1)]);
    assert_eq!(sched.cache().release_count(h1), 1);
    assert_eq!(sched.cache().active_page_count(), 0);

    // Once deferred blocks are drained, the queued prefill can be admitted again.
    let admitted = sched.schedule_step(0, &mut target).unwrap().unwrap();
    assert_eq!(admitted.header.step_mode, StepMode::Prefill as u32);
    assert_eq!(target.last_req_slots, vec![h2.slot.0]);
}

#[test]
fn scheduler_decode_block_sync_completion_trims_uncommitted_pages() {
    let cfg = test_config_with_width(1, 4, 1, 4);
    let mut sched = Scheduler::new(cfg, MockCache::new(4, 16));
    let mut target = RecordingTarget::new();
    let h = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: vec![10, 11, 12],
            max_new_tokens: 8,
            priority: 0,
        })
        .unwrap();
    let prefill = sched.schedule_step(0, &mut target).unwrap().unwrap();
    sched.complete_step(prefill.header.step_id, &[100], 0).unwrap();
    let decode = sched.schedule_step(0, &mut target).unwrap().unwrap();
    let out = sched
        .complete_decode_step_blocks(
            decode.header.step_id,
            &[DecodeCompletion {
                tokens: vec![201],
                stop: false,
            }],
        )
        .unwrap();
    assert_eq!(out.emitted.len(), 1);
    assert_eq!(sched.cache().trim_calls, vec![(h, 4)]);
    assert_eq!(sched.cache().active_page_count(), 1);
    assert_eq!(sched.cache().free_page_count(), 15);
}

#[test]
fn test_scheduler_abort_deferred_cleans_successor_chain_once() {
    let cfg = test_config_with_width(1, 4, 1, 4);
    let mut sched = Scheduler::new(cfg, MockCache::new(4, 16));
    let mut target = RecordingTarget::new();
    let h = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: vec![10, 11, 12],
            max_new_tokens: 8,
            priority: 0,
        })
        .unwrap();
    let prefill = sched.schedule_step(0, &mut target).unwrap().unwrap();
    sched.complete_step(prefill.header.step_id, &[100], 0).unwrap();
    let step_n = sched.schedule_step(0, &mut target).unwrap().unwrap();
    let n_id = step_n.header.step_id;
    sched.complete_decode_deferred_blocks(n_id).unwrap();
    let step_n1 = sched.schedule_step(0, &mut target).unwrap().unwrap();
    assert_eq!(
        in_flight_entry(&sched, step_n1.header.step_id).unwrap().dependency_step,
        Some(n_id)
    );
    assert_eq!(sched.cache().active_page_count(), 3);

    let out = sched.abort_step(n_id).unwrap();
    assert_eq!(out.emitted, vec![]);
    assert_eq!(out.finished, vec![]);
    assert_eq!(out.cancelled, vec![(ReqId(1), h)]);
    assert_eq!(sched.request_state(h), None);
    assert_eq!(sched.generated_tokens(h), None);
    assert_eq!(sched.cache().release_count(h), 1);
    assert_eq!(sched.cache().active_page_count(), 0);
    assert_eq!(sched.cache().free_page_count(), 16);
    assert!(sched
        .in_flight_slots()
        .iter()
        .all(|s| matches!(s, InFlightSlot::Free)));

    // Slot is reusable and the aborted step cannot be aborted twice.
    let h2 = sched
        .submit(RequestInput {
            req_id: ReqId(2),
            prompt_tokens: vec![20, 21],
            max_new_tokens: 4,
            priority: 0,
        })
        .unwrap();
    assert_eq!(h2.slot, h.slot);
    assert_eq!(h2.gen, Generation(h.gen.0 + 1));
    assert_eq!(sched.request_state(h2), Some(RequestState::Queued));
    assert_eq!(sched.abort_step(n_id), Err(ScheduleError::UnknownStep(n_id)));
    assert_eq!(sched.cache().release_count(h), 1);
    let admitted = sched.schedule_step(0, &mut target).unwrap().unwrap();
    assert_eq!(target.last_req_slots, vec![h2.slot.0]);
    assert_eq!(admitted.header.step_mode, StepMode::Prefill as u32);
}

#[test]
fn test_scheduler_abort_in_flight_step_cleans_deferred_predecessor() {
    let cfg = test_config_with_width(1, 4, 1, 4);
    let mut sched = Scheduler::new(cfg, MockCache::new(4, 16));
    let mut target = RecordingTarget::new();
    let h = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: vec![10, 11, 12],
            max_new_tokens: 8,
            priority: 0,
        })
        .unwrap();
    let prefill = sched.schedule_step(0, &mut target).unwrap().unwrap();
    sched.complete_step(prefill.header.step_id, &[100], 0).unwrap();
    let step_n = sched.schedule_step(0, &mut target).unwrap().unwrap();
    let n_id = step_n.header.step_id;
    sched.complete_decode_deferred_blocks(n_id).unwrap();
    let step_n1 = sched.schedule_step(0, &mut target).unwrap().unwrap();
    let n1_id = step_n1.header.step_id;

    let out = sched.abort_step(n1_id).unwrap();
    assert_eq!(out.cancelled, vec![(ReqId(1), h)]);
    assert_eq!(sched.request_state(h), None);
    assert_eq!(sched.cache().release_count(h), 1);
    assert_eq!(sched.cache().active_page_count(), 0);
    assert_eq!(sched.cache().free_page_count(), 16);
    assert!(sched
        .in_flight_slots()
        .iter()
        .all(|s| matches!(s, InFlightSlot::Free)));
    // Deferred predecessor was removed with the shared handle, so no chain remains.
    assert_eq!(
        sched.patch_deferred_decode_blocks(n_id, &[]),
        Err(ScheduleError::UnknownStep(n_id))
    );

    let h2 = sched
        .submit(RequestInput {
            req_id: ReqId(2),
            prompt_tokens: vec![20, 21],
            max_new_tokens: 4,
            priority: 0,
        })
        .unwrap();
    assert_eq!(sched.request_state(h2), Some(RequestState::Queued));
    let admitted = sched.schedule_step(0, &mut target).unwrap().unwrap();
    assert_eq!(target.last_req_slots, vec![h2.slot.0]);
    assert_eq!(admitted.header.step_mode, StepMode::Prefill as u32);
}

#[test]
fn test_scheduler_abort_unknown_and_discard_deferred() {
    let cfg = test_config_with_width(1, 4, 1, 4);
    let mut sched = Scheduler::new(cfg, MockCache::new(4, 16));
    let mut target = RecordingTarget::new();
    assert_eq!(sched.abort_step(123), Err(ScheduleError::UnknownStep(123)));
    assert_eq!(
        sched.discard_deferred(123),
        Err(ScheduleError::UnknownStep(123))
    );

    let h = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: vec![10, 11, 12],
            max_new_tokens: 8,
            priority: 0,
        })
        .unwrap();
    let prefill = sched.schedule_step(0, &mut target).unwrap().unwrap();
    sched.complete_step(prefill.header.step_id, &[100], 0).unwrap();
    let step_n = sched.schedule_step(0, &mut target).unwrap().unwrap();
    let n_id = step_n.header.step_id;
    let commits_before = sched.cache().commit_calls.len();

    // Unknown ids and discard_deferred on an in-flight step mutate nothing.
    assert_eq!(
        sched.abort_step(n_id + 99),
        Err(ScheduleError::UnknownStep(n_id + 99))
    );
    assert_eq!(
        sched.discard_deferred(n_id),
        Err(ScheduleError::UnknownStep(n_id))
    );
    assert_eq!(sched.request_state(h), Some(RequestState::Decoding));
    assert!(in_flight_entry(&sched, n_id).is_some());

    sched.complete_decode_deferred_blocks(n_id).unwrap();
    let out = sched.discard_deferred(n_id).unwrap();
    assert_eq!(out.cancelled, vec![(ReqId(1), h)]);
    assert_eq!(sched.request_state(h), None);
    assert_eq!(sched.cache().release_count(h), 1);
    assert_eq!(sched.cache().active_page_count(), 0);
    assert_eq!(sched.cache().free_page_count(), 16);
    assert_eq!(sched.cache().commit_calls.len(), commits_before);

    // Retried abort/discard do not double release.
    assert_eq!(sched.abort_step(n_id), Err(ScheduleError::UnknownStep(n_id)));
    assert_eq!(
        sched.discard_deferred(n_id),
        Err(ScheduleError::UnknownStep(n_id))
    );
    assert_eq!(sched.cache().release_count(h), 1);
}

#[test]
fn scheduler_cancel_during_deferred_cancels_inflight_successor_once() {
    let cfg = test_config_with_width(1, 4, 1, 4);
    let mut sched = Scheduler::new(cfg, MockCache::new(4, 16));
    let mut target = RecordingTarget::new();
    let h = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: vec![10, 11, 12],
            max_new_tokens: 8,
            priority: 0,
        })
        .unwrap();
    let prefill = sched.schedule_step(0, &mut target).unwrap().unwrap();
    sched.complete_step(prefill.header.step_id, &[100], 0).unwrap();
    let step_n = sched.schedule_step(0, &mut target).unwrap().unwrap();
    let n_id = step_n.header.step_id;
    sched.complete_decode_deferred_blocks(n_id).unwrap();
    let step_n1 = sched.schedule_step(0, &mut target).unwrap().unwrap();
    let n1_id = step_n1.header.step_id;

    sched.cancel(h).unwrap();
    assert_eq!(sched.request_state(h), None);
    assert_eq!(sched.cache().release_count(h), 0);
    assert_eq!(in_flight_cancel_mask(&sched, n1_id), Some(1));

    let out_n = sched
        .patch_deferred_decode_blocks(
            n_id,
            &[DecodeCompletion {
                tokens: vec![201],
                stop: false,
            }],
        )
        .unwrap();
    assert!(out_n.emitted.is_empty());
    assert_eq!(out_n.cancelled, vec![(ReqId(1), h)]);
    assert_eq!(sched.cache().release_count(h), 0);

    let out_n1 = sched
        .complete_decode_step_blocks(
            n1_id,
            &[DecodeCompletion {
                tokens: vec![999],
                stop: false,
            }],
        )
        .unwrap();
    assert!(out_n1.emitted.is_empty());
    assert_eq!(out_n1.cancelled, vec![(ReqId(1), h)]);
    assert_eq!(sched.cache().release_count(h), 1);
    assert_eq!(sched.cache().active_page_count(), 0);
    assert_eq!(sched.cache().free_page_count(), 16);
}

#[test]
fn scheduler_decode_burst_reserves_multi_step_pages_and_trims() {
    let cfg = test_config_with_width(1, 8, 1, 4);
    // page_size=4, total_pages=16 -> enough capacity for 4-step burst (4*4 = 16 tokens -> 4 pages)
    let mut sched = Scheduler::new(cfg, MockCache::new(4, 16));
    let h = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: vec![10, 11, 12],
            max_new_tokens: 20,
            priority: 0,
        })
        .unwrap();
    let mut target = RecordingTarget::new();

    // Prefill emits 1 token; burst during prefill falls back cleanly to prefill step.
    let (prefill, prefill_lens) = sched
        .schedule_decode_burst(0, 4, &mut target)
        .unwrap()
        .unwrap();
    assert_eq!(prefill.header.step_mode, StepMode::Prefill as u32);
    assert_eq!(prefill_lens, vec![3]);
    sched.complete_step(prefill.header.step_id, &[100], 0).unwrap();

    // Decode burst=4: remaining=19, W=4 -> budget=16 tokens -> reserve_len = 3 + 16 = 19 (5 pages).
    let (burst, reserve_lens) = sched
        .schedule_decode_burst(0, 4, &mut target)
        .unwrap()
        .unwrap();
    assert_eq!(burst.header.step_mode, StepMode::Decode as u32);
    assert_eq!(target.last_q_lens, vec![4]);
    assert_eq!(target.last_seq_lens, vec![7]); // committed 3 + W 4 preserved in PlanRing
    assert_eq!(reserve_lens, vec![19]);
    assert_eq!(sched.cache().active_page_count(), 5); // ceil(19 / 4) = 5 pages reserved upfront

    // Complete with 9 tokens across multiple GPU WHILE steps -> committed_len = 3 + 9 = 12 -> 3 pages kept.
    let out = sched
        .complete_decode_step_blocks(
            burst.header.step_id,
            &[DecodeCompletion {
                tokens: vec![201, 202, 203, 204, 205, 206, 207, 208, 209],
                stop: false,
            }],
        )
        .unwrap();
    assert_eq!(out.emitted.len(), 9);
    assert_eq!(sched.cache().active_page_count(), 3); // trimmed from 5 down to ceil(12/4)=3 pages

    // Finish cleanly via EOS; zero leaked pages.
    let (last, _) = sched
        .schedule_decode_burst(0, 4, &mut target)
        .unwrap()
        .unwrap();
    let out_fin = sched
        .complete_decode_step_blocks(
            last.header.step_id,
            &[DecodeCompletion {
                tokens: vec![210],
                stop: true,
            }],
        )
        .unwrap();
    assert!(out_fin.emitted[0].finished);
    assert_eq!(sched.cache().release_count(h), 1);
    assert_eq!(sched.cache().active_page_count(), 0);
    assert_eq!(sched.cache().free_page_count(), 16);
}

#[test]
fn scheduler_mixed_batch_uses_width_one_when_decode_verify_width_gt_one() {
    let cfg = test_config_with_width(2, 16, 1, 8);
    let mut sched = Scheduler::new(cfg, MockCache::new(4, 32));
    let mut target = RecordingTarget::new();

    let _h1 = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: vec![1, 2, 3],
            max_new_tokens: 10,
            priority: 0,
        })
        .unwrap();
    let (pre, _) = sched
        .schedule_decode_burst_with_mixed(0, 4, true, &mut target)
        .unwrap()
        .unwrap();
    assert_eq!(pre.header.step_mode, StepMode::Prefill as u32);
    sched.complete_step(pre.header.step_id, &[11], 0).unwrap();

    // Submit req 2 while req 1 is Decoding: mixed step uses q_len=1 for decode + prefill_len for req 2.
    let _h2 = sched
        .submit(RequestInput {
            req_id: ReqId(2),
            prompt_tokens: vec![4, 5, 6, 7],
            max_new_tokens: 10,
            priority: 0,
        })
        .unwrap();
    let (mixed, _) = sched
        .schedule_decode_burst_with_mixed(0, 4, true, &mut target)
        .unwrap()
        .unwrap();
    assert_eq!(mixed.header.step_mode, StepMode::Mixed as u32);
    assert_eq!(mixed.header.num_requests, 2);
    assert_eq!(mixed.header.num_tokens, 5); // 1 (req1 decode) + 4 (req2 prefill)
    assert_eq!(target.last_q_lens, vec![1, 4]);
    sched
        .complete_step(mixed.header.step_id, &[12, 21], 0)
        .unwrap();

    // Subsequent pure decode step restores width=8 per slot.
    let (dec, rlens) = sched
        .schedule_decode_burst_with_mixed(0, 4, true, &mut target)
        .unwrap()
        .unwrap();
    assert_eq!(dec.header.step_mode, StepMode::Decode as u32);
    assert_eq!(dec.header.num_requests, 2);
    assert_eq!(dec.header.num_tokens, 16);
    assert_eq!(target.last_q_lens, vec![8, 8]);
    assert_eq!(rlens.len(), 2);
}
