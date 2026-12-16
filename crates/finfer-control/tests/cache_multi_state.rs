use finfer_control::{cache::*, fsm::*, scheduler::*};
use finfer_core::abi::PlanLayout;
use finfer_core::config::{RuntimeConfig, StepMode};
use finfer_core::ids::{Generation, ReqId, SlotHandle, SlotId, StateId};
use finfer_core::state::{PrefixReusePolicy, RollbackPolicy, StateKind, StateSpec, StorageSpec};
use finfer_core::sync::SyncRule;
use finfer_core::ContractError;

const KV_STATE: StateId = StateId(0);
const GDN_STATE: StateId = StateId(1);
const CONV_STATE: StateId = StateId(2);

fn make_kv_spec(page_size: u32, num_pages: u32) -> StateSpec {
    StateSpec {
        id: KV_STATE,
        name: "full_kv".to_string(),
        kind: StateKind::AppendOnly,
        storage: StorageSpec::Paged {
            page_size,
            num_pages,
            bytes_per_page: 1024,
        },
        rollback: RollbackPolicy::Truncate,
        prefix: PrefixReusePolicy::PageAligned,
        window_size: None,
        ckpt_stride: None,
    }
}

fn make_gdn_spec(num_slots: u32, ckpt_slots: u32, ckpt_stride: Option<u32>) -> StateSpec {
    StateSpec {
        id: GDN_STATE,
        name: "gdn_state".to_string(),
        kind: StateKind::Recurrent,
        storage: StorageSpec::FixedSlot {
            num_slots,
            bytes_per_slot: 4096,
            ckpt_slots,
        },
        rollback: RollbackPolicy::CheckpointOrRecompute,
        prefix: PrefixReusePolicy::CheckpointBoundary,
        window_size: None,
        ckpt_stride,
    }
}

fn make_conv_spec(num_slots: u32, ckpt_slots: u32, ckpt_stride: Option<u32>) -> StateSpec {
    StateSpec {
        id: CONV_STATE,
        name: "conv_state".to_string(),
        kind: StateKind::SlidingWindow,
        storage: StorageSpec::FixedSlot {
            num_slots,
            bytes_per_slot: 512,
            ckpt_slots,
        },
        rollback: RollbackPolicy::CheckpointOrRecompute,
        prefix: PrefixReusePolicy::CheckpointBoundary,
        window_size: Some(4),
        ckpt_stride,
    }
}

fn hybrid_3state_specs(
    kv_pages: u32,
    num_slots: u32,
    ckpt_slots: u32,
    ckpt_stride: Option<u32>,
) -> Vec<StateSpec> {
    vec![
        make_kv_spec(16, kv_pages),
        make_gdn_spec(num_slots, ckpt_slots, ckpt_stride),
        make_conv_spec(num_slots, ckpt_slots, ckpt_stride),
    ]
}

struct RecordingTarget {
    writes: u64,
    last_q_lens: Vec<u32>,
    last_seq_lens: Vec<u32>,
    last_token_ids: Vec<u32>,
    last_state_op_count: u32,
}

impl RecordingTarget {
    fn new() -> Self {
        Self {
            writes: 0,
            last_q_lens: Vec::new(),
            last_seq_lens: Vec::new(),
            last_token_ids: Vec::new(),
            last_state_op_count: 0,
        }
    }
}

impl PlanTarget for RecordingTarget {
    fn write_slot(
        &mut self,
        _ring_slot: usize,
        payload: &PlanPayload<'_>,
    ) -> Result<(), ContractError> {
        self.writes += 1;
        self.last_q_lens = payload.q_lens.to_vec();
        self.last_seq_lens = payload.seq_lens.to_vec();
        self.last_token_ids = payload.token_ids.to_vec();
        self.last_state_op_count = payload.header.num_state_ops;
        Ok(())
    }

    fn write_count(&self) -> u64 {
        self.writes
    }
}

struct FailingTarget;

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
        0
    }
}

#[test]
fn atomic_rollback_on_multi_state_oom_leaves_free_pages_unchanged() {
    // State #0 (AppendOnly Paged) has 8 free pages; State #1 (Recurrent FixedSlot) has 1 slot.
    let specs = vec![make_kv_spec(16, 8), make_gdn_spec(1, 2, Some(64))];
    let mut cache = CacheManager::new(specs, true);

    let h0 = SlotHandle::new(SlotId(0), Generation(1));
    let h1 = SlotHandle::new(SlotId(1), Generation(1));

    // Occupy the single Recurrent slot with h0 (using 2 KV pages).
    let d0 = [
        StateDemand {
            state_id: KV_STATE,
            additional_pages: 2,
            needs_slot: false,
        },
        StateDemand {
            state_id: GDN_STATE,
            additional_pages: 0,
            needs_slot: true,
        },
    ];
    assert!(cache.can_reserve_all(&d0));
    let receipt0 = cache.try_reserve_all(h0, &d0).unwrap();
    let deltas0 = cache.commit_reservation(receipt0);
    assert_eq!(deltas0.len(), 2);
    assert_eq!(cache.free_pages(KV_STATE), Some(6));
    assert_eq!(cache.free_slots(GDN_STATE), Some(0));

    // Now h1 demands 4 KV pages + 1 Recurrent slot (State #0 succeeds, State #1 is full).
    let d1 = [
        StateDemand {
            state_id: KV_STATE,
            additional_pages: 4,
            needs_slot: false,
        },
        StateDemand {
            state_id: GDN_STATE,
            additional_pages: 0,
            needs_slot: true,
        },
    ];
    assert!(!cache.can_reserve_all(&d1));
    let err = cache.try_reserve_all(h1, &d1).unwrap_err();
    assert!(matches!(
        err,
        CacheError::OutOfMemory {
            needed: 1,
            available: 0
        }
    ));
    // State #0 free page count must be 100% unchanged.
    assert_eq!(cache.free_pages(KV_STATE), Some(6));
    assert_eq!(cache.available_pages(KV_STATE), Some(6));
    assert_eq!(cache.free_slots(GDN_STATE), Some(0));

    cache.release_request(h0);
    assert_eq!(cache.free_pages(KV_STATE), Some(8));
    assert_eq!(cache.free_slots(GDN_STATE), Some(1));
    assert_eq!(cache.leaked_pages(), 0);
}

#[test]
fn review_focus_3_hybrid_three_state_cow_non_truncating_prefix_reuse() {
    let specs = hybrid_3state_specs(2048, 8, 8, Some(6144));
    let mut cache = CacheManager::new(specs, true);

    let prefix_8192: Vec<u32> = (0..8192).collect();
    let prompt_8500: Vec<u32> = (0..8500).collect();

    // Concurrent active request h1 owns [0..8192) KV pages and checkpoints at 6144.
    let h1 = SlotHandle::new(SlotId(0), Generation(1));
    cache.bind_prefix(h1, &prefix_8192, 0).unwrap();
    let r1 = cache
        .try_reserve_all(
            h1,
            &[
                StateDemand {
                    state_id: KV_STATE,
                    additional_pages: 512, // 8192 / 16
                    needs_slot: false,
                },
                StateDemand {
                    state_id: GDN_STATE,
                    additional_pages: 0,
                    needs_slot: true,
                },
                StateDemand {
                    state_id: CONV_STATE,
                    additional_pages: 0,
                    needs_slot: true,
                },
            ],
        )
        .unwrap();
    let deltas1 = cache.commit_reservation(r1);
    assert_eq!(deltas1.len(), 512);
    assert!(cache.maybe_save_checkpoint(h1, 6144));

    // Snapshot h1's physical pages across [6144..8192) (logical pages 384..512).
    let h1_tail_pages: Vec<u32> = (384..512)
        .map(|lp| cache.request_page(h1, KV_STATE, lp).unwrap())
        .collect();

    // New request h2 queries 0..8500.
    let plan = cache.match_prefix(&prompt_8500, 10);
    assert_eq!(plan.matched_tokens, 8192);
    assert_eq!(plan.resume_position, 6144);
    assert_eq!(plan.recompute_from, 6144);
    assert_eq!(plan.restore_ops, 2);

    // Bind [0..6144) for h2, then allocate COW pages from 6144 onward.
    let h2 = SlotHandle::new(SlotId(1), Generation(1));
    let bound_deltas = cache
        .bind_prefix(h2, &prompt_8500, plan.resume_position)
        .unwrap();
    assert_eq!(bound_deltas.len(), 384); // 6144 / 16

    // Prefix pages [0..6144) are shared with h1.
    for lp in 0..384 {
        assert_eq!(
            cache.request_page(h2, KV_STATE, lp),
            cache.request_page(h1, KV_STATE, lp)
        );
    }

    // Reserve [6144..8500) for h2 via CachePort::reserve_step -> fresh COW pages from 6144 onward.
    let step_plan = cache
        .reserve_step(
            &[StepReserveItem {
                handle: h2,
                prev_seq_len: 6144,
                new_seq_len: 8500,
                is_new_admission: true,
            }],
            0,
        )
        .unwrap();
    assert_eq!(step_plan.page_deltas.len(), 148); // (8500 - 6144).div_ceil(16)
    assert_eq!(step_plan.page_deltas[0].logical_page, 384);
    // Should include restore ops for GDN and Conv checkpoints at 6144.
    assert!(step_plan.state_ops.len() >= 2);

    // h2's [6144..8192) physical pages MUST be distinct from h1's [6144..8192) pages,
    // and h1's [6144..8192) pages remain intact and valid.
    for (offset, lp) in (384..512).enumerate() {
        let p_h1 = cache.request_page(h1, KV_STATE, lp).unwrap();
        let p_h2 = cache.request_page(h2, KV_STATE, lp).unwrap();
        assert_eq!(p_h1, h1_tail_pages[offset]);
        assert_ne!(
            p_h1, p_h2,
            "COW must allocate fresh page at logical_page={lp}"
        );
    }

    // Even a concurrent request querying 0..8192 (with KV up to 8192 intact) still sees matched_tokens == 8192!
    let plan_concurrent = cache.match_prefix(&prefix_8192, 10);
    assert_eq!(plan_concurrent.matched_tokens, 8192);

    // Mid-page alignment check on single-state Paged(16): 0..32 cached, query 0..20 -> resume_position == 16.
    let mut kv_only = CacheManager::new(vec![make_kv_spec(16, 32)], true);
    let hk = SlotHandle::new(SlotId(0), Generation(1));
    let tok32: Vec<u32> = (1000..1032).collect();
    kv_only.bind_prefix(hk, &tok32, 0).unwrap();
    let rk = kv_only
        .try_reserve_all(
            hk,
            &[StateDemand {
                state_id: KV_STATE,
                additional_pages: 2,
                needs_slot: false,
            }],
        )
        .unwrap();
    kv_only.commit_reservation(rk);
    kv_only.release_request(hk);

    let tok20: Vec<u32> = (1000..1020).collect();
    let mid_plan = kv_only.match_prefix(&tok20, 10);
    assert_eq!(mid_plan.matched_tokens, 20);
    assert_eq!(mid_plan.resume_position, 16);
    assert_eq!(mid_plan.recompute_from, 16);

    // Release both h1 and h2 and verify zero leaks.
    cache.release_request(h1);
    cache.release_request(h2);
    assert_eq!(cache.leaked_pages(), 0);
    assert_eq!(cache.active_slots(GDN_STATE), Some(0));
    assert_eq!(cache.active_slots(CONV_STATE), Some(0));
    cache.evict_unused();
    assert_eq!(cache.free_pages(KV_STATE), Some(2048));
    assert_eq!(cache.free_ckpt_slots(GDN_STATE), Some(8));
    assert_eq!(cache.free_ckpt_slots(CONV_STATE), Some(8));
}

#[test]
fn cost_gate_blocks_reuse_when_reuse_cost_ge_recompute_cost() {
    let specs = hybrid_3state_specs(128, 4, 4, Some(32));
    let mut cache = CacheManager::new(specs.clone(), true);

    let tokens: Vec<u32> = (0..64).collect();
    let h1 = SlotHandle::new(SlotId(0), Generation(1));
    cache.bind_prefix(h1, &tokens, 0).unwrap();
    let r1 = cache
        .try_reserve_all(
            h1,
            &[
                StateDemand {
                    state_id: KV_STATE,
                    additional_pages: 4,
                    needs_slot: false,
                },
                StateDemand {
                    state_id: GDN_STATE,
                    additional_pages: 0,
                    needs_slot: true,
                },
                StateDemand {
                    state_id: CONV_STATE,
                    additional_pages: 0,
                    needs_slot: true,
                },
            ],
        )
        .unwrap();
    cache.commit_reservation(r1);
    assert!(cache.maybe_save_checkpoint(h1, 32));
    cache.release_request(h1);

    // With recompute_cost_per_token = 0 (or small), estimated_reuse_cost >= estimated_recompute_cost -> resume_position == 0.
    let gated = cache.match_prefix(&tokens, 0);
    assert!(gated.estimated_reuse_cost >= gated.estimated_recompute_cost);
    assert_eq!(gated.resume_position, 0);
    assert_eq!(gated.recompute_from, 0);
    assert_eq!(gated.restore_ops, 0);

    // With high recompute_cost_per_token, reuse is cheaper and resumes at 32.
    let reused = cache.match_prefix(&tokens, 100);
    assert!(reused.estimated_reuse_cost < reused.estimated_recompute_cost);
    assert_eq!(reused.resume_position, 32);
    assert_eq!(reused.recompute_from, 32);

    // When cost_gate_enabled = false, even recompute_cost_per_token = 0 reuses 32.
    let mut cache_nogate = CacheManager::new(specs, false);
    cache_nogate.bind_prefix(h1, &tokens, 0).unwrap();
    let r2 = cache_nogate
        .try_reserve_all(
            h1,
            &[
                StateDemand {
                    state_id: KV_STATE,
                    additional_pages: 4,
                    needs_slot: false,
                },
                StateDemand {
                    state_id: GDN_STATE,
                    additional_pages: 0,
                    needs_slot: true,
                },
                StateDemand {
                    state_id: CONV_STATE,
                    additional_pages: 0,
                    needs_slot: true,
                },
            ],
        )
        .unwrap();
    cache_nogate.commit_reservation(r2);
    assert!(cache_nogate.maybe_save_checkpoint(h1, 32));
    cache_nogate.release_request(h1);

    let nogate_plan = cache_nogate.match_prefix(&tokens, 0);
    assert_eq!(nogate_plan.resume_position, 32);
}

#[test]
fn checkpoint_exhaustion_evicts_lru_or_skips_cleanly_without_failing_decode() {
    // Only 2 checkpoint slots in GDN & Conv!
    let specs = hybrid_3state_specs(64, 6, 2, Some(16));
    let mut cache = CacheManager::new(specs, true);

    let p1: Vec<u32> = (100..132).collect();
    let p2: Vec<u32> = (200..232).collect();
    let p3: Vec<u32> = (300..332).collect();

    // Save two unreferenced checkpoints (p1@16, p2@16).
    for (slot_idx, tokens) in [(0, &p1), (1, &p2)] {
        let h = SlotHandle::new(SlotId(slot_idx), Generation(1));
        cache.bind_prefix(h, tokens, 0).unwrap();
        let r = cache
            .try_reserve_all(
                h,
                &[
                    StateDemand {
                        state_id: KV_STATE,
                        additional_pages: 2,
                        needs_slot: false,
                    },
                    StateDemand {
                        state_id: GDN_STATE,
                        additional_pages: 0,
                        needs_slot: true,
                    },
                    StateDemand {
                        state_id: CONV_STATE,
                        additional_pages: 0,
                        needs_slot: true,
                    },
                ],
            )
            .unwrap();
        cache.commit_reservation(r);
        assert!(cache.maybe_save_checkpoint(h, 16));
        cache.release_request(h);
    }
    assert_eq!(cache.free_ckpt_slots(GDN_STATE), Some(0));

    // Saving a 3rd checkpoint (p3@16) evicts unreferenced LRU p1@16 cleanly!
    let h3 = SlotHandle::new(SlotId(2), Generation(1));
    cache.bind_prefix(h3, &p3, 0).unwrap();
    let r3 = cache
        .try_reserve_all(
            h3,
            &[
                StateDemand {
                    state_id: KV_STATE,
                    additional_pages: 2,
                    needs_slot: false,
                },
                StateDemand {
                    state_id: GDN_STATE,
                    additional_pages: 0,
                    needs_slot: true,
                },
                StateDemand {
                    state_id: CONV_STATE,
                    additional_pages: 0,
                    needs_slot: true,
                },
            ],
        )
        .unwrap();
    cache.commit_reservation(r3);
    assert!(cache.maybe_save_checkpoint(h3, 16));
    cache.release_request(h3);
    // p1 lost its checkpoint; p2 and p3 retain theirs.
    assert_eq!(cache.match_prefix(&p1, 100).resume_position, 0);
    assert_eq!(cache.match_prefix(&p2, 100).resume_position, 16);
    assert_eq!(cache.match_prefix(&p3, 100).resume_position, 16);

    // Now pin BOTH remaining ckpt_slots (p2@16 and p3@16) via active requests.
    let ha = SlotHandle::new(SlotId(3), Generation(1));
    let hb = SlotHandle::new(SlotId(4), Generation(1));
    cache.bind_prefix(ha, &p2, 16).unwrap();
    cache.bind_prefix(hb, &p3, 16).unwrap();
    let dec_a = cache
        .reserve_step(
            &[StepReserveItem {
                handle: ha,
                prev_seq_len: 16,
                new_seq_len: 32,
                is_new_admission: true,
            }],
            0,
        )
        .unwrap();
    assert_eq!(dec_a.page_deltas.len(), 1);
    let _dec_b = cache
        .reserve_step(
            &[StepReserveItem {
                handle: hb,
                prev_seq_len: 16,
                new_seq_len: 32,
                is_new_admission: true,
            }],
            0,
        )
        .unwrap();
    assert_eq!(cache.pinned_ckpt_slots(GDN_STATE), Some(2));

    // Active request hc decodes across a checkpoint boundary (32 -> 48) while all ckpt_slots are pinned:
    // maybe_save_checkpoint must return false cleanly, and active decode reserve_step must succeed!
    let hc = SlotHandle::new(SlotId(5), Generation(1));
    let p4: Vec<u32> = (400..448).collect();
    cache.bind_prefix(hc, &p4, 0).unwrap();
    cache
        .reserve_step(
            &[StepReserveItem {
                handle: hc,
                prev_seq_len: 0,
                new_seq_len: 33,
                is_new_admission: true,
            }],
            0,
        )
        .unwrap();
    assert!(!cache.maybe_save_checkpoint(hc, 32));
    cache.commit_step(hc, 33, &p4[..33]);

    // Unpin ha and verify checkpoint slot can now be evicted & reused.
    cache.release_request(ha);
    assert_eq!(cache.pinned_ckpt_slots(GDN_STATE), Some(1));
    assert!(cache.maybe_save_checkpoint(hc, 32));

    cache.release_request(hb);
    cache.release_request(hc);
    assert_eq!(cache.leaked_pages(), 0);
}

#[test]
fn scheduler_with_cache_manager_recompute_preemption_and_rollback() {
    let specs = hybrid_3state_specs(16, 4, 4, Some(8));
    let cfg = RuntimeConfig {
        layout: PlanLayout::new_core(0, 4, 256, 64, 16),
        max_prefill_tokens: 64,
        max_in_flight: 1,
        decode_headroom_pages: 0,
        recompute_cost_per_token: 100,
        cost_gate_enabled: true,
        states: specs.clone(),
        sync_rule: SyncRule::default(),
        runtime_generation: 1,
        decode_verify_width: 1,
    };

    let cache = CacheManager::new(specs.clone(), true);
    let mut sched = Scheduler::new(cfg.clone(), cache);
    let mut target = RecordingTarget::new();

    // 1. Submit request A with 16 prompt tokens, prefill -> decode 1 token -> preempt -> resume via RadixCache!
    let ha = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: (10..26).collect(),
            max_new_tokens: 3,
            priority: 1,
        })
        .unwrap();

    let s0 = sched.schedule_step(0, &mut target).unwrap().unwrap();
    assert_eq!(s0.header.step_mode, StepMode::Prefill as u32);
    assert!(target.last_state_op_count >= 2);
    let o0 = sched.complete_step(s0.header.step_id, &[200], 0).unwrap();
    assert_eq!(o0.emitted[0].token_id, 200);
    assert_eq!(sched.request_state(ha), Some(RequestState::Decoding));

    // Preempt A while Decoding -> frees active pages/slots, preserves prompt + generated token [200].
    sched.preempt(ha).unwrap();
    assert_eq!(sched.request_state(ha), Some(RequestState::Queued));
    assert_eq!(sched.generated_tokens(ha), Some(&[200][..]));
    assert_eq!(sched.cache().active_slots(GDN_STATE), Some(0));
    assert_eq!(sched.cache().active_slots(CONV_STATE), Some(0));
    assert_eq!(sched.cache().active_pages(KV_STATE), Some(0));

    // Re-admit A: hits cached prefix [0..16) + checkpoints at 16, recomputes ONLY [200]!
    let s1 = sched.schedule_step(1, &mut target).unwrap().unwrap();
    assert_eq!(s1.header.step_mode, StepMode::Prefill as u32);
    assert_eq!(target.last_q_lens, vec![1]);
    assert_eq!(target.last_seq_lens, vec![17]);
    assert_eq!(target.last_token_ids, vec![200]);
    let o1 = sched.complete_step(s1.header.step_id, &[201], 0).unwrap();
    assert_eq!(o1.emitted[0].token_id, 201);
    assert_eq!(sched.generated_tokens(ha), Some(&[200, 201][..]));

    // Final decode step finishes A cleanly with 0 leaked pages/slots.
    let s2 = sched.schedule_step(2, &mut target).unwrap().unwrap();
    let o2 = sched.complete_step(s2.header.step_id, &[202], 0).unwrap();
    assert!(o2.emitted[0].finished);
    assert_eq!(sched.cache().leaked_pages(), 0);
    assert_eq!(sched.cache().active_slots(GDN_STATE), Some(0));

    // 2. Test write_slot failure rollback and state_ops LayoutCapacityExceeded rollback!
    let mut failing = FailingTarget;
    let hb = sched
        .submit(RequestInput {
            req_id: ReqId(2),
            prompt_tokens: (50..66).collect(),
            max_new_tokens: 2,
            priority: 1,
        })
        .unwrap();
    let free_kv_before = sched.cache().free_pages(KV_STATE);
    let free_gdn_before = sched.cache().free_slots(GDN_STATE);
    let err = sched.schedule_step(3, &mut failing).unwrap_err();
    assert!(matches!(err, ScheduleError::Contract(_)));
    assert_eq!(sched.request_state(hb), Some(RequestState::Queued));
    assert_eq!(sched.cache().free_pages(KV_STATE), free_kv_before);
    assert_eq!(sched.cache().free_slots(GDN_STATE), free_gdn_before);
    assert_eq!(sched.cache().leaked_pages(), 0);
    assert!(sched
        .in_flight_slots()
        .iter()
        .all(|s| matches!(s, InFlightSlot::Free)));

    // state_ops capacity overflow rollback (max_state_ops = 1 < 2 FixedSlot ops).
    let mut cfg_small_ops = cfg;
    cfg_small_ops.layout = PlanLayout::new_core(0, 4, 256, 64, 1);
    let mut sched_small = Scheduler::new(cfg_small_ops, CacheManager::new(specs, true));
    let hc = sched_small
        .submit(RequestInput {
            req_id: ReqId(3),
            prompt_tokens: (1..=16).collect(),
            max_new_tokens: 2,
            priority: 1,
        })
        .unwrap();
    let err_ops = sched_small.schedule_step(0, &mut target).unwrap_err();
    assert!(matches!(
        err_ops,
        ScheduleError::LayoutCapacityExceeded("state_ops")
    ));
    assert_eq!(sched_small.request_state(hc), Some(RequestState::Queued));
    assert_eq!(sched_small.cache().free_pages(KV_STATE), Some(16));
    assert_eq!(sched_small.cache().free_slots(GDN_STATE), Some(4));
    assert_eq!(sched_small.cache().free_slots(CONV_STATE), Some(4));
    assert_eq!(sched_small.cache().leaked_pages(), 0);
}

#[test]
fn cache_manager_validates_state_specs() {
    // Duplicate StateId
    assert!(matches!(
        CacheManager::try_new(vec![make_kv_spec(16, 4), make_kv_spec(16, 4)], true),
        Err(CacheError::InvalidState(_))
    ));
    // Zero page_size
    assert!(matches!(
        CacheManager::try_new(vec![make_kv_spec(0, 4)], true),
        Err(CacheError::InvalidState(_))
    ));
    // Zero num_pages
    assert!(matches!(
        CacheManager::try_new(vec![make_kv_spec(16, 0)], true),
        Err(CacheError::InvalidState(_))
    ));
    // Zero bytes_per_page
    let mut zero_bpp = make_kv_spec(16, 4);
    zero_bpp.storage = StorageSpec::Paged {
        page_size: 16,
        num_pages: 4,
        bytes_per_page: 0,
    };
    assert!(matches!(
        CacheManager::try_new(vec![zero_bpp], true),
        Err(CacheError::InvalidState(_))
    ));
    // Zero num_slots
    assert!(matches!(
        CacheManager::try_new(vec![make_gdn_spec(0, 2, None)], true),
        Err(CacheError::InvalidState(_))
    ));
    // Zero bytes_per_slot
    let mut zero_bps = make_gdn_spec(2, 2, None);
    zero_bps.storage = StorageSpec::FixedSlot {
        num_slots: 2,
        bytes_per_slot: 0,
        ckpt_slots: 2,
    };
    assert!(matches!(
        CacheManager::try_new(vec![zero_bps], true),
        Err(CacheError::InvalidState(_))
    ));
    // Zero ckpt_stride or window_size
    assert!(matches!(
        CacheManager::try_new(vec![make_gdn_spec(2, 2, Some(0))], true),
        Err(CacheError::InvalidState(_))
    ));
    let mut zero_win = make_conv_spec(2, 2, None);
    zero_win.window_size = Some(0);
    assert!(matches!(
        CacheManager::try_new(vec![zero_win], true),
        Err(CacheError::InvalidState(_))
    ));
}

#[test]
fn divergent_radix_split_tail_eviction_and_non_reusable_policy() {
    // 1. Divergent radix branching + selective tail LRU eviction while prefix is pinned
    let mut cache = CacheManager::new(vec![make_kv_spec(16, 6)], true);
    let h1 = SlotHandle::new(SlotId(0), Generation(1));
    let branch_a: Vec<u32> = (0..64).collect(); // 4 pages
    cache.bind_prefix(h1, &branch_a, 0).unwrap();
    let r1 = cache
        .try_reserve_all(
            h1,
            &[StateDemand {
                state_id: KV_STATE,
                additional_pages: 4,
                needs_slot: false,
            }],
        )
        .unwrap();
    cache.commit_reservation(r1);
    cache.release_request(h1);
    assert_eq!(cache.evictable_pages(KV_STATE), Some(4));
    assert_eq!(cache.free_pages(KV_STATE), Some(2));

    // Diverge mid-page at token 20: aligns down to 16 (1 shared page), allocates 3 fresh pages (needs 1 eviction!).
    let h2 = SlotHandle::new(SlotId(1), Generation(1));
    let mut branch_b: Vec<u32> = (0..20).collect();
    branch_b.extend(500..544); // total 64 tokens -> 1 shared page [0..16) + 3 new pages [16..64)
    let plan_b = cache.match_prefix(&branch_b, 10);
    assert_eq!(plan_b.matched_tokens, 20);
    assert_eq!(plan_b.resume_position, 16);

    cache.bind_prefix(h2, &branch_b, 16).unwrap();
    // h2 pins page 0 ([0..16)); remaining 3 pages [16..64) of branch_a are unpinned tail.
    let step_b = cache
        .reserve_step(
            &[StepReserveItem {
                handle: h2,
                prev_seq_len: 16,
                new_seq_len: 64,
                is_new_admission: true,
            }],
            0,
        )
        .unwrap();
    assert_eq!(step_b.page_deltas.len(), 3);
    cache.commit_step(h2, 64, &branch_b);
    assert_eq!(cache.active_pages(KV_STATE), Some(4));
    assert_eq!(cache.available_pages(KV_STATE), Some(2));
    cache.release_request(h2);
    assert_eq!(cache.leaked_pages(), 0);

    // 2. NonReusable state forces resume_position == 0 even if KV is PageAligned
    let mut non_reusable_gdn = make_gdn_spec(4, 0, None);
    non_reusable_gdn.prefix = PrefixReusePolicy::NonReusable;
    let mut cache_nr = CacheManager::new(vec![make_kv_spec(16, 16), non_reusable_gdn], true);
    let h3 = SlotHandle::new(SlotId(0), Generation(1));
    cache_nr.bind_prefix(h3, &branch_a, 0).unwrap();
    let r3 = cache_nr
        .try_reserve_all(
            h3,
            &[
                StateDemand {
                    state_id: KV_STATE,
                    additional_pages: 4,
                    needs_slot: false,
                },
                StateDemand {
                    state_id: GDN_STATE,
                    additional_pages: 0,
                    needs_slot: true,
                },
            ],
        )
        .unwrap();
    cache_nr.commit_reservation(r3);
    cache_nr.release_request(h3);

    let plan_nr = cache_nr.match_prefix(&branch_a, 100);
    assert_eq!(plan_nr.resume_position, 0);
    assert_eq!(plan_nr.recompute_from, 0);
    assert_eq!(cache_nr.leaked_pages(), 0);
}

#[test]
fn scheduler_full_prompt_hit_aligns_down_and_inflight_cancel_skips_radix() {
    let specs = vec![make_kv_spec(16, 16)];
    let cfg = RuntimeConfig {
        layout: PlanLayout::new_core(0, 4, 256, 64, 0),
        max_prefill_tokens: 64,
        max_in_flight: 1,
        decode_headroom_pages: 0,
        recompute_cost_per_token: 100,
        cost_gate_enabled: true,
        states: specs.clone(),
        sync_rule: SyncRule::default(),
        runtime_generation: 1,
        decode_verify_width: 1,
    };

    let mut sched = Scheduler::new(cfg, CacheManager::new(specs, true));
    let mut target = RecordingTarget::new();

    // 1. Submit & cancel an in-flight request -> uncomputed pages must NOT enter RadixCache!
    let prompt32: Vec<u32> = (100..132).collect();
    let h_cancel = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: prompt32.clone(),
            max_new_tokens: 2,
            priority: 1,
        })
        .unwrap();
    let s0 = sched.schedule_step(0, &mut target).unwrap().unwrap();
    sched.cancel(h_cancel).unwrap();
    let o0 = sched.complete_step(s0.header.step_id, &[999], 0).unwrap();
    assert_eq!(o0.cancelled, vec![(ReqId(1), h_cancel)]);
    assert_eq!(
        sched
            .cache_mut()
            .match_prefix(&prompt32, 100)
            .matched_tokens,
        0
    );
    assert_eq!(sched.cache().leaked_pages(), 0);

    // 2. Run a full 32-token request to completion so 0..32 enters RadixCache.
    let h_full = sched
        .submit(RequestInput {
            req_id: ReqId(2),
            prompt_tokens: prompt32.clone(),
            max_new_tokens: 1,
            priority: 1,
        })
        .unwrap();
    let s1 = sched.schedule_step(1, &mut target).unwrap().unwrap();
    assert_eq!(target.last_q_lens, vec![32]);
    let o1 = sched.complete_step(s1.header.step_id, &[500], 0).unwrap();
    assert!(o1.finished == vec![(ReqId(2), h_full)]);

    // 3. Submit exact identical 32-token prompt: Scheduler needs >=1 token forward (max_resume=31),
    // so match_prefix_bounded aligns down from 31 to page_size boundary 16 (NOT mid-page 31).
    let h_dup = sched
        .submit(RequestInput {
            req_id: ReqId(3),
            prompt_tokens: prompt32,
            max_new_tokens: 1,
            priority: 1,
        })
        .unwrap();
    let s2 = sched.schedule_step(2, &mut target).unwrap().unwrap();
    assert_eq!(target.last_q_lens, vec![16]);
    assert_eq!(target.last_seq_lens, vec![32]);
    let o2 = sched.complete_step(s2.header.step_id, &[500], 0).unwrap();
    assert_eq!(o2.finished, vec![(ReqId(3), h_dup)]);
    assert_eq!(sched.cache().leaked_pages(), 0);
}

#[test]
fn cost_gated_recompute_over_cached_prefix_does_not_trap_unpinned_pages_or_panic() {
    // Sub-case A: h1 caches [0..16), finishes; h2 (cost-gated resume=0) commits [0..32);
    // h3 reserves 1 page -> must reclaim P0 without panicking!
    let mut cache = CacheManager::new(vec![make_kv_spec(16, 3)], true);
    let tok16: Vec<u32> = (0..16).collect();
    let tok32: Vec<u32> = (0..32).collect();
    let tok16_other: Vec<u32> = (500..516).collect();

    let h1 = SlotHandle::new(SlotId(0), Generation(1));
    cache.bind_prefix(h1, &tok16, 0).unwrap();
    let r1 = cache
        .try_reserve_all(
            h1,
            &[StateDemand {
                state_id: KV_STATE,
                additional_pages: 1,
                needs_slot: false,
            }],
        )
        .unwrap();
    cache.commit_reservation(r1);
    cache.release_request(h1);
    assert_eq!(cache.free_pages(KV_STATE), Some(2));
    assert_eq!(cache.evictable_pages(KV_STATE), Some(1));

    let h2 = SlotHandle::new(SlotId(1), Generation(1));
    let plan2 = cache.match_prefix(&tok32, 0);
    assert_eq!(plan2.resume_position, 0);
    cache.bind_prefix(h2, &tok32, 0).unwrap();
    cache
        .reserve_step(
            &[StepReserveItem {
                handle: h2,
                prev_seq_len: 0,
                new_seq_len: 32,
                is_new_admission: true,
            }],
            0,
        )
        .unwrap();
    cache.commit_step(h2, 32, &tok32);
    assert_eq!(cache.available_pages(KV_STATE), Some(1));

    let h3 = SlotHandle::new(SlotId(2), Generation(1));
    cache.bind_prefix(h3, &tok16_other, 0).unwrap();
    cache
        .reserve_step(
            &[StepReserveItem {
                handle: h3,
                prev_seq_len: 0,
                new_seq_len: 16,
                is_new_admission: true,
            }],
            0,
        )
        .unwrap();
    cache.release_request(h2);
    cache.release_request(h3);
    assert_eq!(cache.leaked_pages(), 0);

    // Sub-case B: P0 was pinned by h_pin while h_bypass bypassed it via cost gate and pinned [16..32),
    // then h_pin released P0 before h_bypass finished -> P0 (ref=0) sits above pinned [16..32) (ref=1).
    let mut cache2 = CacheManager::new(vec![make_kv_spec(16, 4)], true);
    let ha = SlotHandle::new(SlotId(0), Generation(1));
    cache2.bind_prefix(ha, &tok16, 0).unwrap();
    let ra = cache2
        .try_reserve_all(
            ha,
            &[StateDemand {
                state_id: KV_STATE,
                additional_pages: 1,
                needs_slot: false,
            }],
        )
        .unwrap();
    cache2.commit_reservation(ra);
    cache2.release_request(ha);

    // h_pin binds [0..16) (refcounts[P0] = 1).
    let h_pin = SlotHandle::new(SlotId(1), Generation(1));
    cache2.bind_prefix(h_pin, &tok16, 16).unwrap();

    // h_bypass runs from resume=0 (cost gate) over [0..32) and commits [0..32) -> [16..32) pinned under P0.
    let h_bypass = SlotHandle::new(SlotId(2), Generation(1));
    cache2.bind_prefix(h_bypass, &tok32, 0).unwrap();
    cache2
        .reserve_step(
            &[StepReserveItem {
                handle: h_bypass,
                prev_seq_len: 0,
                new_seq_len: 32,
                is_new_admission: true,
            }],
            0,
        )
        .unwrap();
    cache2.commit_step(h_bypass, 32, &tok32);

    // Now h_pin finishes! P0 has refcount == 0 while [16..32) in RadixTree has refcount == 1.
    cache2.release_request(h_pin);
    assert_eq!(cache2.available_pages(KV_STATE), Some(2));

    // h_alloc demands 2 pages (must use free page + evict P0 without panicking!).
    let h_alloc = SlotHandle::new(SlotId(3), Generation(1));
    let r_alloc = cache2
        .try_reserve_all(
            h_alloc,
            &[StateDemand {
                state_id: KV_STATE,
                additional_pages: 2,
                needs_slot: false,
            }],
        )
        .unwrap();
    cache2.commit_reservation(r_alloc);
    assert_eq!(cache2.active_pages(KV_STATE), Some(4));

    cache2.release_request(h_bypass);
    cache2.release_request(h_alloc);
    assert_eq!(cache2.leaked_pages(), 0);
    cache2.evict_unused();
    assert_eq!(cache2.free_pages(KV_STATE), Some(4));
}

#[test]
fn maybe_save_checkpoint_evicts_unpinned_ckpt_on_same_node_without_panic() {
    // FixedSlot-only pool with ckpt_slots = 1: node has 0 paged_blocks, so evicting its old ckpt prunes node_id.
    let mut cache = CacheManager::new(vec![make_gdn_spec(4, 1, Some(16))], true);
    let tok16: Vec<u32> = (0..16).collect();
    let tok32: Vec<u32> = (0..32).collect();

    let h1 = SlotHandle::new(SlotId(0), Generation(1));
    cache.bind_prefix(h1, &tok16, 0).unwrap();
    let r1 = cache
        .try_reserve_all(
            h1,
            &[StateDemand {
                state_id: GDN_STATE,
                additional_pages: 0,
                needs_slot: true,
            }],
        )
        .unwrap();
    cache.commit_reservation(r1);
    assert!(cache.maybe_save_checkpoint(h1, 16));
    cache.release_request(h1);

    // h2 extends [0..16) -> [0..32) and calls maybe_save_checkpoint(h2, 32), which evicts h1's ckpt on the same node
    // inside maybe_save_checkpoint without panicking on a pruned target_node_id.
    let h2 = SlotHandle::new(SlotId(1), Generation(1));
    cache.bind_prefix(h2, &tok32, 0).unwrap();
    let r2 = cache
        .try_reserve_all(
            h2,
            &[StateDemand {
                state_id: GDN_STATE,
                additional_pages: 0,
                needs_slot: true,
            }],
        )
        .unwrap();
    cache.commit_reservation(r2);
    assert!(cache.maybe_save_checkpoint(h2, 32));
    cache.release_request(h2);
    assert_eq!(cache.match_prefix(&tok32, 100).resume_position, 32);
}

#[test]
fn restore_ckpt_emits_bind_slot_before_restore_and_evict_ckpt_trims_leaf_depth() {
    // Part A: STATE_OP_RESTORE_CKPT preceded by STATE_OP_BIND_SLOT carrying physical fixed_slot != handle.slot.
    let specs = hybrid_3state_specs(64, 4, 4, Some(16));
    let mut cache = CacheManager::new(specs, true);
    let tok32: Vec<u32> = (0..32).collect();

    // Occupy fixed_slots 0 and 1 with background requests at SlotId(0) and SlotId(1) (seq_len=8 so no ckpt_stride=16 save).
    let bg0 = SlotHandle::new(SlotId(0), Generation(1));
    let bg1 = SlotHandle::new(SlotId(1), Generation(1));
    for bg in [bg0, bg1] {
        cache
            .reserve_step(
                &[StepReserveItem {
                    handle: bg,
                    prev_seq_len: 0,
                    new_seq_len: 8,
                    is_new_admission: true,
                }],
                0,
            )
            .unwrap();
    }

    // Seed prefix [0..16) + ckpt@16 using SlotId(2) -> fixed_slot = 2, ckpt_slot = 0; then release SlotId(2).
    let h_seed = SlotHandle::new(SlotId(2), Generation(1));
    cache.bind_prefix(h_seed, &tok32, 0).unwrap();
    cache
        .reserve_step(
            &[StepReserveItem {
                handle: h_seed,
                prev_seq_len: 0,
                new_seq_len: 16,
                is_new_admission: true,
            }],
            0,
        )
        .unwrap();
    cache.commit_step(h_seed, 16, &tok32[..16]);
    assert!(cache.maybe_save_checkpoint(h_seed, 16));
    cache.release_request(h_seed);

    // Admit h_new on SlotId(3) -> pops fixed_slot = 2 (!= SlotId(3)) and restores ckpt_slot = 0.
    let h_new = SlotHandle::new(SlotId(3), Generation(1));
    let plan = cache.match_prefix(&tok32, 100);
    assert_eq!(plan.resume_position, 16);
    cache.bind_prefix(h_new, &tok32, 16).unwrap();

    let items = [StepReserveItem {
        handle: h_new,
        prev_seq_len: 16,
        new_seq_len: 32,
        is_new_admission: true,
    }];
    let step_plan = cache.reserve_step(&items, 0).unwrap();

    // Must emit BIND_SLOT(state_id, fixed_slot=2) before RESTORE_CKPT(state_id, ckpt_slot=0) for GDN and CONV.
    for state_id in [GDN_STATE, CONV_STATE] {
        let bind_idx = step_plan
            .state_ops
            .iter()
            .position(|op| {
                op.code == STATE_OP_BIND_SLOT
                    && op.slot == SlotId(3)
                    && unpack_state_op_arg(op.arg) == (state_id, 2)
            })
            .expect("missing STATE_OP_BIND_SLOT with fixed_slot=2");
        let restore_idx = step_plan
            .state_ops
            .iter()
            .position(|op| {
                op.code == STATE_OP_RESTORE_CKPT
                    && op.slot == SlotId(3)
                    && unpack_state_op_arg(op.arg) == (state_id, 0)
            })
            .expect("missing STATE_OP_RESTORE_CKPT with ckpt_slot=0");
        assert!(bind_idx < restore_idx);
    }

    // Rollback + release cleanly restores free_slots and unpins ckpt_slot.
    cache.rollback_step(&items, &step_plan);
    cache.release_request(h_new);
    assert_eq!(cache.free_slots(GDN_STATE), Some(2));
    assert_eq!(cache.pinned_ckpt_slots(GDN_STATE), Some(0));
    cache.release_request(bg0);
    cache.release_request(bg1);
    assert_eq!(cache.leaked_pages(), 0);

    // Part B: evict_one_ckpt trims leaf depth when shorter paged_blocks remain.
    // Use page_size=32 and ckpt_stride=16 with 48 tokens: full KV block ends at 32 while ckpt sits at 48.
    let mut cache_trim = CacheManager::new(
        vec![make_kv_spec(32, 16), make_gdn_spec(4, 1, Some(16))],
        true,
    );
    let tok48: Vec<u32> = (0..48).collect();
    let h_long = SlotHandle::new(SlotId(0), Generation(1));
    cache_trim.bind_prefix(h_long, &tok48, 0).unwrap();
    cache_trim
        .reserve_step(
            &[StepReserveItem {
                handle: h_long,
                prev_seq_len: 0,
                new_seq_len: 48,
                is_new_admission: true,
            }],
            0,
        )
        .unwrap();
    cache_trim.commit_step(h_long, 48, &tok48);
    cache_trim.release_request(h_long);
    assert_eq!(cache_trim.match_prefix(&tok48, 100).matched_tokens, 48);

    // Save a second prompt's checkpoint to evict the checkpoint at 48 while [0..32) KV block remains.
    let tok_other: Vec<u32> = (700..716).collect();
    let h_other = SlotHandle::new(SlotId(1), Generation(1));
    cache_trim.bind_prefix(h_other, &tok_other, 0).unwrap();
    cache_trim
        .reserve_step(
            &[StepReserveItem {
                handle: h_other,
                prev_seq_len: 0,
                new_seq_len: 16,
                is_new_admission: true,
            }],
            0,
        )
        .unwrap();
    cache_trim.commit_step(h_other, 16, &tok_other);
    cache_trim.release_request(h_other);

    // Leaf depth for tok48 must be trimmed to 32 (NOT stale 48).
    assert_eq!(cache_trim.match_prefix(&tok48, 100).matched_tokens, 32);
}

#[test]
fn try_new_rejects_incompatible_sliding_window_and_storage_prefix_combinations() {
    let bad_sw_paged = StateSpec {
        id: StateId(0),
        name: "sw_paged".to_string(),
        kind: StateKind::SlidingWindow,
        storage: StorageSpec::Paged {
            page_size: 16,
            num_pages: 8,
            bytes_per_page: 1024,
        },
        rollback: RollbackPolicy::Truncate,
        prefix: PrefixReusePolicy::PageAligned,
        window_size: Some(4),
        ckpt_stride: None,
    };
    assert!(matches!(
        CacheManager::try_new(vec![bad_sw_paged], true),
        Err(CacheError::InvalidState(_))
    ));

    let bad_paged_ckpt = StateSpec {
        id: StateId(0),
        name: "paged_ckpt".to_string(),
        kind: StateKind::AppendOnly,
        storage: StorageSpec::Paged {
            page_size: 16,
            num_pages: 8,
            bytes_per_page: 1024,
        },
        rollback: RollbackPolicy::CheckpointOrRecompute,
        prefix: PrefixReusePolicy::CheckpointBoundary,
        window_size: None,
        ckpt_stride: Some(16),
    };
    assert!(matches!(
        CacheManager::try_new(vec![bad_paged_ckpt], true),
        Err(CacheError::InvalidState(_))
    ));

    let bad_fixed_page_aligned = StateSpec {
        id: StateId(0),
        name: "fixed_page".to_string(),
        kind: StateKind::Recurrent,
        storage: StorageSpec::FixedSlot {
            num_slots: 4,
            bytes_per_slot: 512,
            ckpt_slots: 4,
        },
        rollback: RollbackPolicy::CheckpointOrRecompute,
        prefix: PrefixReusePolicy::PageAligned,
        window_size: None,
        ckpt_stride: None,
    };
    assert!(matches!(
        CacheManager::try_new(vec![bad_fixed_page_aligned], true),
        Err(CacheError::InvalidState(_))
    ));
}

#[test]
fn deferred_decode_overlap_and_mid_pipeline_eos_cancellation() {
    let specs = vec![make_kv_spec(16, 16)];
    let cfg = RuntimeConfig {
        layout: PlanLayout::new_core(0, 4, 256, 64, 0),
        max_prefill_tokens: 64,
        max_in_flight: 1,
        decode_headroom_pages: 0,
        recompute_cost_per_token: 100,
        cost_gate_enabled: true,
        states: specs.clone(),
        sync_rule: SyncRule::default(),
        runtime_generation: 1,
        decode_verify_width: 1,
    };

    let mut sched = Scheduler::new(cfg, CacheManager::new(specs, true));
    let mut rec = RecordingTarget::new();

    // 15 tokens + first generated token (501) -> hits page 0..16 boundary on decode step N.
    let prompt: Vec<u32> = (10..25).collect();
    let h1 = sched
        .submit(RequestInput {
            req_id: ReqId(1),
            prompt_tokens: prompt.clone(),
            max_new_tokens: 5,
            priority: 0,
        })
        .unwrap();
    let s1 = sched.schedule_step(1, &mut rec).unwrap().unwrap();
    assert_eq!(s1.header.step_mode, StepMode::Prefill as u32);
    sched.complete_step(s1.header.step_id, &[501], 0).unwrap();

    // Decode step N (consumes 501 at pos=15 -> seq_len=16, completes page 0!): schedule & defer.
    let s_dec1 = sched.schedule_step(2, &mut rec).unwrap().unwrap();
    assert_eq!(s_dec1.header.step_mode, StepMode::Decode as u32);
    let active1 = sched
        .complete_decode_deferred(s_dec1.header.step_id)
        .unwrap();
    assert_eq!(active1, vec![(ReqId(1), h1)]);

    // Decode step N+1 scheduled while N's real token is still in flight on GPU!
    let s_dec2 = sched.schedule_step(3, &mut rec).unwrap().unwrap();
    assert_eq!(s_dec2.header.step_mode, StepMode::Decode as u32);

    // Patch step N with real token 502 and EOS (bit 0) -> commits [prompt, 501] (16 tokens)
    // to RadixCache, and marks speculative step N+1 cancelled cleanly!
    let out1 = sched
        .patch_deferred_decode(s_dec1.header.step_id, &[502], 1)
        .unwrap();
    assert_eq!(out1.emitted.len(), 1);
    assert_eq!(out1.emitted[0].token_id, 502);
    assert!(out1.emitted[0].finished);
    assert_eq!(out1.finished, vec![(ReqId(1), h1)]);

    // Complete speculative step N+1: dropped cleanly with 0 leaked pages.
    let out2 = sched
        .complete_step(s_dec2.header.step_id, &[999], 0)
        .unwrap();
    assert!(out2.emitted.is_empty());
    assert_eq!(out2.cancelled, vec![(ReqId(1), h1)]);
    assert_eq!(sched.cache().leaked_pages(), 0);
    assert_eq!(sched.cache().active_pages(KV_STATE), Some(0));

    // Verify RadixCache published the true KV-stored prefix [prompt, 501] (16 tokens).
    let mut full_seq = prompt.clone();
    full_seq.push(501);
    let hit = sched.cache_mut().match_prefix(&full_seq, 100);
    assert_eq!(hit.matched_tokens, 16);
}

#[test]
fn test_cache_trim_uncommitted_releases_only_uncommitted_full_pages() {
    let specs = vec![make_kv_spec(4, 8)];
    let mut cache = CacheManager::new(specs, true);
    let h = SlotHandle::new(SlotId(0), Generation(1));
    let item = StepReserveItem {
        handle: h,
        prev_seq_len: 0,
        new_seq_len: 16,
        is_new_admission: true,
    };
    cache.reserve_step(&[item], 0).unwrap();
    assert_eq!(cache.free_pages(KV_STATE), Some(4));
    cache.commit_step(h, 6, &[1, 2, 3, 4, 5, 6]);
    cache.trim_uncommitted(h, 6);
    assert_eq!(cache.free_pages(KV_STATE), Some(6));
    assert_eq!(cache.active_pages(KV_STATE), Some(2));
    assert!(cache.request_page(h, KV_STATE, 1).is_some());
    assert!(cache.request_page(h, KV_STATE, 2).is_none());
    cache.trim_uncommitted(h, 6);
    assert_eq!(cache.free_pages(KV_STATE), Some(6));
    assert_eq!(cache.active_pages(KV_STATE), Some(2));

    // Bound prefix pages are retained even when committed_len is below them.
    let h2 = SlotHandle::new(SlotId(1), Generation(1));
    let tokens = [1, 2, 3, 4, 9, 10, 11, 12];
    cache.bind_prefix(h2, &tokens, 4).unwrap();
    let item2 = StepReserveItem {
        handle: h2,
        prev_seq_len: 4,
        new_seq_len: 16,
        is_new_admission: false,
    };
    cache.reserve_step(&[item2], 0).unwrap();
    assert!(cache.request_page(h2, KV_STATE, 0).is_some());
    let free_before = cache.free_pages(KV_STATE).unwrap();
    cache.trim_uncommitted(h2, 8);
    assert_eq!(cache.free_pages(KV_STATE), Some(free_before + 2));
    assert!(cache.request_page(h2, KV_STATE, 0).is_some());
    assert!(cache.request_page(h2, KV_STATE, 1).is_some());
    assert!(cache.request_page(h2, KV_STATE, 2).is_none());
    cache.trim_uncommitted(h2, 0);
    assert!(cache.request_page(h2, KV_STATE, 0).is_some());
    assert!(cache.request_page(h2, KV_STATE, 1).is_none());
    let free_after = cache.free_pages(KV_STATE).unwrap();
    cache.trim_uncommitted(h2, 0);
    assert_eq!(cache.free_pages(KV_STATE), Some(free_after));
    cache.release_request(h);
    cache.release_request(h2);
    assert_eq!(cache.active_pages(KV_STATE), Some(0));
}
