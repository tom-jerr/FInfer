use finfer_core::abi::{
    ExtensionFieldSpec, Field, FieldLayout, PlanFlags, PlanHeader, PlanLayout, ABI_VERSION,
    PLAN_RING_SLOTS,
};
use finfer_core::config::{RuntimeConfig, StepMode};
use finfer_core::ids::{Generation, ReqId, SlotHandle, SlotId, StateId};
use finfer_core::state::{
    PrefixReusePolicy, RestorePlan, RollbackPolicy, StateKind, StateSpec, StorageSpec,
};
use finfer_core::sync::{
    CollectiveKind, CollectivePhase, CollectiveSchedule, GroupId, IdlePolicy, SyncRule,
};

#[test]
fn plan_header_is_64b_aligned() {
    assert_eq!(core::mem::size_of::<PlanHeader>(), 64);
    assert_eq!(core::mem::align_of::<PlanHeader>(), 64);
    assert_eq!(ABI_VERSION, 0x4649_0002);
    assert_eq!(PLAN_RING_SLOTS, 4);
}

#[test]
fn plan_layout_is_128b_aligned_and_disjoint() {
    let layout = PlanLayout::new_core(0, 64, 2048, 256, 64);
    assert_eq!(layout.slot_bytes % 128, 0);
    assert!(layout.validate().is_ok());

    let fields = [
        layout.core.req_slots,
        layout.core.req_generations,
        layout.core.q_lens,
        layout.core.seq_lens,
        layout.core.token_ids,
        layout.core.page_delta_req_slots,
        layout.core.page_delta_logical_pages,
        layout.core.page_delta_physical_pages,
        layout.core.state_op_codes,
        layout.core.state_op_slots,
        layout.core.state_op_args,
    ];
    for f in &fields {
        assert!(f.offset >= 64);
        assert_eq!(f.offset % 128, 0);
        assert!(f.end_offset() <= layout.slot_bytes);
    }

    // Reject overlapping layout
    let mut bad_overlap = layout.clone();
    bad_overlap.core.req_generations.offset = bad_overlap.core.req_slots.offset;
    assert!(bad_overlap.validate().is_err());

    // Reject unaligned slot_bytes
    let mut bad_align = layout;
    bad_align.slot_bytes += 64;
    assert!(bad_align.validate().is_err());
}

#[test]
fn field_write_slice_enforces_alignment_and_capacity() {
    let layout = PlanLayout::new_core(0, 4, 8, 4, 2);
    let field = Field::<u32>::from_layout(layout.core.req_slots).unwrap();

    #[repr(C, align(128))]
    struct AlignedBuf([u8; 4096]);
    let mut buf = AlignedBuf([0u8; 4096]);
    assert!(layout.slot_bytes <= buf.0.len());

    // Valid write
    unsafe {
        field
            .write_slice(buf.0.as_mut_ptr(), layout.slot_bytes, &[10, 20, 30])
            .unwrap();
    }
    let slice: &[u32] = bytemuck::cast_slice(
        &buf.0[layout.core.req_slots.offset..layout.core.req_slots.offset + 12],
    );
    assert_eq!(slice, &[10, 20, 30]);

    // Exceeds capacity
    let too_many =
        unsafe { field.write_slice(buf.0.as_mut_ptr(), layout.slot_bytes, &[1, 2, 3, 4, 5]) };
    assert!(too_many.is_err());

    // Unaligned base pointer
    let unaligned_ptr = unsafe { buf.0.as_mut_ptr().add(1) };
    let unaligned = unsafe { field.write_slice(unaligned_ptr, layout.slot_bytes - 1, &[1, 2]) };
    assert!(unaligned.is_err());

    // Out-of-bounds slot_bytes
    let oob = unsafe {
        field.write_slice(
            buf.0.as_mut_ptr(),
            layout.core.req_slots.offset + 4,
            &[1, 2],
        )
    };
    assert!(oob.is_err());

    // Mismatched FieldLayout elem_bytes
    let bad_elem = FieldLayout {
        offset: 128,
        capacity: 4,
        elem_bytes: 8,
    };
    assert!(Field::<u32>::from_layout(bad_elem).is_err());
}

#[test]
fn plan_header_flags_and_bytemuck_roundtrip() {
    let flags = PlanFlags::HAS_PREFILL | PlanFlags::HAS_DECODE;
    let header = PlanHeader {
        step_id: 7,
        collective_epoch: 3,
        runtime_generation: 1,
        step_mode: StepMode::Prefill as u32,
        layout_id: 0,
        num_requests: 2,
        num_tokens: 128,
        num_page_updates: 8,
        num_state_ops: 0,
        flags: flags.bits(),
        abi_version: ABI_VERSION,
        _reserved: [0; 2],
    };
    let bytes = bytemuck::bytes_of(&header);
    assert_eq!(bytes.len(), 64);
    let parsed: &PlanHeader = bytemuck::from_bytes(bytes);
    assert_eq!(parsed.step_id, 7);
    assert_eq!(parsed.abi_version, ABI_VERSION);
    assert!(PlanFlags::from_bits_truncate(parsed.flags).contains(PlanFlags::HAS_PREFILL));
    assert!(!PlanFlags::from_bits_truncate(parsed.flags).contains(PlanFlags::IS_DUMMY));
}

#[test]
fn collective_schedule_rejects_cross_rank_order_deadlock_and_partial_skip() {
    let r0 = CollectiveSchedule {
        schedule_id: 0,
        idle_policy: IdlePolicy::ParticipateWithZeroCount,
        phases: vec![
            CollectivePhase {
                group_id: GroupId(0),
                op: CollectiveKind::AllReduce,
                order: 0,
            },
            CollectivePhase {
                group_id: GroupId(1),
                op: CollectiveKind::AllToAll,
                order: 1,
            },
        ],
    };
    let r1 = CollectiveSchedule {
        schedule_id: 0,
        idle_policy: IdlePolicy::ParticipateWithZeroCount,
        phases: vec![
            CollectivePhase {
                group_id: GroupId(1),
                op: CollectiveKind::AllToAll,
                order: 0,
            },
            CollectivePhase {
                group_id: GroupId(0),
                op: CollectiveKind::AllReduce,
                order: 1,
            },
        ],
    };
    assert!(CollectiveSchedule::validate_mesh_order(&[r0.clone(), r1]).is_err());

    // Matching order (even if vec elements appear in different order) passes
    let r0_unsorted = CollectiveSchedule {
        schedule_id: 1,
        idle_policy: IdlePolicy::ParticipateWithZeroCount,
        phases: vec![
            CollectivePhase {
                group_id: GroupId(1),
                op: CollectiveKind::AllToAll,
                order: 1,
            },
            CollectivePhase {
                group_id: GroupId(0),
                op: CollectiveKind::AllReduce,
                order: 0,
            },
        ],
    };
    assert!(CollectiveSchedule::validate_mesh_order(&[r0, r0_unsorted]).is_ok());

    let bad_skip = CollectiveSchedule {
        schedule_id: 1,
        idle_policy: IdlePolicy::SkipWhenGroupIdle,
        phases: vec![CollectivePhase {
            group_id: GroupId(0),
            op: CollectiveKind::AllReduce,
            order: 0,
        }],
    };
    assert!(bad_skip.validate_idle_participation(false).is_err());
    assert!(bad_skip.validate_idle_participation(true).is_ok());
}

#[test]
fn ids_state_and_runtime_config_roundtrip() {
    let handle = SlotHandle {
        slot: SlotId(3),
        gen: Generation(9),
    };
    assert_eq!(ReqId(42).0, 42);
    assert_eq!(handle.slot.0, 3);
    assert_eq!(handle.gen.0, 9);

    let spec = StateSpec {
        id: StateId(0),
        name: "paged_kv".to_string(),
        kind: StateKind::AppendOnly,
        storage: StorageSpec::Paged {
            page_size: 16,
            num_pages: 512,
            bytes_per_page: 16384,
        },
        rollback: RollbackPolicy::Truncate,
        prefix: PrefixReusePolicy::PageAligned,
        window_size: None,
        ckpt_stride: None,
    };

    let restore = RestorePlan {
        matched_tokens: 8192,
        resume_position: 6144,
        restore_ops: 2,
        recompute_from: 6144,
        estimated_reuse_cost: 100,
        estimated_recompute_cost: 1000,
    };
    assert_eq!(restore.resume_position, restore.recompute_from);

    let cfg = RuntimeConfig {
        layout: PlanLayout::new_core(0, 16, 2048, 256, 32),
        max_prefill_tokens: 512,
        max_in_flight: 1,
        decode_headroom_pages: 4,
        recompute_cost_per_token: 10,
        cost_gate_enabled: true,
        states: vec![spec],
        sync_rule: SyncRule::default(),
        runtime_generation: 1,
        decode_verify_width: 1,
    };
    assert!(cfg.validate().is_ok());

    let json = serde_json::to_string(&cfg).unwrap();
    let decoded: RuntimeConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, cfg);

    assert_eq!(StepMode::from_u32(0), Some(StepMode::Idle));
    assert_eq!(StepMode::from_u32(1), Some(StepMode::Prefill));
    assert_eq!(StepMode::from_u32(2), Some(StepMode::Decode));
    assert_eq!(StepMode::from_u32(3), Some(StepMode::Mixed));
    assert_eq!(StepMode::from_u32(4), None);

    let mut bad_flight = cfg.clone();
    bad_flight.max_in_flight = 0;
    assert!(bad_flight.validate().is_err());

    let mut over_flight = cfg.clone();
    over_flight.max_in_flight = PLAN_RING_SLOTS + 1;
    assert!(over_flight.validate().is_err());
}

#[test]
fn plan_layout_handles_zero_state_ops_and_extensions() {
    let zero_ops = PlanLayout::new_core(1, 8, 64, 16, 0);
    assert!(zero_ops.validate().is_ok());

    let mut with_ext = zero_ops.clone();
    let ext_offset = with_ext.slot_bytes;
    with_ext.slot_bytes += 128;
    with_ext.extensions.push(ExtensionFieldSpec {
        name: "custom_scores".to_string(),
        producer: "scheduler".to_string(),
        consumer: "custom_adapter".to_string(),
        layout: FieldLayout {
            offset: ext_offset,
            capacity: 8,
            elem_bytes: 4,
        },
    });
    assert!(with_ext.validate().is_ok());

    // Overlapping extension must fail
    with_ext.extensions[0].layout.offset = with_ext.core.req_slots.offset;
    assert!(with_ext.validate().is_err());
}

#[test]
fn runtime_config_validates_decode_verify_width_and_token_capacity() {
    let layout = PlanLayout::new_core(0, 2, 8, 16, 0);
    let mut cfg = RuntimeConfig {
        layout: layout.clone(),
        max_prefill_tokens: 8,
        max_in_flight: 1,
        decode_headroom_pages: 0,
        recompute_cost_per_token: 4,
        cost_gate_enabled: true,
        states: vec![],
        sync_rule: SyncRule::default(),
        runtime_generation: 1,
        decode_verify_width: 0,
    };
    assert!(cfg.validate().is_err());

    cfg.decode_verify_width = 4;
    assert!(cfg.validate().is_ok());

    cfg.layout = PlanLayout::new_core(0, 2, 7, 16, 0);
    assert!(cfg.validate().is_err());
}

#[test]
fn finfer_core_contains_no_model_or_backend_specific_names() {
    let sources = [
        include_str!("../src/lib.rs"),
        include_str!("../src/ids.rs"),
        include_str!("../src/abi.rs"),
        include_str!("../src/state.rs"),
        include_str!("../src/sync.rs"),
        include_str!("../src/config.rs"),
    ];
    let forbidden = ["qwen", "deepseek", "llama", "kv_indptr", "flashinfer"];
    for src in sources {
        let lower = src.to_ascii_lowercase();
        for token in forbidden {
            assert!(
                !lower.contains(token),
                "forbidden token '{token}' found in finfer-core source"
            );
        }
    }
}
