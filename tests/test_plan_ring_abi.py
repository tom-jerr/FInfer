from __future__ import annotations

from pathlib import Path
import struct
import sys

_PYTHON_ROOT = str(Path(__file__).resolve().parents[1] / "python")
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

import pytest
import torch

from finfer import _finfer_core
from finfer.runtime.plan_ring import PlanRing
from finfer.specs import (
    ABI_VERSION,
    PLAN_RING_SLOTS,
    PagedStorageSpec,
    PlanFlags,
    PlanLayoutSpec,
    PrefixReusePolicy,
    RollbackPolicy,
    RuntimeConfigSpec,
    StateKind,
    StateSpec,
    StepMode,
)


def _make_test_config(
    *,
    max_batch: int = 4,
    max_tokens: int = 64,
    max_page_updates: int = 32,
    max_state_ops: int = 4,
    max_prefill_tokens: int = 8,
    num_pages: int = 32,
    page_size: int = 4,
    runtime_generation: int = 9,
    decode_verify_width: int = 1,
) -> RuntimeConfigSpec:
    layout = PlanLayoutSpec.new_core(
        layout_id=7,
        max_batch=max_batch,
        max_tokens=max_tokens,
        max_page_updates=max_page_updates,
        max_state_ops=max_state_ops,
    )
    kv_spec = StateSpec(
        id=0,
        name="paged_kv",
        kind=StateKind.APPEND_ONLY,
        storage=PagedStorageSpec(
            page_size=page_size,
            num_pages=num_pages,
            bytes_per_page=1024,
        ),
        rollback=RollbackPolicy.TRUNCATE,
        prefix=PrefixReusePolicy.PAGE_ALIGNED,
    )
    return RuntimeConfigSpec(
        layout=layout,
        max_prefill_tokens=max_prefill_tokens,
        max_in_flight=1,
        decode_headroom_pages=0,
        recompute_cost_per_token=4,
        cost_gate_enabled=True,
        states=[kv_spec],
        runtime_generation=runtime_generation,
        decode_verify_width=decode_verify_width,
    )


def test_runtime_config_spec_includes_decode_verify_width() -> None:
    cfg = _make_test_config(decode_verify_width=1)
    assert cfg.decode_verify_width == 1
    assert cfg.to_dict()["decode_verify_width"] == 1


def test_review_focus_1_buffer_and_layout_validation() -> None:
    cfg = _make_test_config()
    ring = PlanRing(cfg.layout)
    sentinel = torch.full_like(ring.buffer, 0xA5)
    ring.buffer.copy_(sentinel)
    cfg_json = cfg.to_json()

    # Null pointer rejected before touching memory
    with pytest.raises(ValueError):
        _finfer_core.PyEngineCore(
            cfg_json, 0, ring.ring_bytes, ring.slot_bytes, ring.num_slots
        )

    # Unaligned ring_ptr (ptr + 1, ptr + 32) rejected without writing memory
    for offset in (1, 32):
        with pytest.raises(ValueError):
            _finfer_core.PyEngineCore(
                cfg_json,
                ring.ptr + offset,
                ring.ring_bytes - offset,
                ring.slot_bytes,
                ring.num_slots,
            )

    # Undersized ring_bytes < num_slots * slot_bytes rejected
    with pytest.raises(ValueError):
        _finfer_core.PyEngineCore(
            cfg_json,
            ring.ptr,
            ring.num_slots * ring.slot_bytes - 1,
            ring.slot_bytes,
            ring.num_slots,
        )

    # Wrong num_slots != 4 rejected
    for bad_slots in (0, 3, 5):
        with pytest.raises(ValueError):
            _finfer_core.PyEngineCore(
                cfg_json, ring.ptr, ring.ring_bytes, ring.slot_bytes, bad_slots
            )

    # Mismatched slot_bytes rejected
    with pytest.raises(ValueError):
        _finfer_core.PyEngineCore(
            cfg_json, ring.ptr, ring.ring_bytes, ring.slot_bytes + 128, ring.num_slots
        )

    # Mismatched core field capacity against max_batch rejected (Task 1 parked invariant)
    bad_cfg_dict = cfg.to_dict()
    bad_cfg_dict["layout"]["core"]["req_slots"]["capacity"] = cfg.layout.max_batch - 1
    import json

    with pytest.raises(ValueError):
        _finfer_core.PyEngineCore(
            json.dumps(bad_cfg_dict),
            ring.ptr,
            ring.ring_bytes,
            ring.slot_bytes,
            ring.num_slots,
        )

    # Ensure zero memory corruption on any failed init
    assert torch.equal(ring.buffer, sentinel)


def test_python_plan_ring_rejects_unsafe_buffers() -> None:
    cfg = _make_test_config()
    layout = cfg.layout
    total_bytes = PLAN_RING_SLOTS * layout.slot_bytes

    # Unpinned CPU tensor rejected
    unpinned = torch.empty(total_bytes, dtype=torch.uint8, pin_memory=False)
    with pytest.raises(ValueError):
        PlanRing(layout, buffer=unpinned)

    # Wrong dtype rejected
    wrong_dtype = torch.empty(total_bytes, dtype=torch.int32, pin_memory=True)
    with pytest.raises(ValueError):
        PlanRing(layout, buffer=wrong_dtype)

    # Non-contiguous pinned tensor rejected
    pinned_2d = torch.empty((total_bytes, 2), dtype=torch.uint8, pin_memory=True)
    non_contig = pinned_2d[:, 0]
    assert not non_contig.is_contiguous()
    with pytest.raises(ValueError):
        PlanRing(layout, buffer=non_contig)

    # Non-CPU (CUDA) tensor rejected
    if torch.cuda.is_available():
        cuda_buf = torch.empty(total_bytes, dtype=torch.uint8, device="cuda")
        with pytest.raises(ValueError):
            PlanRing(layout, buffer=cuda_buf)

    # Undersized pinned buffer rejected
    undersized = torch.empty(total_bytes - 1, dtype=torch.uint8, pin_memory=True)
    with pytest.raises(ValueError):
        PlanRing(layout, buffer=undersized)


def test_zero_copy_plan_ring_parity_across_wrap_around() -> None:
    cfg = _make_test_config(
        max_batch=4,
        max_tokens=64,
        max_page_updates=32,
        max_state_ops=4,
        max_prefill_tokens=8,
        num_pages=32,
        page_size=4,
        runtime_generation=9,
    )
    ring = PlanRing(cfg.layout)
    orig_ptr = ring.buffer.data_ptr()
    assert ring.buffer.is_pinned()
    assert ring.buffer.device.type == "cpu"
    assert ring.buffer.is_contiguous()

    core = _finfer_core.PyEngineCore(
        cfg.to_json(), ring.ptr, ring.ring_bytes, ring.slot_bytes, ring.num_slots
    )

    assert core.schedule_step(0) is None

    h1 = core.submit_request(101, [10, 11, 12, 13, 14, 15], max_new_tokens=4, priority=1)
    h2 = core.submit_request(102, [20, 21, 22, 23, 24], max_new_tokens=4, priority=0)
    assert h1 == (0, 1)
    assert h2 == (1, 1)
    assert core.live_requests() == 2

    def _raw_header(slot: int) -> tuple[int, ...]:
        base = slot * ring.slot_bytes
        raw = bytes(ring.buffer[base : base + 64].tolist())
        return struct.unpack("<3Q10I", raw)

    # Step 1 (ring_slot=0): Prefill chunk (6 tokens for req 101 + 2 tokens for req 102)
    step1 = core.schedule_step(epoch=42)
    assert step1 == (0, 1, int(StepMode.PREFILL), 2, 8, 3, 0)
    v1 = ring.view(step1[0], step1)
    raw1 = _raw_header(0)
    assert raw1[:11] == (
        1,
        42,
        9,
        int(StepMode.PREFILL),
        7,
        2,
        8,
        3,
        0,
        int(PlanFlags.HAS_PREFILL),
        ABI_VERSION,
    )
    assert v1.step_id == 1
    assert v1.collective_epoch == 42
    assert v1.runtime_generation == 9
    assert v1.step_mode == int(StepMode.PREFILL)
    assert v1.layout_id == 7
    assert v1.num_requests == 2
    assert v1.num_tokens == 8
    assert v1.num_page_updates == 3
    assert v1.num_state_ops == 0
    assert v1.flags == int(PlanFlags.HAS_PREFILL)
    assert v1.abi_version == ABI_VERSION
    assert v1.req_slots.tolist() == [0, 1]
    assert v1.req_generations.tolist() == [1, 1]
    assert v1.q_lens.tolist() == [6, 2]
    assert v1.seq_lens.tolist() == [6, 2]
    assert v1.token_ids.tolist() == [10, 11, 12, 13, 14, 15, 20, 21]
    assert v1.page_delta_req_slots.tolist() == [0, 0, 1]
    assert v1.page_delta_logical_pages.tolist() == [0, 1, 0]
    assert len(set(v1.page_delta_physical_pages.tolist())) == 3
    # Zero-copy pointer invariance
    slot0_base = orig_ptr + 0 * ring.slot_bytes
    assert v1.req_slots.data_ptr() == slot0_base + cfg.layout.core.req_slots.offset
    assert v1.token_ids.data_ptr() == slot0_base + cfg.layout.core.token_ids.offset
    assert ring.buffer.data_ptr() == orig_ptr

    emitted1 = core.complete_step(step1[1], [901, 0], 0)
    assert emitted1 == [(101, 901, 0)]

    # Step 2 (ring_slot=1): Decode step for req 101 (alternates Decode after Prefill)
    step2 = core.schedule_step(epoch=43)
    assert step2 == (1, 2, int(StepMode.DECODE), 1, 1, 0, 0)
    v2 = ring.view(step2[0], step2)
    assert v2.collective_epoch == 43
    assert v2.flags == int(PlanFlags.HAS_DECODE)
    assert v2.req_slots.tolist() == [0]
    assert v2.q_lens.tolist() == [1]
    assert v2.seq_lens.tolist() == [7]
    assert v2.token_ids.tolist() == [901]
    assert v2.page_delta_req_slots.numel() == 0
    assert v2.req_slots.data_ptr() == orig_ptr + ring.slot_bytes + cfg.layout.core.req_slots.offset
    emitted2 = core.complete_step(step2[1], [902], 0)
    assert emitted2 == [(101, 902, 0)]

    # Step 3 (ring_slot=2): Remaining Prefill for req 102 ([22, 23, 24], needs 1 new page)
    step3 = core.schedule_step(epoch=44)
    assert step3 == (2, 3, int(StepMode.PREFILL), 1, 3, 1, 0)
    v3 = ring.view(step3[0], step3)
    assert v3.req_slots.tolist() == [1]
    assert v3.q_lens.tolist() == [3]
    assert v3.seq_lens.tolist() == [5]
    assert v3.token_ids.tolist() == [22, 23, 24]
    assert v3.page_delta_req_slots.tolist() == [1]
    assert v3.page_delta_logical_pages.tolist() == [1]
    emitted3 = core.complete_step(step3[1], [801], 0)
    assert emitted3 == [(102, 801, 0)]

    # Step 4 (ring_slot=3): Batched Decode for both req 101 & req 102
    step4 = core.schedule_step(epoch=45)
    assert step4 == (3, 4, int(StepMode.DECODE), 2, 2, 0, 0)
    v4 = ring.view(step4[0], step4)
    assert v4.req_slots.tolist() == [0, 1]
    assert v4.q_lens.tolist() == [1, 1]
    assert v4.seq_lens.tolist() == [8, 6]
    assert v4.token_ids.tolist() == [902, 801]
    emitted4 = core.complete_step(step4[1], [903, 802], 0)
    assert emitted4 == [(101, 903, 0), (102, 802, 0)]

    # Step 5 (ring_slot=0 - K=4 wrap-around!): req 101 reaches seq_len=9 (needs page 2), req 102 seq_len=7
    step5 = core.schedule_step(epoch=46)
    assert step5 == (0, 5, int(StepMode.DECODE), 2, 2, 1, 0)
    v5 = ring.view(step5[0], step5)
    assert v5.step_id == 5
    assert v5.collective_epoch == 46
    assert v5.req_slots.tolist() == [0, 1]
    assert v5.seq_lens.tolist() == [9, 7]
    assert v5.token_ids.tolist() == [903, 802]
    assert v5.page_delta_req_slots.tolist() == [0]
    assert v5.page_delta_logical_pages.tolist() == [2]
    assert v5.req_slots.data_ptr() == orig_ptr + cfg.layout.core.req_slots.offset
    emitted5 = core.complete_step(step5[1], [904, 803], 0)
    assert emitted5 == [(101, 904, 1), (102, 803, 0)]

    # Step 6 (ring_slot=1 - wrapped around): req 102 final decode token
    step6 = core.schedule_step(epoch=47)
    assert step6 == (1, 6, int(StepMode.DECODE), 1, 1, 0, 0)
    v6 = ring.view(step6[0], step6)
    assert v6.req_slots.tolist() == [1]
    assert v6.seq_lens.tolist() == [8]
    assert v6.token_ids.tolist() == [803]
    emitted6 = core.complete_step(step6[1], [804], 0)
    assert emitted6 == [(102, 804, 1)]

    assert core.schedule_step(epoch=48) is None
    assert core.live_requests() == 0
    assert core.active_pages(0) == 0
    assert core.leaked_pages() == 0
    assert core.available_pages(0) == 32
    assert ring.buffer.data_ptr() == orig_ptr


def test_cancel_request_and_stale_handle_rejection() -> None:
    cfg = _make_test_config()
    ring = PlanRing(cfg.layout)
    core = _finfer_core.PyEngineCore(
        cfg.to_json(), ring.ptr, ring.ring_bytes, ring.slot_bytes, ring.num_slots
    )
    slot, gen = core.submit_request(1, [5, 6, 7], max_new_tokens=4)
    core.cancel_request(slot, gen)
    assert core.live_requests() == 0
    assert core.schedule_step(0) is None
    with pytest.raises(ValueError):
        core.cancel_request(slot, gen)


def test_state_ops_and_eos_mask_roundtrip() -> None:
    from finfer.specs import FixedSlotStorageSpec

    layout = PlanLayoutSpec.new_core(
        layout_id=11,
        max_batch=4,
        max_tokens=32,
        max_page_updates=16,
        max_state_ops=8,
    )
    kv_spec = StateSpec(
        id=0,
        name="paged_kv",
        kind=StateKind.APPEND_ONLY,
        storage=PagedStorageSpec(page_size=4, num_pages=16, bytes_per_page=1024),
        rollback=RollbackPolicy.TRUNCATE,
        prefix=PrefixReusePolicy.PAGE_ALIGNED,
    )
    rec_spec = StateSpec(
        id=1,
        name="recurrent_state",
        kind=StateKind.RECURRENT,
        storage=FixedSlotStorageSpec(num_slots=4, bytes_per_slot=512, ckpt_slots=4),
        rollback=RollbackPolicy.CHECKPOINT_OR_RECOMPUTE,
        prefix=PrefixReusePolicy.CHECKPOINT_BOUNDARY,
        ckpt_stride=4,
    )
    cfg = RuntimeConfigSpec(
        layout=layout,
        max_prefill_tokens=16,
        max_in_flight=1,
        decode_headroom_pages=0,
        recompute_cost_per_token=4,
        cost_gate_enabled=True,
        states=[kv_spec, rec_spec],
        runtime_generation=3,
    )
    ring = PlanRing(layout)
    core = _finfer_core.PyEngineCore(
        cfg.to_json(), ring.ptr, ring.ring_bytes, ring.slot_bytes, ring.num_slots
    )
    core.submit_request(77, [1, 2, 3, 4], max_new_tokens=8)
    step = core.schedule_step(0)
    assert step is not None
    view = ring.view(step[0], step)
    assert view.num_state_ops > 0
    assert view.state_op_codes.numel() == view.num_state_ops
    assert view.state_op_slots.tolist() == [0] * view.num_state_ops
    assert view.state_op_args.numel() == view.num_state_ops
    # Signal EOS via eos_mask=1 on step completion -> finishes immediately despite max_new_tokens=8
    emitted = core.complete_step(view.step_id, [151645], eos_mask=1)
    assert emitted == [(77, 151645, 1)]
    assert core.live_requests() == 0
    assert core.leaked_pages() == 0


def test_zero_state_ops_layout_and_batch_full_rejection() -> None:
    cfg = _make_test_config(max_batch=2, max_state_ops=0)
    ring = PlanRing(cfg.layout)
    core = _finfer_core.PyEngineCore(
        cfg.to_json(), ring.ptr, ring.ring_bytes, ring.slot_bytes, ring.num_slots
    )
    core.submit_request(1, [10, 11], max_new_tokens=1)
    core.submit_request(2, [12, 13], max_new_tokens=1)
    with pytest.raises(RuntimeError):
        core.submit_request(3, [14, 15], max_new_tokens=1)

    step = core.schedule_step(0)
    assert step is not None
    view = ring.view(step[0], step)
    assert view.state_op_codes.numel() == 0
    assert view.state_op_slots.numel() == 0
    assert view.state_op_args.numel() == 0
    assert core.complete_step(view.step_id, [99, 100], 0) == [(1, 99, 1), (2, 100, 1)]
    assert core.live_requests() == 0
    assert core.available_pages(0) == 32


def test_pyengine_complete_decode_step_blocks_roundtrip() -> None:
    cfg = _make_test_config(
        max_batch=2,
        max_tokens=16,
        max_prefill_tokens=8,
        max_page_updates=16,
        num_pages=16,
        page_size=4,
        decode_verify_width=4,
    )
    ring = PlanRing(cfg.layout)
    core = _finfer_core.PyEngineCore(
        cfg.to_json(), ring.ptr, ring.ring_bytes, ring.slot_bytes, ring.num_slots
    )
    _slot, _gen = core.submit_request(7, [10, 11, 12], 8)

    hdr = core.schedule_step(0)
    assert hdr is not None
    plan = ring.view(hdr[0], hdr)
    prefill_emitted = core.complete_step(plan.step_id, [100], 0)
    assert prefill_emitted == [(7, 100, 0)]

    hdr = core.schedule_step(0)
    assert hdr is not None
    plan = ring.view(hdr[0], hdr)
    assert plan.is_decode
    assert plan.q_lens.tolist() == [4]
    assert plan.token_ids.tolist() == [100, 0, 0, 0]
    emitted = core.complete_decode_step_blocks(plan.step_id, [201, 202, 203], [3], 0)
    assert emitted == [(7, 201, 0), (7, 202, 0), (7, 203, 0)]

    hdr = core.schedule_step(0)
    assert hdr is not None
    next_plan = ring.view(hdr[0], hdr)
    assert next_plan.seq_lens.tolist() == [10]  # prompt 3 + emitted 3 + W 4
    assert next_plan.token_ids.tolist()[0] == 203


def test_pyengine_complete_decode_step_blocks_validation_is_atomic() -> None:
    cfg = _make_test_config(
        max_batch=2,
        max_tokens=16,
        max_prefill_tokens=8,
        max_page_updates=16,
        num_pages=16,
        page_size=4,
        decode_verify_width=4,
    )
    ring = PlanRing(cfg.layout)
    core = _finfer_core.PyEngineCore(
        cfg.to_json(), ring.ptr, ring.ring_bytes, ring.slot_bytes, ring.num_slots
    )
    request_id = 5
    core.submit_request(request_id, [10, 11, 12], 8)

    hdr = core.schedule_step(0)
    assert hdr is not None
    plan = ring.view(hdr[0], hdr)
    assert core.complete_step(plan.step_id, [100], 0) == [(request_id, 100, 0)]

    hdr = core.schedule_step(0)
    assert hdr is not None
    plan = ring.view(hdr[0], hdr)
    assert plan.is_decode

    with pytest.raises(ValueError):
        core.complete_decode_step_blocks(plan.step_id, [201, 202], [3], 0)
    with pytest.raises(ValueError):
        core.complete_decode_step_blocks(plan.step_id, [201], [2], 0)
    with pytest.raises(ValueError):
        core.complete_decode_step_blocks(plan.step_id, [], [], 0)

    emitted = core.complete_decode_step_blocks(plan.step_id, [201, 202], [2], 0)
    assert emitted == [(request_id, 201, 0), (request_id, 202, 0)]

    hdr = core.schedule_step(0)
    assert hdr is not None
    plan = ring.view(hdr[0], hdr)
    assert core.complete_decode_step_blocks(plan.step_id, [203], [1], 1) == [
        (request_id, 203, 1)
    ]
    assert core.live_requests() == 0


def test_pyengine_abort_step_and_discard_deferred() -> None:
    cfg = _make_test_config(
        max_batch=2,
        max_tokens=16,
        max_prefill_tokens=8,
        max_page_updates=16,
        num_pages=16,
        page_size=4,
        decode_verify_width=4,
    )
    ring = PlanRing(cfg.layout)
    core = _finfer_core.PyEngineCore(
        cfg.to_json(), ring.ptr, ring.ring_bytes, ring.slot_bytes, ring.num_slots
    )
    slot, gen = core.submit_request(7, [10, 11, 12], 8)
    hdr = core.schedule_step(0)
    assert hdr is not None
    plan = ring.view(hdr[0], hdr)
    assert core.complete_step(plan.step_id, [100], 0) == [(7, 100, 0)]
    hdr = core.schedule_step(0)
    assert hdr is not None
    plan_n = ring.view(hdr[0], hdr)
    core.complete_decode_deferred_blocks(plan_n.step_id)
    hdr = core.schedule_step(0)
    assert hdr is not None
    plan_n1 = ring.view(hdr[0], hdr)
    assert plan_n1.is_decode

    assert core.abort_step(plan_n.step_id) == [(7, slot, gen)]
    assert core.live_requests() == 0
    assert core.active_pages(0) == 0
    assert core.leaked_pages() == 0
    assert core.available_pages(0) == 16
    assert core.schedule_step(0) is None
    with pytest.raises(ValueError):
        core.abort_step(plan_n.step_id)
    with pytest.raises(ValueError):
        core.discard_deferred(plan_n.step_id)

    # Aborted slot is reusable with a bumped generation; discard_deferred cleans a
    # deferred step through the same abort path.
    slot2, gen2 = core.submit_request(8, [20, 21], 4)
    assert slot2 == slot
    assert gen2 == gen + 1
    hdr = core.schedule_step(0)
    assert hdr is not None
    plan_p2 = ring.view(hdr[0], hdr)
    assert core.complete_step(plan_p2.step_id, [101], 0) == [(8, 101, 0)]
    hdr = core.schedule_step(0)
    assert hdr is not None
    plan_n2 = ring.view(hdr[0], hdr)
    core.complete_decode_deferred_blocks(plan_n2.step_id)
    assert core.discard_deferred(plan_n2.step_id) == [(8, slot2, gen2)]
    assert core.live_requests() == 0
    assert core.active_pages(0) == 0
    assert core.leaked_pages() == 0
    assert core.available_pages(0) == 16


def test_pyengine_deferred_blocks_roundtrip_and_retry() -> None:
    cfg = _make_test_config(
        max_batch=2,
        max_tokens=16,
        max_prefill_tokens=8,
        max_page_updates=16,
        num_pages=16,
        page_size=4,
        decode_verify_width=4,
    )
    ring = PlanRing(cfg.layout)
    core = _finfer_core.PyEngineCore(
        cfg.to_json(), ring.ptr, ring.ring_bytes, ring.slot_bytes, ring.num_slots
    )
    _slot, _gen = core.submit_request(7, [10, 11, 12], 8)

    hdr = core.schedule_step(0)
    assert hdr is not None
    plan = ring.view(hdr[0], hdr)
    assert core.complete_step(plan.step_id, [100], 0) == [(7, 100, 0)]

    hdr = core.schedule_step(0)
    assert hdr is not None
    plan_n = ring.view(hdr[0], hdr)
    assert plan_n.is_decode
    assert plan_n.seq_lens.tolist() == [7]
    deferred = core.complete_decode_deferred_blocks(plan_n.step_id)
    assert len(deferred) == 1
    assert deferred[0][0] == 7

    hdr = core.schedule_step(0)
    assert hdr is not None
    plan_n1 = ring.view(hdr[0], hdr)
    assert plan_n1.is_decode
    assert plan_n1.seq_lens.tolist() == [11]
    assert plan_n1.token_ids.tolist() == [0, 0, 0, 0]

    emitted = core.patch_deferred_decode_blocks(plan_n.step_id, [201, 202], [2], 0)
    assert emitted == [(7, 201, 0), (7, 202, 0)]

    deferred2 = core.complete_decode_deferred_blocks(plan_n1.step_id)
    assert len(deferred2) == 1
    with pytest.raises(ValueError):
        core.patch_deferred_decode_blocks(plan_n1.step_id, [203], [2], 0)
    with pytest.raises(ValueError):
        core.patch_deferred_decode_blocks(plan_n1.step_id, [], [0], 0)
    emitted = core.patch_deferred_decode_blocks(plan_n1.step_id, [203], [1], 1)
    assert emitted == [(7, 203, 1)]
    assert core.live_requests() == 0
    assert core.leaked_pages() == 0
