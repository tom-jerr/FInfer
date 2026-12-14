//! Zero-copy `PlanTarget` writer into Python-allocated pinned host `PlanRing`.

use core::mem::{align_of, size_of};

use finfer_control::scheduler::{PlanPayload, PlanTarget};
use finfer_core::abi::{Field, PlanHeader, PlanLayout, ABI_VERSION, PLAN_RING_SLOTS};
use finfer_core::ContractError;

/// Verifies every `CoreOffsets` field capacity matches `PlanLayout`'s top-level bounds.
pub fn validate_core_capacities(layout: &PlanLayout) -> Result<(), ContractError> {
    let checks = [
        (
            "req_slots",
            layout.core.req_slots.capacity,
            layout.max_batch,
        ),
        (
            "req_generations",
            layout.core.req_generations.capacity,
            layout.max_batch,
        ),
        ("q_lens", layout.core.q_lens.capacity, layout.max_batch),
        ("seq_lens", layout.core.seq_lens.capacity, layout.max_batch),
        (
            "token_ids",
            layout.core.token_ids.capacity,
            layout.max_tokens,
        ),
        (
            "page_delta_req_slots",
            layout.core.page_delta_req_slots.capacity,
            layout.max_page_updates,
        ),
        (
            "page_delta_logical_pages",
            layout.core.page_delta_logical_pages.capacity,
            layout.max_page_updates,
        ),
        (
            "page_delta_physical_pages",
            layout.core.page_delta_physical_pages.capacity,
            layout.max_page_updates,
        ),
        (
            "state_op_codes",
            layout.core.state_op_codes.capacity,
            layout.max_state_ops,
        ),
        (
            "state_op_slots",
            layout.core.state_op_slots.capacity,
            layout.max_state_ops,
        ),
        (
            "state_op_args",
            layout.core.state_op_args.capacity,
            layout.max_state_ops,
        ),
    ];

    for (field, actual, expected) in checks {
        if actual != expected {
            return Err(ContractError::InvalidFieldSpec {
                field: field.to_string(),
                detail: format!("capacity {actual} does not match layout bound {expected}"),
            });
        }
    }
    Ok(())
}

/// Zero-copy writer directly targeting a pinned host `PlanRing` buffer.
#[derive(Debug, Clone)]
pub struct PinnedRingWriter {
    ring_ptr: usize,
    ring_bytes: usize,
    slot_bytes: usize,
    num_slots: usize,
    writes: u64,
    req_slots: Field<u32>,
    req_generations: Field<u32>,
    q_lens: Field<u32>,
    seq_lens: Field<u32>,
    token_ids: Field<u32>,
    page_delta_req_slots: Field<u32>,
    page_delta_logical_pages: Field<u32>,
    page_delta_physical_pages: Field<u32>,
    state_op_codes: Field<u32>,
    state_op_slots: Field<u32>,
    state_op_args: Field<u32>,
}

impl PinnedRingWriter {
    /// Validates pointer alignment, ring bounds, and layout fields before storing `ring_ptr`.
    pub fn new(
        layout: &PlanLayout,
        ring_ptr: usize,
        ring_bytes: usize,
        slot_bytes: usize,
        num_slots: usize,
    ) -> Result<Self, ContractError> {
        layout.validate()?;
        validate_core_capacities(layout)?;

        let header_align = align_of::<PlanHeader>();
        if ring_ptr == 0 || !ring_ptr.is_multiple_of(header_align) {
            return Err(ContractError::UnalignedPointer {
                field: "ring_ptr",
                align: header_align,
                addr: ring_ptr,
            });
        }
        if num_slots != PLAN_RING_SLOTS {
            return Err(ContractError::InvalidConfig {
                detail: format!("num_slots must be {PLAN_RING_SLOTS}, got {num_slots}"),
            });
        }
        if slot_bytes != layout.slot_bytes {
            return Err(ContractError::InvalidConfig {
                detail: format!(
                    "slot_bytes mismatch: layout requires {}, got {slot_bytes}",
                    layout.slot_bytes
                ),
            });
        }

        let required_bytes =
            num_slots
                .checked_mul(slot_bytes)
                .ok_or_else(|| ContractError::InvalidConfig {
                    detail: "num_slots * slot_bytes overflow".to_string(),
                })?;
        if ring_bytes < required_bytes {
            return Err(ContractError::OutOfBounds {
                field: "plan_ring",
                offset: 0,
                len_bytes: required_bytes,
                slot_bytes: ring_bytes,
            });
        }
        if ring_ptr.checked_add(required_bytes).is_none() {
            return Err(ContractError::InvalidConfig {
                detail: "ring_ptr + required_bytes overflows address space".to_string(),
            });
        }

        let core = &layout.core;
        Ok(Self {
            ring_ptr,
            ring_bytes,
            slot_bytes,
            num_slots,
            writes: 0,
            req_slots: Field::from_layout(core.req_slots)?,
            req_generations: Field::from_layout(core.req_generations)?,
            q_lens: Field::from_layout(core.q_lens)?,
            seq_lens: Field::from_layout(core.seq_lens)?,
            token_ids: Field::from_layout(core.token_ids)?,
            page_delta_req_slots: Field::from_layout(core.page_delta_req_slots)?,
            page_delta_logical_pages: Field::from_layout(core.page_delta_logical_pages)?,
            page_delta_physical_pages: Field::from_layout(core.page_delta_physical_pages)?,
            state_op_codes: Field::from_layout(core.state_op_codes)?,
            state_op_slots: Field::from_layout(core.state_op_slots)?,
            state_op_args: Field::from_layout(core.state_op_args)?,
        })
    }
}

fn check_len(
    field: &'static str,
    len: usize,
    expected: u32,
    capacity: u32,
) -> Result<(), ContractError> {
    if len != expected as usize {
        return Err(ContractError::InvalidFieldSpec {
            field: field.to_string(),
            detail: format!("slice len {len} does not match header count {expected}"),
        });
    }
    if len > capacity as usize {
        return Err(ContractError::CapacityExceeded {
            field,
            len,
            capacity: capacity as usize,
        });
    }
    Ok(())
}

impl PlanTarget for PinnedRingWriter {
    fn write_slot(
        &mut self,
        ring_slot: usize,
        payload: &PlanPayload<'_>,
    ) -> Result<(), ContractError> {
        if ring_slot >= self.num_slots {
            return Err(ContractError::OutOfBounds {
                field: "ring_slot",
                offset: ring_slot.saturating_mul(self.slot_bytes),
                len_bytes: self.slot_bytes,
                slot_bytes: self.ring_bytes,
            });
        }
        if payload.header.abi_version != ABI_VERSION {
            return Err(ContractError::InvalidAbiVersion {
                expected: ABI_VERSION,
                actual: payload.header.abi_version,
            });
        }

        let slot_offset =
            ring_slot
                .checked_mul(self.slot_bytes)
                .ok_or(ContractError::OutOfBounds {
                    field: "ring_slot",
                    offset: usize::MAX,
                    len_bytes: self.slot_bytes,
                    slot_bytes: self.ring_bytes,
                })?;
        let slot_end =
            slot_offset
                .checked_add(self.slot_bytes)
                .ok_or(ContractError::OutOfBounds {
                    field: "ring_slot",
                    offset: slot_offset,
                    len_bytes: self.slot_bytes,
                    slot_bytes: self.ring_bytes,
                })?;
        if slot_end > self.ring_bytes {
            return Err(ContractError::OutOfBounds {
                field: "ring_slot",
                offset: slot_offset,
                len_bytes: self.slot_bytes,
                slot_bytes: self.ring_bytes,
            });
        }

        // Validate all header/slice lengths and capacities before writing any byte to the slot.
        let h = payload.header;
        check_len(
            "req_slots",
            payload.req_slots.len(),
            h.num_requests,
            self.req_slots.capacity,
        )?;
        check_len(
            "req_generations",
            payload.req_generations.len(),
            h.num_requests,
            self.req_generations.capacity,
        )?;
        check_len(
            "q_lens",
            payload.q_lens.len(),
            h.num_requests,
            self.q_lens.capacity,
        )?;
        check_len(
            "seq_lens",
            payload.seq_lens.len(),
            h.num_requests,
            self.seq_lens.capacity,
        )?;
        check_len(
            "token_ids",
            payload.token_ids.len(),
            h.num_tokens,
            self.token_ids.capacity,
        )?;
        check_len(
            "page_delta_req_slots",
            payload.page_delta_req_slots.len(),
            h.num_page_updates,
            self.page_delta_req_slots.capacity,
        )?;
        check_len(
            "page_delta_logical_pages",
            payload.page_delta_logical_pages.len(),
            h.num_page_updates,
            self.page_delta_logical_pages.capacity,
        )?;
        check_len(
            "page_delta_physical_pages",
            payload.page_delta_physical_pages.len(),
            h.num_page_updates,
            self.page_delta_physical_pages.capacity,
        )?;
        check_len(
            "state_op_codes",
            payload.state_op_codes.len(),
            h.num_state_ops,
            self.state_op_codes.capacity,
        )?;
        check_len(
            "state_op_slots",
            payload.state_op_slots.len(),
            h.num_state_ops,
            self.state_op_slots.capacity,
        )?;
        check_len(
            "state_op_args",
            payload.state_op_args.len(),
            h.num_state_ops,
            self.state_op_args.capacity,
        )?;

        let slot_base = (self.ring_ptr + slot_offset) as *mut u8;
        let header_bytes = bytemuck::bytes_of(payload.header);
        debug_assert_eq!(header_bytes.len(), size_of::<PlanHeader>());
        // SAFETY: `PinnedRingWriter::new` verified non-null, 64B alignment, and `ring_bytes`
        // coverage; Python does not read `ring_slot` while `schedule_step` holds it.
        unsafe {
            core::ptr::copy_nonoverlapping(header_bytes.as_ptr(), slot_base, header_bytes.len());
            self.req_slots
                .write_slice(slot_base, self.slot_bytes, payload.req_slots)?;
            self.req_generations.write_slice(
                slot_base,
                self.slot_bytes,
                payload.req_generations,
            )?;
            self.q_lens
                .write_slice(slot_base, self.slot_bytes, payload.q_lens)?;
            self.seq_lens
                .write_slice(slot_base, self.slot_bytes, payload.seq_lens)?;
            self.token_ids
                .write_slice(slot_base, self.slot_bytes, payload.token_ids)?;
            self.page_delta_req_slots.write_slice(
                slot_base,
                self.slot_bytes,
                payload.page_delta_req_slots,
            )?;
            self.page_delta_logical_pages.write_slice(
                slot_base,
                self.slot_bytes,
                payload.page_delta_logical_pages,
            )?;
            self.page_delta_physical_pages.write_slice(
                slot_base,
                self.slot_bytes,
                payload.page_delta_physical_pages,
            )?;
            self.state_op_codes
                .write_slice(slot_base, self.slot_bytes, payload.state_op_codes)?;
            self.state_op_slots
                .write_slice(slot_base, self.slot_bytes, payload.state_op_slots)?;
            self.state_op_args
                .write_slice(slot_base, self.slot_bytes, payload.state_op_args)?;
        }

        self.writes = self.writes.saturating_add(1);
        Ok(())
    }

    fn write_count(&self) -> u64 {
        self.writes
    }
}
