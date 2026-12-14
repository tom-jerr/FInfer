//! Fixed 64-byte `PlanHeader` and 128-byte-aligned generic `PlanLayout` ABI.

use core::marker::PhantomData;
use core::mem::{align_of, size_of};

use bitflags::bitflags;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::ContractError;

/// ABI magic + version for FInfer V2 PlanRing (`"FI"` + `0x0002`).
pub const ABI_VERSION: u32 = 0x4649_0002;

/// Number of slots in the pinned host `PlanRing`.
pub const PLAN_RING_SLOTS: usize = 4;

/// Byte alignment for every field offset and `slot_bytes` inside a `PlanRing` slot.
pub const PLAN_FIELD_ALIGN: usize = 128;

bitflags! {
    /// Bitflags stored in `PlanHeader::flags`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct PlanFlags: u32 {
        const HAS_PREFILL = 1 << 0;
        const HAS_DECODE  = 1 << 1;
        const IS_DUMMY    = 1 << 2;
    }
}

/// Fixed 64-byte header at offset 0 of every `PlanRing` slot.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Pod, Zeroable)]
pub struct PlanHeader {
    pub step_id: u64,
    pub collective_epoch: u64,
    pub runtime_generation: u64,
    pub step_mode: u32,
    pub layout_id: u32,
    pub num_requests: u32,
    pub num_tokens: u32,
    pub num_page_updates: u32,
    pub num_state_ops: u32,
    pub flags: u32,
    pub abi_version: u32,
    pub _reserved: [u32; 2],
}

const _: () = {
    assert!(size_of::<PlanHeader>() == 64);
    assert!(align_of::<PlanHeader>() == 64);
};

impl PlanHeader {
    /// Decodes `flags` into `PlanFlags`.
    #[must_use]
    pub const fn plan_flags(&self) -> PlanFlags {
        PlanFlags::from_bits_truncate(self.flags)
    }
}

/// Byte offset and element capacity of a typed array field within a `PlanRing` slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldLayout {
    pub offset: usize,
    pub capacity: u32,
    pub elem_bytes: u32,
}

impl FieldLayout {
    /// Total reserved byte size of this field.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        (self.capacity as usize).saturating_mul(self.elem_bytes as usize)
    }

    /// Exclusive end byte offset within the slot.
    #[must_use]
    pub const fn end_offset(&self) -> usize {
        self.offset.saturating_add(self.byte_len())
    }
}

/// 100% generic core fields emitted by the scheduler into `PlanRing`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
/**
   req_slots：本批请求的 scheduler slot 编号。
   req_generations：对应请求 slot 的 generation，用于区分同一个 slot 的不同请求生命周期。
   q_lens：本步每个请求的 query 长度。
   seq_lens：本步计划中的每个请求序列长度。
   token_ids：所有请求的 token ID 扁平数组。
   page_delta_req_slots、page_delta_logical_pages、page_delta_physical_pages：逐项描述 page 映射更新。
   state_op_codes、state_op_slots、state_op_args：逐项描述 fixed-slot state 操作。
*/
pub struct CoreOffsets {
    pub req_slots: FieldLayout,
    pub req_generations: FieldLayout,
    pub q_lens: FieldLayout,
    pub seq_lens: FieldLayout,
    pub token_ids: FieldLayout,
    pub page_delta_req_slots: FieldLayout,
    pub page_delta_logical_pages: FieldLayout,
    pub page_delta_physical_pages: FieldLayout,
    pub state_op_codes: FieldLayout,
    pub state_op_slots: FieldLayout,
    pub state_op_args: FieldLayout,
}

impl CoreOffsets {
    #[must_use]
    fn named_fields(&self) -> [(&'static str, FieldLayout); 11] {
        [
            ("req_slots", self.req_slots),
            ("req_generations", self.req_generations),
            ("q_lens", self.q_lens),
            ("seq_lens", self.seq_lens),
            ("token_ids", self.token_ids),
            ("page_delta_req_slots", self.page_delta_req_slots),
            ("page_delta_logical_pages", self.page_delta_logical_pages),
            ("page_delta_physical_pages", self.page_delta_physical_pages),
            ("state_op_codes", self.state_op_codes),
            ("state_op_slots", self.state_op_slots),
            ("state_op_args", self.state_op_args),
        ]
    }
}

/// Optional startup-registered extension slot for specialized adapters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtensionFieldSpec {
    pub name: String,
    pub producer: String,
    pub consumer: String,
    pub layout: FieldLayout,
}

/// Complete frozen slot layout for a `PlanRing` generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanLayout {
    pub layout_id: u32,
    pub slot_bytes: usize,
    pub max_batch: u32,
    pub max_tokens: u32,
    pub max_page_updates: u32,
    pub max_state_ops: u32,
    pub core: CoreOffsets,
    pub extensions: Vec<ExtensionFieldSpec>,
}

const fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

fn alloc_u32_field(cursor: &mut usize, capacity: u32) -> FieldLayout {
    let offset = align_up(*cursor, PLAN_FIELD_ALIGN);
    let elem_bytes = size_of::<u32>() as u32;
    let byte_len = (capacity as usize) * (elem_bytes as usize);
    *cursor = align_up(offset + byte_len, PLAN_FIELD_ALIGN);
    FieldLayout {
        offset,
        capacity,
        elem_bytes,
    }
}

impl PlanLayout {
    /// Computes a 128-byte-aligned, non-overlapping core layout after the 64-byte `PlanHeader`.
    #[must_use]
    pub fn new_core(
        layout_id: u32,
        max_batch: u32,
        max_tokens: u32,
        max_page_updates: u32,
        max_state_ops: u32,
    ) -> Self {
        let mut cursor = size_of::<PlanHeader>();

        let core = CoreOffsets {
            req_slots: alloc_u32_field(&mut cursor, max_batch),
            req_generations: alloc_u32_field(&mut cursor, max_batch),
            q_lens: alloc_u32_field(&mut cursor, max_batch),
            seq_lens: alloc_u32_field(&mut cursor, max_batch),
            token_ids: alloc_u32_field(&mut cursor, max_tokens),
            page_delta_req_slots: alloc_u32_field(&mut cursor, max_page_updates),
            page_delta_logical_pages: alloc_u32_field(&mut cursor, max_page_updates),
            page_delta_physical_pages: alloc_u32_field(&mut cursor, max_page_updates),
            state_op_codes: alloc_u32_field(&mut cursor, max_state_ops),
            state_op_slots: alloc_u32_field(&mut cursor, max_state_ops),
            state_op_args: alloc_u32_field(&mut cursor, max_state_ops),
        };

        let slot_bytes = align_up(cursor, PLAN_FIELD_ALIGN);
        Self {
            layout_id,
            slot_bytes,
            max_batch,
            max_tokens,
            max_page_updates,
            max_state_ops,
            core,
            extensions: Vec::new(),
        }
    }

    /// Validates alignment, header clearance, bounds, and pairwise disjointness of all fields.
    pub fn validate(&self) -> Result<(), ContractError> {
        let header_bytes = size_of::<PlanHeader>();
        if self.slot_bytes < header_bytes {
            return Err(ContractError::UnalignedLayout {
                detail: format!(
                    "slot_bytes {} is smaller than {header_bytes}-byte PlanHeader",
                    self.slot_bytes
                ),
            });
        }
        if !self.slot_bytes.is_multiple_of(PLAN_FIELD_ALIGN) {
            return Err(ContractError::UnalignedLayout {
                detail: format!(
                    "slot_bytes {} is not a multiple of {PLAN_FIELD_ALIGN}",
                    self.slot_bytes
                ),
            });
        }

        let mut intervals: Vec<(usize, usize, String)> =
            Vec::with_capacity(11 + self.extensions.len());

        for (name, layout) in self.core.named_fields() {
            if layout.elem_bytes != size_of::<u32>() as u32 {
                return Err(ContractError::InvalidFieldSpec {
                    field: name.to_string(),
                    detail: format!(
                        "core field elem_bytes must be {}, got {}",
                        size_of::<u32>(),
                        layout.elem_bytes
                    ),
                });
            }
            Self::validate_field(name, layout, header_bytes, self.slot_bytes, &mut intervals)?;
        }

        for ext in &self.extensions {
            if ext.name.is_empty() {
                return Err(ContractError::InvalidFieldSpec {
                    field: "<unnamed>".to_string(),
                    detail: "extension field name must not be empty".to_string(),
                });
            }
            Self::validate_field(
                &ext.name,
                ext.layout,
                header_bytes,
                self.slot_bytes,
                &mut intervals,
            )?;
        }

        intervals.sort_by_key(|(start, end, _)| (*start, *end));
        for pair in intervals.windows(2) {
            let (s0, e0, ref n0) = pair[0];
            let (s1, e1, ref n1) = pair[1];
            // A non-empty field overlaps if its end exceeds the next field's start,
            // or if a zero-sized field sits strictly inside an active field's span.
            if e0 > s1 || (s0 == s1 && e0 > s0 && e1 > s1) {
                return Err(ContractError::OverlappingFields {
                    first: n0.clone(),
                    second: n1.clone(),
                });
            }
        }

        Ok(())
    }

    fn validate_field(
        name: &str,
        layout: FieldLayout,
        header_bytes: usize,
        slot_bytes: usize,
        intervals: &mut Vec<(usize, usize, String)>,
    ) -> Result<(), ContractError> {
        if layout.elem_bytes == 0 {
            return Err(ContractError::InvalidFieldSpec {
                field: name.to_string(),
                detail: "elem_bytes must be > 0".to_string(),
            });
        }
        if layout.offset < header_bytes {
            return Err(ContractError::UnalignedLayout {
                detail: format!(
                    "field '{name}' offset {} overlaps {header_bytes}-byte PlanHeader",
                    layout.offset
                ),
            });
        }
        if !layout.offset.is_multiple_of(PLAN_FIELD_ALIGN) {
            return Err(ContractError::UnalignedLayout {
                detail: format!(
                    "field '{name}' offset {} is not {PLAN_FIELD_ALIGN}-byte aligned",
                    layout.offset
                ),
            });
        }
        let byte_len = (layout.capacity as usize)
            .checked_mul(layout.elem_bytes as usize)
            .ok_or_else(|| ContractError::InvalidFieldSpec {
                field: name.to_string(),
                detail: "field byte length overflow".to_string(),
            })?;
        let end =
            layout
                .offset
                .checked_add(byte_len)
                .ok_or_else(|| ContractError::InvalidFieldSpec {
                    field: name.to_string(),
                    detail: "field end offset overflow".to_string(),
                })?;
        if end > slot_bytes {
            return Err(ContractError::UnalignedLayout {
                detail: format!("field '{name}' end {end} exceeds slot_bytes {slot_bytes}"),
            });
        }
        intervals.push((layout.offset, end, name.to_string()));
        Ok(())
    }
}

/// Typed zero-copy writer handle bound to a validated `FieldLayout`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Field<T: Pod> {
    pub offset: usize,
    pub capacity: u32,
    _marker: PhantomData<T>,
}

impl<T: Pod> Field<T> {
    /// Binds a `Field<T>` after verifying element size and alignment match `T`.
    pub fn from_layout(layout: FieldLayout) -> Result<Self, ContractError> {
        let elem_size = size_of::<T>();
        if elem_size == 0 || layout.elem_bytes as usize != elem_size {
            return Err(ContractError::InvalidFieldSpec {
                field: core::any::type_name::<T>().to_string(),
                detail: format!("expected elem_bytes={elem_size}, got {}", layout.elem_bytes),
            });
        }
        let align = align_of::<T>();
        if !layout.offset.is_multiple_of(align) {
            return Err(ContractError::UnalignedPointer {
                field: core::any::type_name::<T>(),
                align,
                addr: layout.offset,
            });
        }
        Ok(Self {
            offset: layout.offset,
            capacity: layout.capacity,
            _marker: PhantomData,
        })
    }

    /// Writes `values` directly into the pinned slot buffer at `base + self.offset`.
    ///
    /// # Safety
    ///
    /// If `base` is non-null, `base` must point to a valid writable allocation of at least
    /// `slot_bytes` bytes with no concurrent mutable/immutable aliases during the write.
    pub unsafe fn write_slice(
        &self,
        base: *mut u8,
        slot_bytes: usize,
        values: &[T],
    ) -> Result<(), ContractError> {
        let field_name = core::any::type_name::<T>();
        let align = align_of::<T>();
        if base.is_null() {
            return Err(ContractError::UnalignedPointer {
                field: field_name,
                align,
                addr: 0,
            });
        }
        if values.len() > self.capacity as usize {
            return Err(ContractError::CapacityExceeded {
                field: field_name,
                len: values.len(),
                capacity: self.capacity as usize,
            });
        }
        let write_bytes = core::mem::size_of_val(values);
        let end = self
            .offset
            .checked_add(write_bytes)
            .ok_or(ContractError::OutOfBounds {
                field: field_name,
                offset: self.offset,
                len_bytes: write_bytes,
                slot_bytes,
            })?;
        if end > slot_bytes {
            return Err(ContractError::OutOfBounds {
                field: field_name,
                offset: self.offset,
                len_bytes: write_bytes,
                slot_bytes,
            });
        }
        let target_addr = (base as usize).wrapping_add(self.offset);
        if !target_addr.is_multiple_of(align) {
            return Err(ContractError::UnalignedPointer {
                field: field_name,
                align,
                addr: target_addr,
            });
        }
        if !values.is_empty() {
            // SAFETY: caller guarantees `base` covers `slot_bytes` writable bytes,
            // and bounds + alignment have been checked above.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    values.as_ptr().cast::<u8>(),
                    base.add(self.offset),
                    write_bytes,
                );
            }
        }
        Ok(())
    }

    /// Safe wrapper writing `values` into a mutable byte slice representing one slot.
    pub fn write_to_bytes(&self, slot: &mut [u8], values: &[T]) -> Result<(), ContractError> {
        // SAFETY: `slot` is an exclusive mutable slice of `slot.len()` bytes.
        unsafe { self.write_slice(slot.as_mut_ptr(), slot.len(), values) }
    }
}
