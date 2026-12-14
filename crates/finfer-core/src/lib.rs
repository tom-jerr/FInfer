//! Model- and backend-agnostic contracts and ABI definitions for FInfer V2.

pub mod abi;
pub mod config;
pub mod ids;
pub mod state;
pub mod sync;

use core::fmt;

/// Error returned when a static contract, ABI layout, or sync invariant is violated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContractError {
    InvalidAbiVersion {
        expected: u32,
        actual: u32,
    },
    UnalignedPointer {
        field: &'static str,
        align: usize,
        addr: usize,
    },
    OutOfBounds {
        field: &'static str,
        offset: usize,
        len_bytes: usize,
        slot_bytes: usize,
    },
    CapacityExceeded {
        field: &'static str,
        len: usize,
        capacity: usize,
    },
    OverlappingFields {
        first: String,
        second: String,
    },
    UnalignedLayout {
        detail: String,
    },
    InvalidFieldSpec {
        field: String,
        detail: String,
    },
    MeshOrderMismatch {
        rank: usize,
        phase_index: usize,
    },
    PartialGroupIdleSkip {
        schedule_id: u32,
    },
    InvalidConfig {
        detail: String,
    },
}

impl fmt::Display for ContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAbiVersion { expected, actual } => {
                write!(
                    f,
                    "invalid ABI version: expected 0x{expected:08x}, got 0x{actual:08x}"
                )
            }
            Self::UnalignedPointer { field, align, addr } => {
                write!(
                    f,
                    "unaligned or null pointer for field '{field}': addr=0x{addr:x}, required align={align}"
                )
            }
            Self::OutOfBounds {
                field,
                offset,
                len_bytes,
                slot_bytes,
            } => {
                write!(
                    f,
                    "field '{field}' range [{offset}..{}) exceeds slot_bytes={slot_bytes}",
                    offset.saturating_add(*len_bytes)
                )
            }
            Self::CapacityExceeded {
                field,
                len,
                capacity,
            } => {
                write!(
                    f,
                    "field '{field}' write length {len} exceeds capacity {capacity}"
                )
            }
            Self::OverlappingFields { first, second } => {
                write!(f, "overlapping layout fields '{first}' and '{second}'")
            }
            Self::UnalignedLayout { detail } => {
                write!(f, "unaligned plan layout: {detail}")
            }
            Self::InvalidFieldSpec { field, detail } => {
                write!(f, "invalid field spec '{field}': {detail}")
            }
            Self::MeshOrderMismatch { rank, phase_index } => {
                write!(
                    f,
                    "collective mesh order mismatch at rank {rank}, phase index {phase_index}"
                )
            }
            Self::PartialGroupIdleSkip { schedule_id } => {
                write!(
                    f,
                    "schedule {schedule_id} uses SkipWhenGroupIdle while some group peers are active"
                )
            }
            Self::InvalidConfig { detail } => {
                write!(f, "invalid runtime config: {detail}")
            }
        }
    }
}

impl std::error::Error for ContractError {}
