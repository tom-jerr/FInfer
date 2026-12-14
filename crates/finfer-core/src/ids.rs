//! Strongly-typed identifiers for requests, slots, generations, and states.

use serde::{Deserialize, Serialize};

/// External request identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ReqId(pub u64);

/// Fixed batch slot index within a scheduler table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SlotId(pub u32);

/// Monotonic generation counter protecting a `SlotId` against ABA reuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Generation(pub u32);

impl Generation {
    /// Returns the next generation counter value.
    #[must_use]
    pub const fn next(self) -> Self {
        Self(self.0.wrapping_add(1))
    }
}

/// Versioned slot handle `(SlotId, Generation)` preventing stale cancellations/completions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SlotHandle {
    pub slot: SlotId,
    pub gen: Generation,
}

impl SlotHandle {
    #[must_use]
    pub const fn new(slot: SlotId, gen: Generation) -> Self {
        Self { slot, gen }
    }
}

/// Identifier for a registered state pool in `CacheManager`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct StateId(pub u16);
