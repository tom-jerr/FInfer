//! Model-agnostic state pool specifications and prefix restore plans.

use serde::{Deserialize, Serialize};

use crate::ids::StateId;

/// Logical category of a managed request/prefix state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StateKind {
    AppendOnly,
    SlidingWindow,
    Recurrent,
    Derived,
    Immutable,
    Speculative,
}

/// Physical storage layout and capacity for a managed state pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StorageSpec {
    Paged {
        page_size: u32,
        num_pages: u32,
        bytes_per_page: usize,
    },
    FixedSlot {
        num_slots: u32,
        bytes_per_slot: usize,
        ckpt_slots: u32,
    },
}

/// Rollback policy when a request is preempted or rolls back to an earlier position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RollbackPolicy {
    Truncate,
    CheckpointOrRecompute,
}

/// Prefix-sharing granularity for a managed state pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrefixReusePolicy {
    PageAligned,
    CheckpointBoundary,
    NonReusable,
}

/// Complete specification of one state pool registered in `CacheManager`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateSpec {
    pub id: StateId,
    pub name: String,
    pub kind: StateKind,
    pub storage: StorageSpec,
    pub rollback: RollbackPolicy,
    pub prefix: PrefixReusePolicy,
    pub window_size: Option<u32>,
    pub ckpt_stride: Option<u32>,
}

/// Multi-state prefix match decision returned by `CacheManager::match_prefix`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RestorePlan {
    pub matched_tokens: u32,
    pub resume_position: u32,
    pub restore_ops: u32,
    pub recompute_from: u32,
    pub estimated_reuse_cost: u64,
    pub estimated_recompute_cost: u64,
}
