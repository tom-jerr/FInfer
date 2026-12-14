//! Parallel communication schedules and static deadlock-prevention validators.

use serde::{Deserialize, Serialize};

use crate::ContractError;

/// Communication group identifier within a device mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct GroupId(pub u16);

/// Collective communication primitive executed during a step phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CollectiveKind {
    AllReduce,
    AllToAll,
    AllGather,
    ReduceScatter,
    Broadcast,
}

/// How an idle rank behaves when peer ranks in the same group are active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IdlePolicy {
    SkipWhenGroupIdle,
    ParticipateWithZeroCount,
    ParticipateWithDummyBatch,
    ParticipateWithPadding,
}

/// Single ordered collective phase within a schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CollectivePhase {
    pub group_id: GroupId,
    pub op: CollectiveKind,
    pub order: u32,
}

/// Ordered collective schedule declared for a rank or execution mode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollectiveSchedule {
    pub schedule_id: u32,
    pub idle_policy: IdlePolicy,
    pub phases: Vec<CollectivePhase>,
}

impl CollectiveSchedule {
    /// Validates that all concurrent rank schedules execute identical `(order, group_id, op)` phases.
    pub fn validate_mesh_order(schedules: &[CollectiveSchedule]) -> Result<(), ContractError> {
        let Some((first, rest)) = schedules.split_first() else {
            return Ok(());
        };

        let baseline = canonical_phases(&first.phases);
        for (rank_offset, sched) in rest.iter().enumerate() {
            let candidate = canonical_phases(&sched.phases);
            let max_len = baseline.len().max(candidate.len());
            for idx in 0..max_len {
                if baseline.get(idx) != candidate.get(idx) {
                    return Err(ContractError::MeshOrderMismatch {
                        rank: rank_offset + 1,
                        phase_index: idx,
                    });
                }
            }
        }
        Ok(())
    }

    /// Rejects `SkipWhenGroupIdle` unless every member of the collective group is idle.
    pub fn validate_idle_participation(&self, all_group_idle: bool) -> Result<(), ContractError> {
        if matches!(self.idle_policy, IdlePolicy::SkipWhenGroupIdle) && !all_group_idle {
            return Err(ContractError::PartialGroupIdleSkip {
                schedule_id: self.schedule_id,
            });
        }
        Ok(())
    }
}

fn canonical_phases(phases: &[CollectivePhase]) -> Vec<(u32, GroupId, CollectiveKind)> {
    let mut keys: Vec<(u32, GroupId, CollectiveKind)> =
        phases.iter().map(|p| (p.order, p.group_id, p.op)).collect();
    keys.sort();
    keys
}

/// Top-level synchronization contract exported by a `ParallelStrategy`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SyncRule {
    pub schedules: Vec<CollectiveSchedule>,
}

impl SyncRule {
    /// Validates static mesh collective ordering across all declared schedules.
    pub fn validate(&self) -> Result<(), ContractError> {
        CollectiveSchedule::validate_mesh_order(&self.schedules)
    }
}
