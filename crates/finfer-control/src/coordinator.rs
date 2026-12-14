//! Lightweight collective epoch coordinator enforcing idle-rank participation rules.

use finfer_core::config::StepMode;
use finfer_core::sync::{CollectiveSchedule, IdlePolicy};
use finfer_core::ContractError;

/// Step execution intent submitted by a single rank before an epoch barrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepIntent {
    pub rank: u16,
    pub mode: StepMode,
    pub active_requests: u32,
}

impl StepIntent {
    #[must_use]
    const fn is_idle(self) -> bool {
        matches!(self.mode, StepMode::Idle) || self.active_requests == 0
    }
}

/// Agreed execution directive for a single rank within an epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankAction {
    Active { rank: u16, mode: StepMode },
    Dummy { rank: u16 },
    ZeroCount { rank: u16 },
    Padding { rank: u16 },
    Skip { rank: u16 },
}

impl RankAction {
    /// Returns the rank targeted by this action.
    #[must_use]
    pub const fn rank(self) -> u16 {
        match self {
            Self::Active { rank, .. }
            | Self::Dummy { rank }
            | Self::ZeroCount { rank }
            | Self::Padding { rank }
            | Self::Skip { rank } => rank,
        }
    }
}

/// Coordinated collective epoch decision across all participating ranks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpochDecision {
    pub collective_epoch: u64,
    pub actions: Vec<RankAction>,
}

/// Coordinates `StepIntent`s across ranks and assigns monotonic `collective_epoch` IDs.
#[derive(Debug, Clone, Default)]
pub struct GroupCoordinator {
    next_epoch: u64,
}

impl GroupCoordinator {
    /// Creates a coordinator starting at collective epoch 0.
    #[must_use]
    pub const fn new() -> Self {
        Self { next_epoch: 0 }
    }

    /// Returns the next epoch number that will be assigned on agreement.
    #[must_use]
    pub const fn next_epoch(&self) -> u64 {
        self.next_epoch
    }

    /// Validates idle participation against `schedule` and returns per-rank actions.
    pub fn agree_epoch(
        &mut self,
        schedule: &CollectiveSchedule,
        intents: &[StepIntent],
    ) -> Result<EpochDecision, ContractError> {
        let any_idle = intents.iter().any(|intent| intent.is_idle());
        let all_group_idle = intents.iter().all(|intent| intent.is_idle());
        if any_idle {
            schedule.validate_idle_participation(all_group_idle)?;
        }

        let mut actions = Vec::with_capacity(intents.len());
        for &intent in intents {
            let action = if !intent.is_idle() {
                RankAction::Active {
                    rank: intent.rank,
                    mode: intent.mode,
                }
            } else {
                match schedule.idle_policy {
                    IdlePolicy::SkipWhenGroupIdle => RankAction::Skip { rank: intent.rank },
                    IdlePolicy::ParticipateWithZeroCount => {
                        RankAction::ZeroCount { rank: intent.rank }
                    }
                    IdlePolicy::ParticipateWithDummyBatch => {
                        RankAction::Dummy { rank: intent.rank }
                    }
                    IdlePolicy::ParticipateWithPadding => RankAction::Padding { rank: intent.rank },
                }
            };
            actions.push(action);
        }

        let collective_epoch = self.next_epoch;
        self.next_epoch = self.next_epoch.wrapping_add(1);
        Ok(EpochDecision {
            collective_epoch,
            actions,
        })
    }
}
