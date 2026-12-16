//! Runtime configuration frozen at engine startup.

use serde::{Deserialize, Serialize};

use crate::abi::{PlanLayout, PLAN_RING_SLOTS};
use crate::state::StateSpec;
use crate::sync::SyncRule;
use crate::ContractError;

/// Execution mode for a single scheduled step.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StepMode {
    Idle = 0,
    Prefill = 1,
    Decode = 2,
    Mixed = 3,
}

impl StepMode {
    /// Converts a raw `PlanHeader::step_mode` value into `StepMode`.
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Idle),
            1 => Some(Self::Prefill),
            2 => Some(Self::Decode),
            3 => Some(Self::Mixed),
            _ => None,
        }
    }
}

fn default_decode_verify_width() -> u32 {
    1
}

/// Frozen configuration passed once from startup assembly into the Rust control plane.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeConfig {
    pub layout: PlanLayout,
    pub max_prefill_tokens: u32,
    pub max_in_flight: usize,
    pub decode_headroom_pages: u32,
    pub recompute_cost_per_token: u64,
    pub cost_gate_enabled: bool,
    pub states: Vec<StateSpec>,
    pub sync_rule: SyncRule,
    pub runtime_generation: u64,
    #[serde(default = "default_decode_verify_width")]
    pub decode_verify_width: u32,
}

impl RuntimeConfig {
    /// Validates layout invariants, scheduling limits, and synchronization rules.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.layout.validate()?;
        if self.decode_verify_width == 0 {
            return Err(ContractError::InvalidConfig {
                detail: "decode_verify_width must be >= 1".to_string(),
            });
        }
        if self.layout.max_tokens
            < self
                .layout
                .max_batch
                .saturating_mul(self.decode_verify_width)
        {
            return Err(ContractError::InvalidConfig {
                detail: format!(
                    "layout.max_tokens {} < max_batch {} * decode_verify_width {}",
                    self.layout.max_tokens, self.layout.max_batch, self.decode_verify_width
                ),
            });
        }
        if self.layout.max_batch == 0 {
            return Err(ContractError::InvalidConfig {
                detail: "layout.max_batch must be >= 1".to_string(),
            });
        }
        if self.max_prefill_tokens == 0 {
            return Err(ContractError::InvalidConfig {
                detail: "max_prefill_tokens must be >= 1".to_string(),
            });
        }
        if self.max_in_flight == 0 || self.max_in_flight > PLAN_RING_SLOTS {
            return Err(ContractError::InvalidConfig {
                detail: format!(
                    "max_in_flight must be in 1..={PLAN_RING_SLOTS}, got {}",
                    self.max_in_flight
                ),
            });
        }
        self.sync_rule.validate()?;
        Ok(())
    }
}
