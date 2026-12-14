//! NVIDIA AISim engine adapter backed directly by `finfer_control::{Scheduler, CacheManager, GroupCoordinator}`.

use std::collections::HashSet;

use finfer_control::cache::CacheManager;
use finfer_control::coordinator::{EpochDecision, GroupCoordinator, StepIntent};
use finfer_control::fsm::RequestState;
use finfer_control::scheduler::{
    InFlightSlot, PlanPayload, PlanTarget, RequestInput, ScheduleError, ScheduledStep, Scheduler,
    StepOutcome,
};
use finfer_core::abi::{PlanHeader, PLAN_RING_SLOTS};
use finfer_core::config::{RuntimeConfig, StepMode};
use finfer_core::ids::{ReqId, SlotHandle};
use finfer_core::state::StorageSpec;
use finfer_core::sync::{CollectiveSchedule, IdlePolicy};
use finfer_core::ContractError;

#[derive(Debug, Clone, Copy, Default)]
struct CapturedSlotMeta {
    step_mode: u32,
    num_tokens: u32,
    cached_tokens: u32,
    batch_size: u32,
    total_kv_tokens: u32,
}

/// Host ring sink capturing validated `PlanPayload` dimensions emitted by `Scheduler`.
#[derive(Debug)]
struct SimPlanRing {
    writes: u64,
    slots: [CapturedSlotMeta; PLAN_RING_SLOTS],
    last_slot: usize,
}

impl SimPlanRing {
    fn new() -> Self {
        Self {
            writes: 0,
            slots: [CapturedSlotMeta::default(); PLAN_RING_SLOTS],
            last_slot: 0,
        }
    }

    fn meta(&self, ring_slot: usize) -> CapturedSlotMeta {
        self.slots[ring_slot]
    }
}

impl PlanTarget for SimPlanRing {
    fn write_slot(
        &mut self,
        ring_slot: usize,
        payload: &PlanPayload<'_>,
    ) -> Result<(), ContractError> {
        if ring_slot >= PLAN_RING_SLOTS {
            return Err(ContractError::OutOfBounds {
                field: "ring_slot",
                offset: ring_slot,
                len_bytes: 1,
                slot_bytes: PLAN_RING_SLOTS,
            });
        }

        let num_reqs = payload.header.num_requests as usize;
        let mut cached_tokens = 0u32;
        let mut total_kv_tokens = 0u32;
        for idx in 0..num_reqs {
            let q = payload.q_lens[idx];
            let seq = payload.seq_lens[idx];
            cached_tokens = cached_tokens.saturating_add(seq.saturating_sub(q));
            total_kv_tokens = total_kv_tokens.saturating_add(seq);
        }

        self.slots[ring_slot] = CapturedSlotMeta {
            step_mode: payload.header.step_mode,
            num_tokens: payload.header.num_tokens,
            cached_tokens,
            batch_size: payload.header.num_requests,
            total_kv_tokens,
        };
        self.last_slot = ring_slot;
        self.writes = self.writes.wrapping_add(1);
        Ok(())
    }

    fn write_count(&self) -> u64 {
        self.writes
    }
}

/// Step metadata produced by [`FinferSimEngine::step`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimScheduledStep {
    pub scheduled: ScheduledStep,
    pub epoch_decision: EpochDecision,
    pub step_mode: StepMode,
    pub num_tokens: u32,
    pub cached_tokens: u32,
    pub batch_size: u32,
    pub total_kv_tokens: u32,
    pub admitted_cached_tokens: Vec<(ReqId, SlotHandle, u32)>,
}

/// Optional callback surface for wiring upstream `aisim_core::replay` when `upstream-aisim` is enabled.
#[cfg(feature = "upstream-aisim")]
pub trait AisimEngineCallbacks {
    fn submit_request(&mut self, req: RequestInput) -> Result<SlotHandle, ScheduleError>;
    fn cancel_request(&mut self, handle: SlotHandle) -> Result<(), ScheduleError>;
    fn step_epoch(
        &mut self,
        intents: &[StepIntent],
    ) -> Result<Option<SimScheduledStep>, ScheduleError>;
    fn finish_step(
        &mut self,
        step_id: u64,
        sampled_tokens: &[u32],
        eos_mask: u64,
    ) -> Result<StepOutcome, ScheduleError>;
    fn current_leaked_pages(&self) -> u32;
}

/// AISim-compatible engine wrapping `finfer_control::{Scheduler<CacheManager>, GroupCoordinator}`.
///
/// Contains zero duplicated scheduler or KV/state pool logic.
pub struct FinferSimEngine {
    scheduler: Scheduler<CacheManager>,
    coordinator: GroupCoordinator,
    schedule: CollectiveSchedule,
    plan_ring: SimPlanRing,
    live_handles: HashSet<SlotHandle>,
}

impl FinferSimEngine {
    /// Initializes a simulation engine from `RuntimeConfig`, validating `max_state_ops` headroom.
    pub fn new(config: RuntimeConfig) -> Result<Self, ScheduleError> {
        let default_schedule =
            config
                .sync_rule
                .schedules
                .first()
                .cloned()
                .unwrap_or(CollectiveSchedule {
                    schedule_id: 0,
                    idle_policy: IdlePolicy::ParticipateWithZeroCount,
                    phases: Vec::new(),
                });
        Self::with_schedule(config, default_schedule)
    }

    /// Initializes a simulation engine with an explicit [`CollectiveSchedule`].
    pub fn with_schedule(
        config: RuntimeConfig,
        schedule: CollectiveSchedule,
    ) -> Result<Self, ScheduleError> {
        config.validate()?;
        let fixed_states = config
            .states
            .iter()
            .filter(|s| matches!(s.storage, StorageSpec::FixedSlot { .. }))
            .count() as u32;
        if fixed_states > 0 && config.layout.max_state_ops < fixed_states * 2 {
            return Err(ScheduleError::Contract(ContractError::InvalidConfig {
                detail: format!(
                    "layout.max_state_ops={} must be >= {} (at least 2 ops per FixedSlot state)",
                    config.layout.max_state_ops,
                    fixed_states * 2
                ),
            }));
        }

        let cache = CacheManager::try_new(config.states.clone(), config.cost_gate_enabled)?;
        let scheduler = Scheduler::try_new(config, cache)?;
        Ok(Self {
            scheduler,
            coordinator: GroupCoordinator::new(),
            schedule,
            plan_ring: SimPlanRing::new(),
            live_handles: HashSet::new(),
        })
    }

    /// Submits a request directly into the underlying [`Scheduler`].
    pub fn submit(&mut self, req: RequestInput) -> Result<SlotHandle, ScheduleError> {
        let handle = self.scheduler.submit(req)?;
        self.live_handles.insert(handle);
        Ok(handle)
    }

    /// Cancels a live request via [`Scheduler::cancel`].
    pub fn cancel(&mut self, handle: SlotHandle) -> Result<(), ScheduleError> {
        self.scheduler.cancel(handle)?;
        self.live_handles.remove(&handle);
        Ok(())
    }

    /// Preempts an active non-in-flight request via [`Scheduler::preempt`].
    pub fn preempt(&mut self, handle: SlotHandle) -> Result<(), ScheduleError> {
        self.scheduler.preempt(handle)
    }

    /// Coordinates an epoch with [`GroupCoordinator`] and schedules one step via [`Scheduler::schedule_step`].
    pub fn step(
        &mut self,
        intents: &[StepIntent],
    ) -> Result<Option<SimScheduledStep>, ScheduleError> {
        let epoch_decision = self.coordinator.agree_epoch(&self.schedule, intents)?;
        let was_queued: HashSet<SlotHandle> = self
            .live_handles
            .iter()
            .copied()
            .filter(|&h| self.scheduler.request_state(h) == Some(RequestState::Queued))
            .collect();

        let Some(scheduled) = self
            .scheduler
            .schedule_step(epoch_decision.collective_epoch, &mut self.plan_ring)?
        else {
            return Ok(None);
        };

        let meta = self.plan_ring.meta(scheduled.ring_slot);
        let step_mode = StepMode::from_u32(meta.step_mode).unwrap_or(StepMode::Idle);

        let mut admitted_cached_tokens = Vec::new();
        if step_mode == StepMode::Prefill {
            if let InFlightSlot::InFlight { entries, .. } =
                &self.scheduler.in_flight_slots()[scheduled.ring_slot]
            {
                for entry in entries {
                    if was_queued.contains(&entry.handle) {
                        admitted_cached_tokens.push((
                            entry.req_id,
                            entry.handle,
                            entry.prev_seq_len,
                        ));
                    }
                }
            }
        }

        Ok(Some(SimScheduledStep {
            scheduled,
            epoch_decision,
            step_mode,
            num_tokens: meta.num_tokens,
            cached_tokens: meta.cached_tokens,
            batch_size: meta.batch_size,
            total_kv_tokens: meta.total_kv_tokens,
            admitted_cached_tokens,
        }))
    }

    /// Completes an in-flight step via [`Scheduler::complete_step`].
    pub fn complete_step(
        &mut self,
        step_id: u64,
        sampled_tokens: &[u32],
        eos_mask: u64,
    ) -> Result<StepOutcome, ScheduleError> {
        let outcome = self
            .scheduler
            .complete_step(step_id, sampled_tokens, eos_mask)?;
        for &(_, h) in &outcome.finished {
            self.live_handles.remove(&h);
        }
        for &(_, h) in &outcome.cancelled {
            self.live_handles.remove(&h);
        }
        Ok(outcome)
    }

    /// Returns the number of live (non-terminal) requests tracked by the scheduler.
    #[must_use]
    pub fn live_request_count(&self) -> usize {
        self.live_handles.len()
    }

    /// Returns the number of currently in-flight steps.
    #[must_use]
    pub fn in_flight_step_count(&self) -> usize {
        self.scheduler
            .in_flight_slots()
            .iter()
            .filter(|s| matches!(s, InFlightSlot::InFlight { .. }))
            .count()
    }

    /// Returns `PlanHeader` write count observed on the host `PlanRing`.
    #[must_use]
    pub fn plan_write_count(&self) -> u64 {
        self.plan_ring.write_count()
    }

    /// Delegates directly to `CacheManager::leaked_pages`.
    #[must_use]
    pub fn leaked_pages(&self) -> u32 {
        self.scheduler.cache().leaked_pages()
    }

    /// Returns the last scheduled header, if any step was written to the given ring slot.
    #[must_use]
    pub fn in_flight_len(&self, header: &PlanHeader) -> usize {
        self.scheduler
            .in_flight_slots()
            .iter()
            .find_map(|s| match s {
                InFlightSlot::InFlight {
                    step_id, entries, ..
                } if *step_id == header.step_id => Some(entries.len()),
                _ => None,
            })
            .unwrap_or(0)
    }

    /// Shared reference to the wrapped [`Scheduler`].
    #[must_use]
    pub const fn scheduler(&self) -> &Scheduler<CacheManager> {
        &self.scheduler
    }

    /// Mutable reference to the wrapped [`Scheduler`].
    pub fn scheduler_mut(&mut self) -> &mut Scheduler<CacheManager> {
        &mut self.scheduler
    }

    /// Shared reference to the wrapped [`GroupCoordinator`].
    #[must_use]
    pub const fn coordinator(&self) -> &GroupCoordinator {
        &self.coordinator
    }
}

#[cfg(feature = "upstream-aisim")]
impl AisimEngineCallbacks for FinferSimEngine {
    fn submit_request(&mut self, req: RequestInput) -> Result<SlotHandle, ScheduleError> {
        self.submit(req)
    }

    fn cancel_request(&mut self, handle: SlotHandle) -> Result<(), ScheduleError> {
        self.cancel(handle)
    }

    fn step_epoch(
        &mut self,
        intents: &[StepIntent],
    ) -> Result<Option<SimScheduledStep>, ScheduleError> {
        self.step(intents)
    }

    fn finish_step(
        &mut self,
        step_id: u64,
        sampled_tokens: &[u32],
        eos_mask: u64,
    ) -> Result<StepOutcome, ScheduleError> {
        self.complete_step(step_id, sampled_tokens, eos_mask)
    }

    fn current_leaked_pages(&self) -> u32 {
        self.leaked_pages()
    }
}
