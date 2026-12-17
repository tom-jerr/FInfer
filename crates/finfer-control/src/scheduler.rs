//! Continuous batching scheduler with stack typestates, upfront rejection, and fixed ring slots.

use core::cmp::Reverse;
use core::fmt;
use core::marker::PhantomData;
use std::collections::HashMap;

use finfer_core::abi::{PlanFlags, PlanHeader, PlanLayout, ABI_VERSION, PLAN_RING_SLOTS};
use finfer_core::config::{RuntimeConfig, StepMode};
use finfer_core::ids::{Generation, ReqId, SlotHandle, SlotId};
use finfer_core::state::RestorePlan;
use finfer_core::ContractError;

use crate::fsm::{FsmError, FsmEvent, RequestFSM, RequestState};

/// Maximum requests per scheduled step (bounded by 64-bit `cancel_mask` / `eos_mask`).
const MAX_STEP_BATCH: usize = 64;

/// Incremental physical page binding emitted for GPU page-table updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageDelta {
    pub slot: SlotId,
    pub logical_page: u32,
    pub physical_page: u32,
}

/// Generic state-pool operation emitted into `PlanRing`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateOp {
    pub code: u32,
    pub slot: SlotId,
    pub arg: u32,
}

/// Per-request capacity demand passed to [`CachePort::reserve_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepReserveItem {
    pub handle: SlotHandle,
    pub prev_seq_len: u32,
    pub new_seq_len: u32,
    pub is_new_admission: bool,
}

/// Physical cache deltas and state operations produced by [`CachePort::reserve_step`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StepCachePlan {
    pub page_deltas: Vec<PageDelta>,
    pub state_ops: Vec<StateOp>,
}

/// Error returned by a [`CachePort`] implementation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheError {
    OutOfMemory { needed: u32, available: u32 },
    InvalidState(String),
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfMemory { needed, available } => {
                write!(
                    f,
                    "cache out of memory: needed {needed}, available {available}"
                )
            }
            Self::InvalidState(detail) => write!(f, "invalid cache state: {detail}"),
        }
    }
}

impl std::error::Error for CacheError {}

/// Abstract cache & prefix-matching port consumed by [`Scheduler`].
pub trait CachePort {
    /// Probes prefix reuse opportunities without mutating request allocations.
    fn match_prefix(&mut self, tokens: &[u32], recompute_cost_per_token: u64) -> RestorePlan;

    /// Probes prefix reuse bounded to at most `max_resume_pos`.
    ///
    /// Implementors with alignment or checkpoint-boundary constraints should override this
    /// method to align `resume_position` down to a valid boundary `<= max_resume_pos`.
    /// The conservative default clears reuse if `match_prefix` exceeds `max_resume_pos`
    /// so an unaligned resume position is never emitted.
    fn match_prefix_bounded(
        &mut self,
        tokens: &[u32],
        recompute_cost_per_token: u64,
        max_resume_pos: u32,
    ) -> RestorePlan {
        let mut plan = self.match_prefix(tokens, recompute_cost_per_token);
        if plan.resume_position > max_resume_pos {
            plan.resume_position = 0;
            plan.restore_ops = 0;
            plan.recompute_from = 0;
            plan.estimated_reuse_cost = 0;
            plan.estimated_recompute_cost = 0;
        }
        plan
    }

    /// Binds reusable prefix pages/checkpoints up to `resume_pos` for `handle`.
    fn bind_prefix(
        &mut self,
        handle: SlotHandle,
        tokens: &[u32],
        resume_pos: u32,
    ) -> Result<Vec<PageDelta>, CacheError>;

    /// Atomically reserves incremental pages/slots for all entries in the candidate step.
    fn reserve_step(
        &mut self,
        items: &[StepReserveItem],
        decode_headroom_pages: u32,
    ) -> Result<StepCachePlan, CacheError>;

    /// Rolls back pages/slots allocated by a prior [`CachePort::reserve_step`] call.
    fn rollback_step(&mut self, items: &[StepReserveItem], plan: &StepCachePlan);

    /// Commits a completed step's computed tokens up to `committed_len` into prefix cache storage.
    fn commit_step(&mut self, _handle: SlotHandle, _committed_len: u32, _step_tokens: &[u32]) {}

    /// Releases uncommitted reserved pages beyond `committed_len`.
    fn trim_uncommitted(&mut self, _handle: SlotHandle, _committed_len: u32) {}

    /// Releases all pages and slots owned by `handle` (idempotent if already released).
    fn release_request(&mut self, handle: SlotHandle);
}

/// Zero-copy slice payload written into one slot of a `PlanRing` target.
#[derive(Debug, Clone, Copy)]
pub struct PlanPayload<'a> {
    pub header: &'a PlanHeader,
    pub req_slots: &'a [u32],
    pub req_generations: &'a [u32],
    pub q_lens: &'a [u32],
    pub seq_lens: &'a [u32],
    pub token_ids: &'a [u32],
    pub page_delta_req_slots: &'a [u32],
    pub page_delta_logical_pages: &'a [u32],
    pub page_delta_physical_pages: &'a [u32],
    pub state_op_codes: &'a [u32],
    pub state_op_slots: &'a [u32],
    pub state_op_args: &'a [u32],
}

/// Sink receiving validated step plans (e.g., pinned `PlanRing` or test recorder).
pub trait PlanTarget {
    fn write_slot(
        &mut self,
        ring_slot: usize,
        payload: &PlanPayload<'_>,
    ) -> Result<(), ContractError>;
    fn write_count(&self) -> u64;
}

/// User request submitted to [`Scheduler::submit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestInput {
    pub req_id: ReqId,
    pub prompt_tokens: Vec<u32>,
    pub max_new_tokens: u32,
    pub priority: u8,
}

/// Per-request metadata captured in an [`InFlightSlot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotEntry {
    pub handle: SlotHandle,
    pub req_id: ReqId,
    pub was_prefill: bool,
    pub q_len: u32,
    pub max_commit_tokens: u32,
    pub prev_seq_len: u32,
    pub new_seq_len: u32,
    pub dependency_step: Option<u64>,
}

/// Fixed two-state ring slot entry preventing per-step heap transaction machines.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum InFlightSlot {
    #[default]
    Free,
    InFlight {
        step_id: u64,
        entries: Vec<SlotEntry>,
        cancel_mask: u64,
    },
}

/// Metadata returned when a step is successfully scheduled and written to `PlanTarget`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduledStep {
    pub ring_slot: usize,
    pub header: PlanHeader,
}

/// Multi-token decode completion for one request in a width-aware decode step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeCompletion {
    pub tokens: Vec<u32>,
    pub stop: bool,
}

/// Single emitted token produced by [`Scheduler::complete_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenEmission {
    pub req_id: ReqId,
    pub handle: SlotHandle,
    pub token_id: u32,
    pub finished: bool,
}

/// Completion summary returned by [`Scheduler::complete_step`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StepOutcome {
    pub step_id: u64,
    pub emitted: Vec<TokenEmission>,
    pub finished: Vec<(ReqId, SlotHandle)>,
    pub cancelled: Vec<(ReqId, SlotHandle)>,
}

/// Errors returned by [`Scheduler`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduleError {
    Contract(ContractError),
    Fsm(FsmError),
    Cache(CacheError),
    InvalidRequest(&'static str),
    BatchFull,
    InvalidSlotHandle(SlotHandle),
    RequestInFlight(SlotHandle),
    UnknownStep(u64),
    TokenCountMismatch { expected: usize, actual: usize },
    LayoutCapacityExceeded(&'static str),
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Contract(e) => write!(f, "contract error: {e}"),
            Self::Fsm(e) => write!(f, "FSM error: {e}"),
            Self::Cache(e) => write!(f, "cache error: {e}"),
            Self::InvalidRequest(msg) => write!(f, "invalid request: {msg}"),
            Self::BatchFull => write!(f, "scheduler batch table is full"),
            Self::InvalidSlotHandle(h) => {
                write!(
                    f,
                    "stale or unknown slot handle (slot={}, gen={})",
                    h.slot.0, h.gen.0
                )
            }
            Self::RequestInFlight(h) => {
                write!(
                    f,
                    "request (slot={}, gen={}) is currently in-flight",
                    h.slot.0, h.gen.0
                )
            }
            Self::UnknownStep(step_id) => {
                write!(f, "unknown or already completed step_id={step_id}")
            }
            Self::TokenCountMismatch { expected, actual } => {
                write!(
                    f,
                    "sampled token count mismatch: expected {expected}, got {actual}"
                )
            }
            Self::LayoutCapacityExceeded(field) => {
                write!(f, "step output exceeded PlanLayout capacity for '{field}'")
            }
        }
    }
}

impl std::error::Error for ScheduleError {}

impl From<ContractError> for ScheduleError {
    fn from(err: ContractError) -> Self {
        Self::Contract(err)
    }
}

impl From<FsmError> for ScheduleError {
    fn from(err: FsmError) -> Self {
        Self::Fsm(err)
    }
}

impl From<CacheError> for ScheduleError {
    fn from(err: CacheError) -> Self {
        Self::Cache(err)
    }
}

fn record_affected(
    handle: SlotHandle,
    req_id: ReqId,
    handles: &mut Vec<SlotHandle>,
    reqs: &mut Vec<(SlotHandle, ReqId)>,
) {
    if !handles.contains(&handle) {
        handles.push(handle);
        reqs.push((handle, req_id));
    }
}

#[derive(Debug, Clone)]
struct ActiveRequest {
    req_id: ReqId,
    priority: u8,
    submit_seq: u64,
    fsm: RequestFSM,
    prompt_tokens: Vec<u32>,
    generated_tokens: Vec<u32>,
    max_new_tokens: u32,
    prefill_pos: u32,
    prefill_target_len: u32,
    committed_len: u32,
    provisional_len: Option<u32>,
    deferred_step: Option<u64>,
}

impl ActiveRequest {
    fn token_at(&self, index: usize) -> u32 {
        let prompt_len = self.prompt_tokens.len();
        if index < prompt_len {
            self.prompt_tokens[index]
        } else {
            self.generated_tokens[index - prompt_len]
        }
    }

    fn copy_all_tokens_into(&self, out: &mut Vec<u32>) {
        out.clear();
        out.reserve(self.prompt_tokens.len() + self.generated_tokens.len());
        out.extend_from_slice(&self.prompt_tokens);
        out.extend_from_slice(&self.generated_tokens);
    }

    fn last_token(&self) -> u32 {
        self.generated_tokens
            .last()
            .copied()
            .or_else(|| self.prompt_tokens.last().copied())
            .unwrap_or(0)
    }
}

#[derive(Debug, Clone)]
struct SlotRecord {
    gen: Generation,
    request: Option<ActiveRequest>,
}

impl SlotRecord {
    fn new() -> Self {
        Self {
            gen: Generation(1),
            request: None,
        }
    }

    fn matches(&self, handle: SlotHandle) -> bool {
        self.request.is_some() && self.gen == handle.gen
    }
}

// Stack-only zero-sized typestate markers enforcing upfront validation before PlanTarget writes.
struct DraftPlan;
struct CheckedPlan;
struct ReservedPlan;

struct StepPlan<State> {
    ring_slot: usize,
    step_id: u64,
    epoch: u64,
    mode: StepMode,
    entries: Vec<SlotEntry>,
    req_slots: Vec<u32>,
    req_generations: Vec<u32>,
    q_lens: Vec<u32>,
    seq_lens: Vec<u32>,
    token_ids: Vec<u32>,
    reserve_items: Vec<StepReserveItem>,
    newly_bound: Vec<(SlotHandle, Vec<u32>, u32)>,
    page_deltas: Vec<PageDelta>,
    state_ops: Vec<StateOp>,
    reserved_plan: StepCachePlan,
    _state: PhantomData<State>,
}

impl StepPlan<DraftPlan> {
    fn new(ring_slot: usize, step_id: u64, epoch: u64, mode: StepMode) -> Self {
        Self {
            ring_slot,
            step_id,
            epoch,
            mode,
            entries: Vec::new(),
            req_slots: Vec::new(),
            req_generations: Vec::new(),
            q_lens: Vec::new(),
            seq_lens: Vec::new(),
            token_ids: Vec::new(),
            reserve_items: Vec::new(),
            newly_bound: Vec::new(),
            page_deltas: Vec::new(),
            state_ops: Vec::new(),
            reserved_plan: StepCachePlan::default(),
            _state: PhantomData,
        }
    }

    fn push_entry_with_reserve(
        &mut self,
        entry: SlotEntry,
        tokens: &[u32],
        is_new_admission: bool,
        bind_prefix_tokens: Option<(Vec<u32>, u32)>,
        reserve_seq_len: u32,
    ) {
        self.req_slots.push(entry.handle.slot.0);
        self.req_generations.push(entry.handle.gen.0);
        self.q_lens.push(entry.q_len);
        self.seq_lens.push(entry.new_seq_len);
        self.token_ids.extend_from_slice(tokens);
        self.reserve_items.push(StepReserveItem {
            handle: entry.handle,
            prev_seq_len: entry.prev_seq_len,
            new_seq_len: reserve_seq_len,
            is_new_admission,
        });
        if let Some((all_tokens, resume_pos)) = bind_prefix_tokens {
            self.newly_bound
                .push((entry.handle, all_tokens, resume_pos));
        }
        self.entries.push(entry);
    }

    fn push_entry(
        &mut self,
        entry: SlotEntry,
        tokens: &[u32],
        is_new_admission: bool,
        bind_prefix_tokens: Option<(Vec<u32>, u32)>,
    ) {
        let reserve_seq_len = entry.new_seq_len;
        self.push_entry_with_reserve(
            entry,
            tokens,
            is_new_admission,
            bind_prefix_tokens,
            reserve_seq_len,
        );
    }

    fn check(
        self,
        config: &RuntimeConfig,
        slots: &[SlotRecord],
        in_flight: &[InFlightSlot; PLAN_RING_SLOTS],
    ) -> Result<StepPlan<CheckedPlan>, ScheduleError> {
        if !config.sync_rule.schedules.is_empty() {
            config.sync_rule.validate()?;
        }

        if self.entries.is_empty() {
            return Err(ScheduleError::InvalidRequest("empty candidate step"));
        }
        if self.entries.len() > (config.layout.max_batch as usize).min(MAX_STEP_BATCH) {
            return Err(ScheduleError::LayoutCapacityExceeded("max_batch"));
        }
        if self.token_ids.len() > config.layout.max_tokens as usize {
            return Err(ScheduleError::LayoutCapacityExceeded("token_ids"));
        }
        if self
            .entries
            .iter()
            .filter(|entry| entry.was_prefill)
            .map(|entry| entry.q_len as usize)
            .sum::<usize>()
            > config.max_prefill_tokens as usize
        {
            return Err(ScheduleError::LayoutCapacityExceeded("max_prefill_tokens"));
        }

        for entry in &self.entries {
            let slot_rec = slots
                .get(entry.handle.slot.0 as usize)
                .ok_or(ScheduleError::InvalidSlotHandle(entry.handle))?;
            if !slot_rec.matches(entry.handle) {
                return Err(ScheduleError::InvalidSlotHandle(entry.handle));
            }
            let req = slot_rec
                .request
                .as_ref()
                .ok_or(ScheduleError::InvalidSlotHandle(entry.handle))?;

            let in_flight_dup = in_flight.iter().any(|slot| match slot {
                InFlightSlot::Free => false,
                InFlightSlot::InFlight { entries, .. } => {
                    entries.iter().any(|e| e.handle == entry.handle)
                }
            });
            if in_flight_dup {
                return Err(ScheduleError::RequestInFlight(entry.handle));
            }

            let state_ok = match (self.mode, entry.was_prefill) {
                (StepMode::Prefill | StepMode::Mixed, true) => matches!(
                    req.fsm.state(),
                    RequestState::Queued | RequestState::Prefilling
                ),
                (StepMode::Decode | StepMode::Mixed, false) => {
                    req.fsm.state() == RequestState::Decoding
                }
                _ => false,
            };
            if !state_ok {
                return Err(ScheduleError::Fsm(FsmError::InvalidTransition {
                    from: req.fsm.state(),
                    event: if entry.was_prefill {
                        FsmEvent::StartPrefill
                    } else {
                        FsmEvent::StartDecode
                    },
                }));
            }
        }

        Ok(StepPlan {
            ring_slot: self.ring_slot,
            step_id: self.step_id,
            epoch: self.epoch,
            mode: self.mode,
            entries: self.entries,
            req_slots: self.req_slots,
            req_generations: self.req_generations,
            q_lens: self.q_lens,
            seq_lens: self.seq_lens,
            token_ids: self.token_ids,
            reserve_items: self.reserve_items,
            newly_bound: self.newly_bound,
            page_deltas: self.page_deltas,
            state_ops: self.state_ops,
            reserved_plan: self.reserved_plan,
            _state: PhantomData,
        })
    }
}

impl StepPlan<CheckedPlan> {
    fn reserve<C: CachePort>(
        mut self,
        cache: &mut C,
        config: &RuntimeConfig,
    ) -> Result<StepPlan<ReservedPlan>, ScheduleError> {
        let mut bound_handles: Vec<SlotHandle> = Vec::with_capacity(self.newly_bound.len());

        for (handle, tokens, resume_pos) in &self.newly_bound {
            match cache.bind_prefix(*handle, tokens, *resume_pos) {
                Ok(deltas) => {
                    bound_handles.push(*handle);
                    self.page_deltas.extend(deltas);
                }
                Err(err) => {
                    for h in bound_handles {
                        cache.release_request(h);
                    }
                    return Err(ScheduleError::Cache(err));
                }
            }
        }

        if self.page_deltas.len() > config.layout.max_page_updates as usize {
            for h in bound_handles {
                cache.release_request(h);
            }
            return Err(ScheduleError::LayoutCapacityExceeded("page_deltas"));
        }

        let step_plan = match cache.reserve_step(&self.reserve_items, config.decode_headroom_pages)
        {
            Ok(plan) => plan,
            Err(err) => {
                for h in bound_handles {
                    cache.release_request(h);
                }
                return Err(ScheduleError::Cache(err));
            }
        };

        self.page_deltas.extend_from_slice(&step_plan.page_deltas);
        self.state_ops.extend_from_slice(&step_plan.state_ops);

        if self.page_deltas.len() > config.layout.max_page_updates as usize {
            cache.rollback_step(&self.reserve_items, &step_plan);
            for h in bound_handles {
                cache.release_request(h);
            }
            return Err(ScheduleError::LayoutCapacityExceeded("page_deltas"));
        }
        if self.state_ops.len() > config.layout.max_state_ops as usize {
            cache.rollback_step(&self.reserve_items, &step_plan);
            for h in bound_handles {
                cache.release_request(h);
            }
            return Err(ScheduleError::LayoutCapacityExceeded("state_ops"));
        }

        Ok(StepPlan {
            ring_slot: self.ring_slot,
            step_id: self.step_id,
            epoch: self.epoch,
            mode: self.mode,
            entries: self.entries,
            req_slots: self.req_slots,
            req_generations: self.req_generations,
            q_lens: self.q_lens,
            seq_lens: self.seq_lens,
            token_ids: self.token_ids,
            reserve_items: self.reserve_items,
            newly_bound: self.newly_bound,
            page_deltas: self.page_deltas,
            state_ops: self.state_ops,
            reserved_plan: step_plan,
            _state: PhantomData,
        })
    }
}

impl StepPlan<ReservedPlan> {
    fn emit<C: CachePort>(
        self,
        cache: &mut C,
        target: &mut dyn PlanTarget,
        layout: &PlanLayout,
        runtime_generation: u64,
    ) -> Result<(ScheduledStep, Vec<SlotEntry>, Vec<SlotHandle>), ScheduleError> {
        let flags = match self.mode {
            StepMode::Prefill => PlanFlags::HAS_PREFILL,
            StepMode::Decode => PlanFlags::HAS_DECODE,
            StepMode::Mixed => PlanFlags::HAS_PREFILL | PlanFlags::HAS_DECODE,
            StepMode::Idle => PlanFlags::IS_DUMMY,
        };
        let header = PlanHeader {
            step_id: self.step_id,
            collective_epoch: self.epoch,
            runtime_generation,
            step_mode: self.mode as u32,
            layout_id: layout.layout_id,
            num_requests: self.entries.len() as u32,
            num_tokens: self.token_ids.len() as u32,
            num_page_updates: self.page_deltas.len() as u32,
            num_state_ops: self.state_ops.len() as u32,
            flags: flags.bits(),
            abi_version: ABI_VERSION,
            _reserved: [0; 2],
        };

        let mut pd_slots = Vec::with_capacity(self.page_deltas.len());
        let mut pd_logical = Vec::with_capacity(self.page_deltas.len());
        let mut pd_physical = Vec::with_capacity(self.page_deltas.len());
        for d in &self.page_deltas {
            pd_slots.push(d.slot.0);
            pd_logical.push(d.logical_page);
            pd_physical.push(d.physical_page);
        }

        let mut so_codes = Vec::with_capacity(self.state_ops.len());
        let mut so_slots = Vec::with_capacity(self.state_ops.len());
        let mut so_args = Vec::with_capacity(self.state_ops.len());
        for op in &self.state_ops {
            so_codes.push(op.code);
            so_slots.push(op.slot.0);
            so_args.push(op.arg);
        }

        let payload = PlanPayload {
            header: &header,
            req_slots: &self.req_slots,
            req_generations: &self.req_generations,
            q_lens: &self.q_lens,
            seq_lens: &self.seq_lens,
            token_ids: &self.token_ids,
            page_delta_req_slots: &pd_slots,
            page_delta_logical_pages: &pd_logical,
            page_delta_physical_pages: &pd_physical,
            state_op_codes: &so_codes,
            state_op_slots: &so_slots,
            state_op_args: &so_args,
        };

        if let Err(err) = target.write_slot(self.ring_slot, &payload) {
            cache.rollback_step(&self.reserve_items, &self.reserved_plan);
            for (handle, _, _) in self.newly_bound {
                cache.release_request(handle);
            }
            return Err(ScheduleError::Contract(err));
        }

        let newly_admitted = self
            .newly_bound
            .into_iter()
            .map(|(handle, _, _)| handle)
            .collect();
        Ok((
            ScheduledStep {
                ring_slot: self.ring_slot,
                header,
            },
            self.entries,
            newly_admitted,
        ))
    }
}

#[derive(Debug, Clone)]
struct DeferredDecodeEntry {
    handle: SlotHandle,
    req_id: ReqId,
    new_seq_len: u32,
    gen_idx: usize,
    pre_cancelled: bool,
}

#[derive(Debug, Clone)]
struct DeferredBlockEntry {
    handle: SlotHandle,
    req_id: ReqId,
    base_seq_len: u32,
    window: u32,
    pre_cancelled: bool,
}

/// Model- and backend-agnostic continuous batching scheduler.
pub struct Scheduler<C: CachePort> {
    config: RuntimeConfig,
    cache: C,
    slots: Vec<SlotRecord>,
    in_flight: [InFlightSlot; PLAN_RING_SLOTS],
    deferred_decodes: HashMap<u64, Vec<DeferredDecodeEntry>>,
    deferred_blocks: HashMap<u64, Vec<DeferredBlockEntry>>,
    next_ring_slot: usize,
    next_step_id: u64,
    next_submit_seq: u64,
    last_step_mode: Option<StepMode>,
}

impl<C: CachePort> Scheduler<C> {
    /// Creates a scheduler after validating `config`.
    ///
    /// # Panics
    /// Panics if `config.validate()` fails.
    #[must_use]
    pub fn new(config: RuntimeConfig, cache: C) -> Self {
        Self::try_new(config, cache).expect("invalid RuntimeConfig for Scheduler")
    }

    /// Validated constructor returning [`ScheduleError`] instead of panicking.
    pub fn try_new(config: RuntimeConfig, cache: C) -> Result<Self, ScheduleError> {
        config.validate()?;
        let max_batch = config.layout.max_batch as usize;
        let slots = (0..max_batch).map(|_| SlotRecord::new()).collect();
        Ok(Self {
            config,
            cache,
            slots,
            in_flight: std::array::from_fn(|_| InFlightSlot::Free),
            deferred_decodes: HashMap::new(),
            deferred_blocks: HashMap::new(),
            next_ring_slot: 0,
            next_step_id: 1,
            next_submit_seq: 0,
            last_step_mode: None,
        })
    }

    /// Returns a shared reference to the underlying cache port.
    #[must_use]
    pub const fn cache(&self) -> &C {
        &self.cache
    }

    /// Returns a mutable reference to the underlying cache port.
    pub fn cache_mut(&mut self) -> &mut C {
        &mut self.cache
    }

    /// Returns the frozen startup configuration.
    #[must_use]
    pub const fn config(&self) -> &RuntimeConfig {
        &self.config
    }

    /// Returns the fixed-size `[InFlightSlot; PLAN_RING_SLOTS]` ring table.
    #[must_use]
    pub const fn in_flight_slots(&self) -> &[InFlightSlot; PLAN_RING_SLOTS] {
        &self.in_flight
    }

    /// Returns the lifecycle state of a live `SlotHandle`, or `None` if stale/freed.
    #[must_use]
    pub fn request_state(&self, handle: SlotHandle) -> Option<RequestState> {
        let slot = self.slots.get(handle.slot.0 as usize)?;
        if !slot.matches(handle) {
            return None;
        }
        slot.request.as_ref().map(|r| r.fsm.state())
    }

    /// Returns tokens generated so far for a live `SlotHandle`.
    #[must_use]
    pub fn generated_tokens(&self, handle: SlotHandle) -> Option<&[u32]> {
        let slot = self.slots.get(handle.slot.0 as usize)?;
        if !slot.matches(handle) {
            return None;
        }
        slot.request.as_ref().map(|r| r.generated_tokens.as_slice())
    }

    /// Submits a new request into a free batch slot, returning its ABA-protected [`SlotHandle`].
    pub fn submit(&mut self, req: RequestInput) -> Result<SlotHandle, ScheduleError> {
        if req.prompt_tokens.is_empty() {
            return Err(ScheduleError::InvalidRequest(
                "prompt_tokens must not be empty",
            ));
        }
        let Some((slot_idx, slot_rec)) = self
            .slots
            .iter_mut()
            .enumerate()
            .find(|(_, s)| s.request.is_none())
        else {
            return Err(ScheduleError::BatchFull);
        };

        let handle = SlotHandle::new(SlotId(slot_idx as u32), slot_rec.gen);
        let prefill_target_len = req.prompt_tokens.len() as u32;
        let submit_seq = self.next_submit_seq;
        self.next_submit_seq = self.next_submit_seq.wrapping_add(1);

        slot_rec.request = Some(ActiveRequest {
            req_id: req.req_id,
            priority: req.priority,
            submit_seq,
            fsm: RequestFSM::new(),
            prompt_tokens: req.prompt_tokens,
            generated_tokens: Vec::new(),
            max_new_tokens: req.max_new_tokens,
            prefill_pos: 0,
            prefill_target_len,
            committed_len: 0,
            provisional_len: None,
            deferred_step: None,
        });
        Ok(handle)
    }

    /// Cancels a live request, marking `cancel_mask` if in-flight and bumping slot generation.
    pub fn cancel(&mut self, handle: SlotHandle) -> Result<(), ScheduleError> {
        let idx = handle.slot.0 as usize;
        let slot_rec = self
            .slots
            .get_mut(idx)
            .ok_or(ScheduleError::InvalidSlotHandle(handle))?;
        if !slot_rec.matches(handle) {
            return Err(ScheduleError::InvalidSlotHandle(handle));
        }

        let mut req = slot_rec
            .request
            .take()
            .ok_or(ScheduleError::InvalidSlotHandle(handle))?;
        req.fsm.transition(FsmEvent::Cancel)?;
        slot_rec.gen = slot_rec.gen.next();

        for entries in self.deferred_blocks.values_mut() {
            for entry in entries {
                if entry.handle == handle {
                    entry.pre_cancelled = true;
                }
            }
        }

        let mut marked_in_flight = false;
        for ring_slot in &mut self.in_flight {
            if let InFlightSlot::InFlight {
                entries,
                cancel_mask,
                ..
            } = ring_slot
            {
                for (entry_idx, entry) in entries.iter().enumerate() {
                    if entry.handle == handle {
                        *cancel_mask |= 1u64 << entry_idx;
                        marked_in_flight = true;
                    }
                }
            }
        }

        if !marked_in_flight {
            self.cache.release_request(handle);
        }
        Ok(())
    }

    /// Aborts an in-flight or deferred step and every request attached to its overlap chain.
    ///
    /// Removes affected in-flight entries (including successors linked by `dependency_step`
    /// or shared handles), matching deferred entries, cancels and bumps generations of the
    /// affected slots, and releases each affected handle exactly once.
    pub fn abort_step(&mut self, step_id: u64) -> Result<StepOutcome, ScheduleError> {
        let target_in_flight = self.in_flight.iter().any(|slot| match slot {
            InFlightSlot::Free => false,
            InFlightSlot::InFlight { step_id: id, .. } => *id == step_id,
        });
        let target_deferred = self.deferred_blocks.contains_key(&step_id);
        if !target_in_flight && !target_deferred {
            return Err(ScheduleError::UnknownStep(step_id));
        }

        let mut affected_steps: Vec<u64> = Vec::new();
        if target_deferred {
            affected_steps.push(step_id);
        }
        let mut affected_handles: Vec<SlotHandle> = Vec::new();
        let mut affected_req: Vec<(SlotHandle, ReqId)> = Vec::new();
        if let Some(entries) = self.deferred_blocks.get(&step_id) {
            for entry in entries {
                record_affected(
                    entry.handle,
                    entry.req_id,
                    &mut affected_handles,
                    &mut affected_req,
                );
            }
        }
        for slot in &self.in_flight {
            if let InFlightSlot::InFlight {
                step_id: id,
                entries,
                ..
            } = slot
            {
                for entry in entries {
                    if *id == step_id || entry.dependency_step == Some(step_id) {
                        record_affected(
                            entry.handle,
                            entry.req_id,
                            &mut affected_handles,
                            &mut affected_req,
                        );
                    }
                }
            }
        }

        loop {
            let mut changed = false;
            for slot in &self.in_flight {
                if let InFlightSlot::InFlight { entries, .. } = slot {
                    for entry in entries {
                        let linked = affected_handles.contains(&entry.handle)
                            || entry
                                .dependency_step
                                .is_some_and(|dep| affected_steps.contains(&dep));
                        if linked && !affected_handles.contains(&entry.handle) {
                            record_affected(
                                entry.handle,
                                entry.req_id,
                                &mut affected_handles,
                                &mut affected_req,
                            );
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        for slot in &mut self.in_flight {
            let (step_id, old_entries, old_mask) = match slot {
                InFlightSlot::Free => continue,
                InFlightSlot::InFlight {
                    step_id,
                    entries,
                    cancel_mask,
                } => (*step_id, std::mem::take(entries), *cancel_mask),
            };
            let mut new_entries = Vec::with_capacity(old_entries.len());
            let mut new_mask = 0u64;
            for (idx, entry) in old_entries.into_iter().enumerate() {
                let remove = affected_handles.contains(&entry.handle)
                    || entry
                        .dependency_step
                        .is_some_and(|dep| affected_steps.contains(&dep));
                if remove {
                    continue;
                }
                if ((old_mask >> idx) & 1) != 0 {
                    new_mask |= 1u64 << new_entries.len();
                }
                new_entries.push(entry);
            }
            if new_entries.is_empty() {
                *slot = InFlightSlot::Free;
            } else {
                *slot = InFlightSlot::InFlight {
                    step_id,
                    entries: new_entries,
                    cancel_mask: new_mask,
                };
            }
        }

        let mut removed_deferred_steps: Vec<u64> = Vec::new();
        let deferred_keys: Vec<u64> = self.deferred_blocks.keys().copied().collect();
        for key in deferred_keys {
            if let Some(entries) = self.deferred_blocks.get_mut(&key) {
                if affected_steps.contains(&key) {
                    entries.clear();
                } else {
                    entries.retain(|entry| !affected_handles.contains(&entry.handle));
                }
                if entries.is_empty() {
                    self.deferred_blocks.remove(&key);
                    removed_deferred_steps.push(key);
                }
            }
        }

        let mut outcome = StepOutcome {
            step_id,
            emitted: Vec::new(),
            finished: Vec::new(),
            cancelled: Vec::new(),
        };
        for (handle, entry_req_id) in affected_req {
            let mut req_id = entry_req_id;
            if let Some(slot_rec) = self.slots.get_mut(handle.slot.0 as usize) {
                if slot_rec.matches(handle) {
                    if let Some(mut req) = slot_rec.request.take() {
                        let _ = req.fsm.transition(FsmEvent::Cancel);
                        req_id = req.req_id;
                        slot_rec.gen = slot_rec.gen.next();
                    }
                }
            }
            self.cache.release_request(handle);
            outcome.cancelled.push((req_id, handle));
        }

        if !removed_deferred_steps.is_empty() {
            for slot in &mut self.slots {
                if let Some(req) = slot.request.as_mut() {
                    if req
                        .deferred_step
                        .is_some_and(|dep| removed_deferred_steps.contains(&dep))
                    {
                        req.provisional_len = None;
                        req.deferred_step = None;
                    }
                }
            }
        }

        Ok(outcome)
    }

    /// Discards a deferred block step through the same cleanup path as [`Self::abort_step`].
    pub fn discard_deferred(&mut self, step_id: u64) -> Result<StepOutcome, ScheduleError> {
        if !self.deferred_blocks.contains_key(&step_id) {
            return Err(ScheduleError::UnknownStep(step_id));
        }
        self.abort_step(step_id)
    }

    /// Preempts an active non-in-flight request (`Prefilling | Decoding -> Preempted -> Queued`),
    /// freeing its cache pages/slots while preserving prompt and generated tokens for recompute.
    pub fn preempt(&mut self, handle: SlotHandle) -> Result<(), ScheduleError> {
        if self.is_handle_in_flight(handle) {
            return Err(ScheduleError::RequestInFlight(handle));
        }
        let slot_idx = handle.slot.0 as usize;
        let protected = {
            let slot_rec = self
                .slots
                .get(slot_idx)
                .ok_or(ScheduleError::InvalidSlotHandle(handle))?;
            if !slot_rec.matches(handle) {
                return Err(ScheduleError::InvalidSlotHandle(handle));
            }
            slot_rec.request.as_ref().is_some_and(|r| {
                r.provisional_len.is_some() || r.deferred_step.is_some()
            }) || self.handle_has_deferred_entry(handle)
        };
        if protected {
            return Err(ScheduleError::RequestInFlight(handle));
        }
        let slot_rec = self
            .slots
            .get_mut(slot_idx)
            .ok_or(ScheduleError::InvalidSlotHandle(handle))?;
        let req = slot_rec
            .request
            .as_mut()
            .ok_or(ScheduleError::InvalidSlotHandle(handle))?;

        req.fsm.transition(FsmEvent::Preempt)?;
        self.cache.release_request(handle);
        req.prefill_pos = 0;
        req.committed_len = 0;
        req.prefill_target_len = (req.prompt_tokens.len() + req.generated_tokens.len()) as u32;
        req.fsm.transition(FsmEvent::Requeue)?;
        Ok(())
    }

    /// Schedules a decode step reserving up to `max_burst_steps * decode_verify_width` tokens
    /// per active decode slot so GPU-driven `WHILE` graph execution can run multiple steps safely.
    pub fn schedule_decode_burst(
        &mut self,
        epoch: u64,
        max_burst_steps: u32,
        ring_writer: &mut dyn PlanTarget,
    ) -> Result<Option<(ScheduledStep, Vec<u32>)>, ScheduleError> {
        self.schedule_decode_burst_with_mixed(epoch, max_burst_steps, false, ring_writer)
    }

    /// Like [`Self::schedule_decode_burst`], optionally packing pending prefill into mixed steps.
    pub fn schedule_decode_burst_with_mixed(
        &mut self,
        epoch: u64,
        max_burst_steps: u32,
        allow_mixed: bool,
        ring_writer: &mut dyn PlanTarget,
    ) -> Result<Option<(ScheduledStep, Vec<u32>)>, ScheduleError> {
        if max_burst_steps <= 1 {
            return match self.schedule_step_with_mixed(epoch, ring_writer, allow_mixed)? {
                None => Ok(None),
                Some(step) => {
                    let lens = match &self.in_flight[step.ring_slot] {
                        InFlightSlot::InFlight { entries, .. } => {
                            entries.iter().map(|e| e.new_seq_len).collect()
                        }
                        InFlightSlot::Free => Vec::new(),
                    };
                    Ok(Some((step, lens)))
                }
            };
        }

        let in_flight_count = self
            .in_flight
            .iter()
            .filter(|s| matches!(s, InFlightSlot::InFlight { .. }))
            .count();
        if in_flight_count > 0 || !self.deferred_blocks.is_empty() {
            return self.schedule_decode_burst_with_mixed(epoch, 1, false, ring_writer);
        }
        let Some(ring_slot) = self.next_free_ring_slot() else {
            return Ok(None);
        };
        let (prefilling, queued, decoding) = self.collect_candidates();
        if !prefilling.is_empty() || !queued.is_empty() || decoding.is_empty() {
            return self.schedule_decode_burst_with_mixed(epoch, 1, allow_mixed, ring_writer);
        }

        let max_reqs = (self.config.layout.max_batch as usize)
            .min(MAX_STEP_BATCH)
            .min(self.config.layout.max_tokens as usize);
        if max_reqs == 0 {
            return Ok(None);
        }
        let mut active: Vec<usize> = decoding.iter().copied().take(max_reqs).collect();
        let width = self.config.decode_verify_width;
        let mut burst = max_burst_steps;

        while !active.is_empty() {
            let mut draft =
                StepPlan::<DraftPlan>::new(ring_slot, self.next_step_id, epoch, StepMode::Decode);
            let mut reserve_lens = Vec::with_capacity(active.len());
            for &idx in &active {
                let slot_rec = &self.slots[idx];
                let req = slot_rec.request.as_ref().expect("decoding present");
                let handle = SlotHandle::new(SlotId(idx as u32), slot_rec.gen);
                let prev_seq_len = req.committed_len;
                let new_seq_len = prev_seq_len + width;
                let remaining = req
                    .max_new_tokens
                    .saturating_sub(req.generated_tokens.len() as u32);
                let budget_tokens = burst
                    .saturating_mul(width)
                    .min(remaining.saturating_add(width.saturating_sub(1)))
                    .max(width);
                let reserve_len = prev_seq_len.saturating_add(budget_tokens);
                reserve_lens.push(reserve_len);
                let mut tokens = vec![0u32; width as usize];
                tokens[0] = req.last_token();
                draft.push_entry_with_reserve(
                    SlotEntry {
                        handle,
                        req_id: req.req_id,
                        was_prefill: false,
                        q_len: width,
                        max_commit_tokens: budget_tokens,
                        prev_seq_len,
                        new_seq_len,
                        dependency_step: None,
                    },
                    &tokens,
                    false,
                    None,
                    reserve_len,
                );
            }

            let checked = draft.check(&self.config, &self.slots, &self.in_flight)?;
            match checked.reserve(&mut self.cache, &self.config) {
                Ok(reserved) => {
                    let (scheduled, entries, _) = reserved.emit(
                        &mut self.cache,
                        ring_writer,
                        &self.config.layout,
                        self.config.runtime_generation,
                    )?;
                    self.commit_in_flight(
                        ring_slot,
                        scheduled.header.step_id,
                        entries,
                        StepMode::Decode,
                    );
                    return Ok(Some((scheduled, reserve_lens)));
                }
                Err(
                    ScheduleError::Cache(CacheError::OutOfMemory { .. })
                    | ScheduleError::LayoutCapacityExceeded("page_deltas"),
                ) => {
                    if burst > 1 {
                        burst = (burst / 2).max(1);
                        continue;
                    }
                    if let Some(prefill_victim) = self.find_preemptable_prefill_victim() {
                        self.preempt(prefill_victim)?;
                        continue;
                    }
                    if active.len() > 1 {
                        let victim_idx = active.pop().expect("len > 1");
                        let victim_handle =
                            SlotHandle::new(SlotId(victim_idx as u32), self.slots[victim_idx].gen);
                        self.preempt(victim_handle)?;
                        continue;
                    }
                    return Ok(None);
                }
                Err(other) => return Err(other),
            }
        }
        Ok(None)
    }

    /// Runs upfront FSM/Sync/Cache checks and emits at most one `Prefill` or `Decode` step.
    pub fn schedule_step(
        &mut self,
        epoch: u64,
        ring_writer: &mut dyn PlanTarget,
    ) -> Result<Option<ScheduledStep>, ScheduleError> {
        self.schedule_step_with_mixed(epoch, ring_writer, false)
    }

    /// Optionally packs prefill into spare capacity after scheduling ready decodes.
    pub fn schedule_step_with_mixed(
        &mut self,
        epoch: u64,
        ring_writer: &mut dyn PlanTarget,
        allow_mixed: bool,
    ) -> Result<Option<ScheduledStep>, ScheduleError> {
        let in_flight_count = self
            .in_flight
            .iter()
            .filter(|s| matches!(s, InFlightSlot::InFlight { .. }))
            .count();
        if in_flight_count >= self.config.max_in_flight {
            return Ok(None);
        }

        let Some(ring_slot) = self.next_free_ring_slot() else {
            return Ok(None);
        };

        let (prefilling, queued, decoding) = self.collect_candidates();
        if prefilling.is_empty() && queued.is_empty() && decoding.is_empty() {
            return Ok(None);
        }

        let has_prefill = !prefilling.is_empty() || !queued.is_empty();
        let max_decode = (self.config.layout.max_batch as usize)
            .min(MAX_STEP_BATCH)
            .min(self.config.layout.max_tokens as usize);
        if allow_mixed && has_prefill && !decoding.is_empty() && decoding.len() < max_decode {
            if let Some(step) = self.try_schedule_prefill(
                ring_slot,
                epoch,
                &prefilling,
                &queued,
                &decoding,
                ring_writer,
            )? {
                return Ok(Some(step));
            }
        }

        let prefer_decode = !decoding.is_empty()
            && matches!(
                self.last_step_mode,
                Some(StepMode::Prefill | StepMode::Mixed)
            );

        if prefer_decode {
            if let Some(step) =
                self.try_schedule_decode(ring_slot, epoch, &decoding, ring_writer)?
            {
                return Ok(Some(step));
            }
            if let Some(step) =
                self.try_schedule_prefill(ring_slot, epoch, &prefilling, &queued, &[], ring_writer)?
            {
                return Ok(Some(step));
            }
            return Ok(None);
        }

        if has_prefill {
            if let Some(step) =
                self.try_schedule_prefill(ring_slot, epoch, &prefilling, &queued, &[], ring_writer)?
            {
                return Ok(Some(step));
            }
        }

        if !decoding.is_empty() {
            return self.try_schedule_decode(ring_slot, epoch, &decoding, ring_writer);
        }

        Ok(None)
    }

    /// Completes an in-flight step, dropping cancelled outputs (even on simultaneous EOS)
    /// and advancing FSMs + committed lengths for active requests.
    pub fn complete_step(
        &mut self,
        step_id: u64,
        sampled_tokens: &[u32],
        eos_mask: u64,
    ) -> Result<StepOutcome, ScheduleError> {
        let Some(ring_idx) = self.in_flight.iter().position(|slot| match slot {
            InFlightSlot::Free => false,
            InFlightSlot::InFlight { step_id: id, .. } => *id == step_id,
        }) else {
            return Err(ScheduleError::UnknownStep(step_id));
        };

        let taken = std::mem::replace(&mut self.in_flight[ring_idx], InFlightSlot::Free);
        let InFlightSlot::InFlight {
            entries,
            cancel_mask,
            ..
        } = taken
        else {
            unreachable!("matched InFlight variant above");
        };

        if sampled_tokens.len() != entries.len() {
            let expected = entries.len();
            self.in_flight[ring_idx] = InFlightSlot::InFlight {
                step_id,
                entries,
                cancel_mask,
            };
            return Err(ScheduleError::TokenCountMismatch {
                expected,
                actual: sampled_tokens.len(),
            });
        }
        if entries.iter().any(|entry| {
            entry
                .dependency_step
                .is_some_and(|dep| self.deferred_blocks.contains_key(&dep))
        }) {
            self.in_flight[ring_idx] = InFlightSlot::InFlight {
                step_id,
                entries,
                cancel_mask,
            };
            return Err(ScheduleError::InvalidRequest(
                "decode successor completed before deferred predecessor patch",
            ));
        }

        let mut outcome = StepOutcome {
            step_id,
            emitted: Vec::new(),
            finished: Vec::new(),
            cancelled: Vec::new(),
        };

        for (idx, entry) in entries.iter().enumerate() {
            let bit = 1u64 << idx;
            let is_cancelled = (cancel_mask & bit) != 0;
            let is_eos = (eos_mask & bit) != 0;

            if is_cancelled {
                self.cache.release_request(entry.handle);
                outcome.cancelled.push((entry.req_id, entry.handle));
                continue;
            }

            let slot_idx = entry.handle.slot.0 as usize;
            let Some(slot_rec) = self.slots.get_mut(slot_idx) else {
                self.cache.release_request(entry.handle);
                continue;
            };
            if !slot_rec.matches(entry.handle) {
                self.cache.release_request(entry.handle);
                continue;
            }

            let (finished_now, step_tokens) = {
                let req = slot_rec
                    .request
                    .as_mut()
                    .expect("slot_rec.matches checked is_some");

                let mut step_tokens = Vec::with_capacity(
                    entry.new_seq_len.saturating_sub(entry.prev_seq_len) as usize,
                );
                for pos in entry.prev_seq_len..entry.new_seq_len {
                    step_tokens.push(req.token_at(pos as usize));
                }

                let finished_now = if entry.was_prefill {
                    req.prefill_pos = entry.new_seq_len;
                    req.committed_len = entry.new_seq_len;
                    if req.prefill_pos < req.prefill_target_len {
                        false
                    } else if req.generated_tokens.len() as u32 >= req.max_new_tokens {
                        req.fsm.transition(FsmEvent::Finish)?;
                        true
                    } else {
                        let tok = sampled_tokens[idx];
                        req.generated_tokens.push(tok);
                        let done =
                            is_eos || (req.generated_tokens.len() as u32 >= req.max_new_tokens);
                        if done {
                            req.fsm.transition(FsmEvent::Finish)?;
                        } else {
                            req.fsm.transition(FsmEvent::StartDecode)?;
                        }
                        outcome.emitted.push(TokenEmission {
                            req_id: req.req_id,
                            handle: entry.handle,
                            token_id: tok,
                            finished: done,
                        });
                        done
                    }
                } else {
                    let tok = sampled_tokens[idx];
                    req.generated_tokens.push(tok);
                    req.committed_len = entry.new_seq_len;
                    let done = is_eos || (req.generated_tokens.len() as u32 >= req.max_new_tokens);
                    if done {
                        req.fsm.transition(FsmEvent::Finish)?;
                    }
                    outcome.emitted.push(TokenEmission {
                        req_id: req.req_id,
                        handle: entry.handle,
                        token_id: tok,
                        finished: done,
                    });
                    done
                };
                (finished_now, step_tokens)
            };

            self.cache
                .commit_step(entry.handle, entry.new_seq_len, &step_tokens);

            if finished_now {
                let req = slot_rec.request.take().expect("finished request present");
                slot_rec.gen = slot_rec.gen.next();
                self.cache.release_request(entry.handle);
                outcome.finished.push((req.req_id, entry.handle));
            }
        }

        Ok(outcome)
    }

    /// Completes a width-aware `Decode` step where each request reports a block of
    /// generated tokens plus an engine stop flag.
    ///
    /// Validates every completion before mutating request or cache state so a rejected
    /// completion can be retried with corrected input.
    pub fn complete_decode_step_blocks(
        &mut self,
        step_id: u64,
        completions: &[DecodeCompletion],
    ) -> Result<StepOutcome, ScheduleError> {
        let Some(ring_idx) = self.in_flight.iter().position(|slot| match slot {
            InFlightSlot::Free => false,
            InFlightSlot::InFlight { step_id: id, .. } => *id == step_id,
        }) else {
            return Err(ScheduleError::UnknownStep(step_id));
        };

        let taken = std::mem::replace(&mut self.in_flight[ring_idx], InFlightSlot::Free);
        let InFlightSlot::InFlight {
            entries,
            cancel_mask,
            ..
        } = taken
        else {
            unreachable!("matched InFlight variant above");
        };

        let validation = if entries.iter().any(|entry| entry.was_prefill) {
            Err(ScheduleError::InvalidRequest(
                "complete_decode_step_blocks requires a Decode step",
            ))
        } else if entries.iter().any(|entry| {
            entry
                .dependency_step
                .is_some_and(|dep| self.deferred_blocks.contains_key(&dep))
        }) {
            Err(ScheduleError::InvalidRequest(
                "decode successor completed before deferred predecessor patch",
            ))
        } else if completions.len() != entries.len() {
            Err(ScheduleError::TokenCountMismatch {
                expected: entries.len(),
                actual: completions.len(),
            })
        } else if completions
            .iter()
            .zip(&entries)
            .any(|(c, e)| c.tokens.is_empty() || c.tokens.len() as u32 > e.max_commit_tokens)
        {
            Err(ScheduleError::InvalidRequest(
                "decode completion token count out of range",
            ))
        } else {
            Ok(())
        };
        if let Err(err) = validation {
            self.in_flight[ring_idx] = InFlightSlot::InFlight {
                step_id,
                entries,
                cancel_mask,
            };
            return Err(err);
        }

        let mut outcome = StepOutcome {
            step_id,
            emitted: Vec::new(),
            finished: Vec::new(),
            cancelled: Vec::new(),
        };

        for (idx, entry) in entries.iter().enumerate() {
            let bit = 1u64 << idx;
            let is_cancelled = (cancel_mask & bit) != 0;

            if is_cancelled {
                self.cache.release_request(entry.handle);
                outcome.cancelled.push((entry.req_id, entry.handle));
                continue;
            }

            let slot_idx = entry.handle.slot.0 as usize;
            let Some(slot_rec) = self.slots.get_mut(slot_idx) else {
                self.cache.release_request(entry.handle);
                continue;
            };
            if !slot_rec.matches(entry.handle) {
                self.cache.release_request(entry.handle);
                continue;
            }

            let completion = &completions[idx];
            let (finished_now, committed_len, kv_tokens) = {
                let req = slot_rec
                    .request
                    .as_mut()
                    .expect("slot_rec.matches checked is_some");

                let old_anchor = req.last_token();
                let remaining = req
                    .max_new_tokens
                    .saturating_sub(req.generated_tokens.len() as u32);
                let mut tokens = completion.tokens.clone();
                let truncated = tokens.len() as u32 > remaining;
                tokens.truncate(remaining as usize);
                let finished_now = completion.stop
                    || truncated
                    || (req.generated_tokens.len() as u32 + tokens.len() as u32)
                        >= req.max_new_tokens;

                let committed_len = entry.prev_seq_len + tokens.len() as u32;
                req.committed_len = committed_len;
                let mut kv_tokens = Vec::with_capacity(tokens.len());
                if !tokens.is_empty() {
                    kv_tokens.push(old_anchor);
                    kv_tokens.extend_from_slice(&tokens[..tokens.len() - 1]);
                }

                let last_idx = tokens.len().saturating_sub(1);
                for (tok_idx, &tok) in tokens.iter().enumerate() {
                    req.generated_tokens.push(tok);
                    outcome.emitted.push(TokenEmission {
                        req_id: req.req_id,
                        handle: entry.handle,
                        token_id: tok,
                        finished: finished_now && tok_idx == last_idx,
                    });
                }

                if finished_now {
                    req.fsm.transition(FsmEvent::Finish)?;
                }
                (finished_now, committed_len, kv_tokens)
            };

            if !kv_tokens.is_empty() {
                self.cache
                    .commit_step(entry.handle, committed_len, &kv_tokens);
            }

            if finished_now {
                let req = slot_rec.request.take().expect("finished request present");
                slot_rec.gen = slot_rec.gen.next();

                // Cancel any speculative in-flight successor for this handle, as in
                // `patch_deferred_decode_blocks`, so it drops its extra tokens and releases pages.
                let mut marked_in_flight = false;
                for ring_slot in &mut self.in_flight {
                    if let InFlightSlot::InFlight {
                        entries: inf_entries,
                        cancel_mask,
                        ..
                    } = ring_slot
                    {
                        for (inf_idx, inf_entry) in inf_entries.iter().enumerate() {
                            if inf_entry.handle == entry.handle {
                                *cancel_mask |= 1u64 << inf_idx;
                                marked_in_flight = true;
                            }
                        }
                    }
                }
                if !marked_in_flight {
                    self.cache.release_request(entry.handle);
                }
                outcome.finished.push((req.req_id, entry.handle));
            } else if !self.handle_has_in_flight_entry(entry.handle) {
                self.cache.trim_uncommitted(entry.handle, committed_len);
            }
        }

        Ok(outcome)
    }

    /// Defers block materialization for a width-aware Decode step so step N+1 can be
    /// scheduled while the GPU computes step N.
    ///
    /// Records the actual committed length before N without touching generated tokens,
    /// committed length, or the prefix cache; sets provisional progress for the successor.
    pub fn complete_decode_deferred_blocks(
        &mut self,
        step_id: u64,
    ) -> Result<Vec<(ReqId, SlotHandle)>, ScheduleError> {
        let Some(ring_idx) = self.in_flight.iter().position(|slot| match slot {
            InFlightSlot::Free => false,
            InFlightSlot::InFlight { step_id: id, .. } => *id == step_id,
        }) else {
            return Err(ScheduleError::UnknownStep(step_id));
        };

        let taken = std::mem::replace(&mut self.in_flight[ring_idx], InFlightSlot::Free);
        let InFlightSlot::InFlight {
            entries,
            cancel_mask,
            ..
        } = taken
        else {
            unreachable!("matched InFlight variant above");
        };

        if entries.iter().any(|e| e.was_prefill) {
            self.in_flight[ring_idx] = InFlightSlot::InFlight {
                step_id,
                entries,
                cancel_mask,
            };
            return Err(ScheduleError::InvalidRequest(
                "complete_decode_deferred_blocks requires a Decode step",
            ));
        }

        let mut depth_violation = false;
        for (idx, entry) in entries.iter().enumerate() {
            if (cancel_mask & (1u64 << idx)) != 0 {
                continue;
            }
            let Some(slot_rec) = self.slots.get(entry.handle.slot.0 as usize) else {
                continue;
            };
            if !slot_rec.matches(entry.handle) {
                continue;
            }
            if let Some(req) = slot_rec.request.as_ref() {
                if req.provisional_len.is_some()
                    || req.deferred_step.is_some()
                    || self.handle_has_deferred_entry(entry.handle)
                {
                    depth_violation = true;
                    break;
                }
            }
        }
        if depth_violation {
            self.in_flight[ring_idx] = InFlightSlot::InFlight {
                step_id,
                entries,
                cancel_mask,
            };
            return Err(ScheduleError::InvalidRequest(
                "deferred decode chain depth greater than one",
            ));
        }

        let mut deferred = Vec::with_capacity(entries.len());
        let mut active_out = Vec::with_capacity(entries.len());
        for (idx, entry) in entries.iter().enumerate() {
            let is_cancelled = (cancel_mask & (1u64 << idx)) != 0;
            let live = if is_cancelled {
                None
            } else {
                self.slots
                    .get_mut(entry.handle.slot.0 as usize)
                    .filter(|s| s.matches(entry.handle))
                    .and_then(|s| s.request.as_mut())
            };

            let Some(req) = live else {
                self.cache.release_request(entry.handle);
                deferred.push(DeferredBlockEntry {
                    handle: entry.handle,
                    req_id: entry.req_id,
                    base_seq_len: 0,
                    window: entry.q_len,
                    pre_cancelled: true,
                });
                continue;
            };

            let base_seq_len = req.committed_len;
            let window = entry.q_len;
            req.provisional_len =
                Some(base_seq_len.saturating_add(self.config.decode_verify_width));
            req.deferred_step = Some(step_id);
            deferred.push(DeferredBlockEntry {
                handle: entry.handle,
                req_id: entry.req_id,
                base_seq_len,
                window,
                pre_cancelled: false,
            });
            active_out.push((entry.req_id, entry.handle));
        }

        self.deferred_blocks.insert(step_id, deferred);
        Ok(active_out)
    }

    /// Patches real GPU results for a deferred block decode step, rebasing any in-flight
    /// successor and releasing uncommitted pages when no successor exists.
    pub fn patch_deferred_decode_blocks(
        &mut self,
        step_id: u64,
        completions: &[DecodeCompletion],
    ) -> Result<StepOutcome, ScheduleError> {
        if self.deferred_blocks.keys().any(|&pending| pending < step_id) {
            return Err(ScheduleError::InvalidRequest(
                "out-of-order deferred decode block patch",
            ));
        }
        let Some(entries) = self.deferred_blocks.remove(&step_id) else {
            return Err(ScheduleError::UnknownStep(step_id));
        };

        let validation = if completions.len() != entries.len() {
            Err(ScheduleError::TokenCountMismatch {
                expected: entries.len(),
                actual: completions.len(),
            })
        } else if completions
            .iter()
            .zip(&entries)
            .any(|(c, e)| c.tokens.is_empty() || c.tokens.len() as u32 > e.window)
        {
            Err(ScheduleError::InvalidRequest(
                "deferred decode block completion token count out of range",
            ))
        } else {
            Ok(())
        };
        if let Err(err) = validation {
            self.deferred_blocks.insert(step_id, entries);
            return Err(err);
        }

        // Validate successor rebase bounds before mutating any request or cache state.
        let width = self.config.decode_verify_width;
        let mut rebase_violation = false;
        for (idx, entry) in entries.iter().enumerate() {
            if entry.pre_cancelled {
                continue;
            }
            let Some(req) = self
                .slots
                .get(entry.handle.slot.0 as usize)
                .filter(|s| s.matches(entry.handle))
                .and_then(|s| s.request.as_ref())
            else {
                continue;
            };
            let completion = &completions[idx];
            let remaining = req
                .max_new_tokens
                .saturating_sub(req.generated_tokens.len() as u32);
            let len = (completion.tokens.len() as u32).min(remaining);
            let finished = completion.stop
                || (completion.tokens.len() as u32 > remaining)
                || (req.generated_tokens.len() as u32 + len >= req.max_new_tokens);
            if finished {
                continue;
            }
            let committed_len = entry.base_seq_len.saturating_add(len);
            for ring_slot in &self.in_flight {
                if let InFlightSlot::InFlight { entries: inf, .. } = ring_slot {
                    if inf.iter().any(|inf_entry| {
                        inf_entry.handle == entry.handle
                            && inf_entry.dependency_step == Some(step_id)
                            && committed_len.saturating_add(width) > inf_entry.new_seq_len
                    }) {
                        rebase_violation = true;
                        break;
                    }
                }
            }
            if rebase_violation {
                break;
            }
        }
        if rebase_violation {
            self.deferred_blocks.insert(step_id, entries);
            return Err(ScheduleError::InvalidRequest(
                "deferred successor rebase exceeds plan upper bound",
            ));
        }

        let mut outcome = StepOutcome {
            step_id,
            emitted: Vec::new(),
            finished: Vec::new(),
            cancelled: Vec::new(),
        };

        for (idx, entry) in entries.into_iter().enumerate() {
            if entry.pre_cancelled {
                outcome.cancelled.push((entry.req_id, entry.handle));
                continue;
            }
            let slot_idx = entry.handle.slot.0 as usize;
            let matches_live = self
                .slots
                .get(slot_idx)
                .is_some_and(|s| s.matches(entry.handle));
            if !matches_live {
                outcome.cancelled.push((entry.req_id, entry.handle));
                continue;
            }

            let completion = &completions[idx];
            let (finished_now, committed_len, kv_tokens) = {
                let req = self.slots[slot_idx]
                    .request
                    .as_mut()
                    .expect("matches_live checked is_some");
                let old_anchor = req.last_token();
                let remaining = req
                    .max_new_tokens
                    .saturating_sub(req.generated_tokens.len() as u32);
                let mut tokens = completion.tokens.clone();
                let truncated = tokens.len() as u32 > remaining;
                tokens.truncate(remaining as usize);
                let finished_now = completion.stop
                    || truncated
                    || (req.generated_tokens.len() as u32 + tokens.len() as u32)
                        >= req.max_new_tokens;

                let committed_len = entry.base_seq_len + tokens.len() as u32;
                req.committed_len = committed_len;
                let mut kv_tokens = Vec::with_capacity(tokens.len());
                if !tokens.is_empty() {
                    kv_tokens.push(old_anchor);
                    kv_tokens.extend_from_slice(&tokens[..tokens.len() - 1]);
                }

                let last_idx = tokens.len().saturating_sub(1);
                for (tok_idx, &tok) in tokens.iter().enumerate() {
                    req.generated_tokens.push(tok);
                    outcome.emitted.push(TokenEmission {
                        req_id: req.req_id,
                        handle: entry.handle,
                        token_id: tok,
                        finished: finished_now && tok_idx == last_idx,
                    });
                }

                if finished_now {
                    req.fsm.transition(FsmEvent::Finish)?;
                } else {
                    req.provisional_len = None;
                    req.deferred_step = None;
                }
                (finished_now, committed_len, kv_tokens)
            };

            if !kv_tokens.is_empty() {
                self.cache
                    .commit_step(entry.handle, committed_len, &kv_tokens);
            }

            if finished_now {
                let slot_rec = &mut self.slots[slot_idx];
                let req = slot_rec.request.take().expect("finished request present");
                slot_rec.gen = slot_rec.gen.next();
                let mut marked_in_flight = false;
                for ring_slot in &mut self.in_flight {
                    if let InFlightSlot::InFlight {
                        entries: inf_entries,
                        cancel_mask,
                        ..
                    } = ring_slot
                    {
                        for (inf_idx, inf_entry) in inf_entries.iter().enumerate() {
                            if inf_entry.handle == entry.handle {
                                *cancel_mask |= 1u64 << inf_idx;
                                marked_in_flight = true;
                            }
                        }
                    }
                }
                if !marked_in_flight {
                    self.cache.release_request(entry.handle);
                }
                outcome.finished.push((req.req_id, entry.handle));
            } else {
                let mut has_successor = false;
                for ring_slot in &mut self.in_flight {
                    if let InFlightSlot::InFlight {
                        entries: inf_entries,
                        ..
                    } = ring_slot
                    {
                        for inf_entry in inf_entries.iter_mut() {
                            if inf_entry.handle == entry.handle
                                && inf_entry.dependency_step == Some(step_id)
                            {
                                inf_entry.prev_seq_len = committed_len;
                                inf_entry.new_seq_len = committed_len + width;
                                has_successor = true;
                            }
                        }
                    }
                }
                if !has_successor {
                    self.cache.trim_uncommitted(entry.handle, committed_len);
                }
            }
        }

        Ok(outcome)
    }

    /// Defers token materialization for an in-flight `Decode` step so step `N+1`
    /// can be scheduled immediately while the GPU computes step `N`.
    ///
    /// Frees the ring slot and pushes a temporary placeholder in `generated_tokens`
    /// without publishing into the prefix cache until [`Self::patch_deferred_decode`].
    pub fn complete_decode_deferred(
        &mut self,
        step_id: u64,
    ) -> Result<Vec<(ReqId, SlotHandle)>, ScheduleError> {
        let Some(ring_idx) = self.in_flight.iter().position(|slot| match slot {
            InFlightSlot::Free => false,
            InFlightSlot::InFlight { step_id: id, .. } => *id == step_id,
        }) else {
            return Err(ScheduleError::UnknownStep(step_id));
        };

        let taken = std::mem::replace(&mut self.in_flight[ring_idx], InFlightSlot::Free);
        let InFlightSlot::InFlight {
            entries,
            cancel_mask,
            ..
        } = taken
        else {
            unreachable!("matched InFlight variant above");
        };

        if entries.iter().any(|e| e.was_prefill) {
            self.in_flight[ring_idx] = InFlightSlot::InFlight {
                step_id,
                entries,
                cancel_mask,
            };
            return Err(ScheduleError::InvalidRequest(
                "complete_decode_deferred requires a Decode step",
            ));
        }

        let mut deferred = Vec::with_capacity(entries.len());
        let mut active_out = Vec::with_capacity(entries.len());

        for (idx, entry) in entries.iter().enumerate() {
            let bit = 1u64 << idx;
            let is_cancelled = (cancel_mask & bit) != 0;
            if is_cancelled {
                self.cache.release_request(entry.handle);
                deferred.push(DeferredDecodeEntry {
                    handle: entry.handle,
                    req_id: entry.req_id,
                    new_seq_len: entry.new_seq_len,
                    gen_idx: 0,
                    pre_cancelled: true,
                });
                continue;
            }

            let slot_idx = entry.handle.slot.0 as usize;
            let Some(slot_rec) = self.slots.get_mut(slot_idx) else {
                self.cache.release_request(entry.handle);
                deferred.push(DeferredDecodeEntry {
                    handle: entry.handle,
                    req_id: entry.req_id,
                    new_seq_len: entry.new_seq_len,
                    gen_idx: 0,
                    pre_cancelled: true,
                });
                continue;
            };
            if !slot_rec.matches(entry.handle) {
                self.cache.release_request(entry.handle);
                deferred.push(DeferredDecodeEntry {
                    handle: entry.handle,
                    req_id: entry.req_id,
                    new_seq_len: entry.new_seq_len,
                    gen_idx: 0,
                    pre_cancelled: true,
                });
                continue;
            }

            let req = slot_rec
                .request
                .as_mut()
                .expect("slot_rec.matches checked is_some");
            let gen_idx = req.generated_tokens.len();
            req.generated_tokens.push(0);
            req.committed_len = entry.new_seq_len;
            deferred.push(DeferredDecodeEntry {
                handle: entry.handle,
                req_id: entry.req_id,
                new_seq_len: entry.new_seq_len,
                gen_idx,
                pre_cancelled: false,
            });
            active_out.push((entry.req_id, entry.handle));
        }

        self.deferred_decodes.insert(step_id, deferred);
        Ok(active_out)
    }

    /// Patches real GPU-sampled tokens into a previously deferred decode step,
    /// committing them to the prefix cache and safely handling mid-pipeline EOS/finish.
    pub fn patch_deferred_decode(
        &mut self,
        step_id: u64,
        sampled_tokens: &[u32],
        eos_mask: u64,
    ) -> Result<StepOutcome, ScheduleError> {
        let Some(entries) = self.deferred_decodes.remove(&step_id) else {
            return Err(ScheduleError::UnknownStep(step_id));
        };
        if sampled_tokens.len() != entries.len() {
            let expected = entries.len();
            self.deferred_decodes.insert(step_id, entries);
            return Err(ScheduleError::TokenCountMismatch {
                expected,
                actual: sampled_tokens.len(),
            });
        }

        let mut outcome = StepOutcome {
            step_id,
            emitted: Vec::new(),
            finished: Vec::new(),
            cancelled: Vec::new(),
        };

        for (idx, entry) in entries.into_iter().enumerate() {
            if entry.pre_cancelled {
                outcome.cancelled.push((entry.req_id, entry.handle));
                continue;
            }

            let slot_idx = entry.handle.slot.0 as usize;
            let matches_live = self
                .slots
                .get(slot_idx)
                .is_some_and(|s| s.matches(entry.handle));
            if !matches_live {
                outcome.cancelled.push((entry.req_id, entry.handle));
                continue;
            }

            let tok = sampled_tokens[idx];
            let is_eos = ((eos_mask >> idx) & 1) != 0;

            let (finished_now, kv_tok) = {
                let req = self.slots[slot_idx]
                    .request
                    .as_mut()
                    .expect("matches_live checked");
                if entry.gen_idx < req.generated_tokens.len() {
                    req.generated_tokens[entry.gen_idx] = tok;
                }
                let kv_tok = req.token_at(entry.new_seq_len.saturating_sub(1) as usize);
                let done = is_eos || ((entry.gen_idx + 1) as u32 >= req.max_new_tokens);
                if done {
                    req.fsm.transition(FsmEvent::Finish)?;
                }
                outcome.emitted.push(TokenEmission {
                    req_id: req.req_id,
                    handle: entry.handle,
                    token_id: tok,
                    finished: done,
                });
                (done, kv_tok)
            };

            self.cache
                .commit_step(entry.handle, entry.new_seq_len, &[kv_tok]);

            if finished_now {
                let slot_rec = &mut self.slots[slot_idx];
                let req = slot_rec.request.take().expect("finished request present");
                slot_rec.gen = slot_rec.gen.next();

                // If step N+1 was already scheduled speculatively for this handle, cancel
                // its in-flight slot so it drops the extra token and releases pages later.
                let mut marked_in_flight = false;
                for ring_slot in &mut self.in_flight {
                    if let InFlightSlot::InFlight {
                        entries: inf_entries,
                        cancel_mask,
                        ..
                    } = ring_slot
                    {
                        for (inf_idx, inf_entry) in inf_entries.iter().enumerate() {
                            if inf_entry.handle == entry.handle {
                                *cancel_mask |= 1u64 << inf_idx;
                                marked_in_flight = true;
                            }
                        }
                    }
                }
                if !marked_in_flight {
                    self.cache.release_request(entry.handle);
                }
                outcome.finished.push((req.req_id, entry.handle));
            }
        }

        Ok(outcome)
    }

    fn next_free_ring_slot(&self) -> Option<usize> {
        (0..PLAN_RING_SLOTS)
            .map(|offset| (self.next_ring_slot + offset) % PLAN_RING_SLOTS)
            .find(|&idx| matches!(self.in_flight[idx], InFlightSlot::Free))
    }

    fn is_handle_in_flight(&self, handle: SlotHandle) -> bool {
        self.in_flight.iter().any(|slot| match slot {
            InFlightSlot::Free => false,
            InFlightSlot::InFlight { entries, .. } => entries.iter().any(|e| e.handle == handle),
        })
    }

    fn handle_has_deferred_entry(&self, handle: SlotHandle) -> bool {
        self.deferred_blocks
            .values()
            .any(|entries| entries.iter().any(|e| e.handle == handle))
    }

    fn handle_has_in_flight_entry(&self, handle: SlotHandle) -> bool {
        self.is_handle_in_flight(handle)
    }

    fn collect_candidates(&self) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let mut prefilling = Vec::new();
        let mut queued = Vec::new();
        let mut decoding = Vec::new();
        let deferred_pending = !self.deferred_blocks.is_empty();

        for (idx, slot) in self.slots.iter().enumerate() {
            let Some(req) = slot.request.as_ref() else {
                continue;
            };
            if deferred_pending
                && (req.fsm.state() != RequestState::Decoding || req.deferred_step.is_none())
            {
                continue;
            }
            let handle = SlotHandle::new(SlotId(idx as u32), slot.gen);
            if self.is_handle_in_flight(handle) {
                continue;
            }
            match req.fsm.state() {
                RequestState::Prefilling => prefilling.push((idx, req.priority, req.submit_seq)),
                RequestState::Queued => queued.push((idx, req.priority, req.submit_seq)),
                RequestState::Decoding => decoding.push((idx, req.priority, req.submit_seq)),
                _ => {}
            }
        }

        prefilling.sort_by_key(|&(idx, prio, seq)| (Reverse(prio), seq, idx));
        queued.sort_by_key(|&(idx, prio, seq)| (Reverse(prio), seq, idx));
        decoding.sort_by_key(|&(idx, prio, seq)| (Reverse(prio), seq, idx));

        (
            prefilling.into_iter().map(|(i, _, _)| i).collect(),
            queued.into_iter().map(|(i, _, _)| i).collect(),
            decoding.into_iter().map(|(i, _, _)| i).collect(),
        )
    }

    fn try_schedule_prefill(
        &mut self,
        ring_slot: usize,
        epoch: u64,
        prefilling: &[usize],
        queued: &[usize],
        decoding: &[usize],
        ring_writer: &mut dyn PlanTarget,
    ) -> Result<Option<ScheduledStep>, ScheduleError> {
        let mode = if decoding.is_empty() {
            StepMode::Prefill
        } else {
            StepMode::Mixed
        };
        let max_reqs = (self.config.layout.max_batch as usize).min(MAX_STEP_BATCH) - decoding.len();
        let decode_token_cap = self
            .config
            .layout
            .max_tokens
            .saturating_sub(decoding.len() as u32);
        let token_cap = self.config.max_prefill_tokens.min(decode_token_cap);

        let mut candidates: Vec<(usize, bool, u32)> = Vec::new();
        let mut all_tokens_buf = Vec::new();
        let mut projected_tokens: u32 = 0;

        for &idx in prefilling {
            if candidates.len() >= max_reqs || projected_tokens >= token_cap {
                break;
            }
            let req = self.slots[idx]
                .request
                .as_ref()
                .expect("prefilling present");
            let rem = req.prefill_target_len.saturating_sub(req.prefill_pos);
            if rem == 0 {
                continue;
            }
            projected_tokens = projected_tokens.saturating_add(rem);
            candidates.push((idx, false, 0));
        }
        for &idx in queued {
            if candidates.len() >= max_reqs || projected_tokens >= token_cap {
                break;
            }
            let req = self.slots[idx].request.as_ref().expect("queued present");
            req.copy_all_tokens_into(&mut all_tokens_buf);
            let max_resume = req.prefill_target_len.saturating_sub(1);
            let restore = self.cache.match_prefix_bounded(
                &all_tokens_buf,
                self.config.recompute_cost_per_token,
                max_resume,
            );
            let resume_pos = restore.resume_position.min(max_resume);
            let rem = req.prefill_target_len.saturating_sub(resume_pos);
            projected_tokens = projected_tokens.saturating_add(rem);
            candidates.push((idx, true, resume_pos));
        }

        while !candidates.is_empty() {
            let mut draft = StepPlan::<DraftPlan>::new(ring_slot, self.next_step_id, epoch, mode);
            self.push_decode_entries(&mut draft, decoding, 1);
            let mut remaining_tokens = token_cap;

            for &(idx, is_new, resume_pos) in &candidates {
                if remaining_tokens == 0 {
                    break;
                }
                let slot_rec = &self.slots[idx];
                let req = slot_rec.request.as_ref().expect("candidate present");
                let handle = SlotHandle::new(SlotId(idx as u32), slot_rec.gen);
                let prev_seq_len = if is_new { resume_pos } else { req.prefill_pos };
                let remaining_prompt = req.prefill_target_len.saturating_sub(prev_seq_len);
                let q_len = remaining_prompt.min(remaining_tokens);
                if q_len == 0 {
                    continue;
                }
                let new_seq_len = prev_seq_len + q_len;
                let mut chunk_tokens = Vec::with_capacity(q_len as usize);
                for pos in prev_seq_len..new_seq_len {
                    chunk_tokens.push(req.token_at(pos as usize));
                }
                let bind_arg = if is_new {
                    req.copy_all_tokens_into(&mut all_tokens_buf);
                    Some((all_tokens_buf.clone(), resume_pos))
                } else {
                    None
                };

                draft.push_entry(
                    SlotEntry {
                        handle,
                        req_id: req.req_id,
                        was_prefill: true,
                        q_len,
                        max_commit_tokens: q_len,
                        prev_seq_len,
                        new_seq_len,
                        dependency_step: None,
                    },
                    &chunk_tokens,
                    is_new,
                    bind_arg,
                );
                remaining_tokens -= q_len;
            }

            if draft.entries.len() == decoding.len() {
                return Ok(None);
            }

            let checked = draft.check(&self.config, &self.slots, &self.in_flight)?;
            match checked.reserve(&mut self.cache, &self.config) {
                Ok(reserved) => {
                    let (scheduled, entries, newly_admitted) = reserved.emit(
                        &mut self.cache,
                        ring_writer,
                        &self.config.layout,
                        self.config.runtime_generation,
                    )?;
                    for handle in newly_admitted {
                        let req = self.slots[handle.slot.0 as usize]
                            .request
                            .as_mut()
                            .expect("admitted request exists");
                        req.fsm.transition(FsmEvent::Admit)?;
                        req.fsm.transition(FsmEvent::StartPrefill)?;
                    }
                    self.commit_in_flight(ring_slot, scheduled.header.step_id, entries, mode);
                    return Ok(Some(scheduled));
                }
                Err(ScheduleError::Cache(CacheError::OutOfMemory { .. })) => {
                    // ponytail: shrink the prefill portion before falling back to pure steps.
                    if mode == StepMode::Mixed {
                        candidates.pop();
                        continue;
                    }
                    // 1. Drop trailing Queued (unadmitted) candidate first.
                    if candidates.last().is_some_and(|&(_, is_new, _)| is_new) {
                        candidates.pop();
                        continue;
                    }
                    // 2. Shrink packed Prefilling batch so the highest-priority request can retry.
                    if candidates.len() > 1 {
                        candidates.pop();
                        continue;
                    }
                    // 3. Remaining Prefilling request still OOMs: preempt a non-in-flight victim
                    //    (Decoding first, then another Prefilling peer) to break multi-Prefill deadlock.
                    if !self.deferred_blocks.is_empty() {
                        return Ok(None);
                    }
                    if let Some(victim) = self.find_preemptable_victim_excluding(&candidates) {
                        self.preempt(victim)?;
                        continue;
                    }
                    return Ok(None);
                }
                Err(other) => return Err(other),
            }
        }

        Ok(None)
    }

    fn try_schedule_decode(
        &mut self,
        ring_slot: usize,
        epoch: u64,
        decoding: &[usize],
        ring_writer: &mut dyn PlanTarget,
    ) -> Result<Option<ScheduledStep>, ScheduleError> {
        let max_reqs = (self.config.layout.max_batch as usize)
            .min(MAX_STEP_BATCH)
            .min(self.config.layout.max_tokens as usize);
        if max_reqs == 0 {
            return Ok(None);
        }

        let mut active: Vec<usize> = decoding.iter().copied().take(max_reqs).collect();

        while !active.is_empty() {
            let mut draft =
                StepPlan::<DraftPlan>::new(ring_slot, self.next_step_id, epoch, StepMode::Decode);
            self.push_decode_entries(&mut draft, &active, self.config.decode_verify_width);

            let checked = draft.check(&self.config, &self.slots, &self.in_flight)?;
            match checked.reserve(&mut self.cache, &self.config) {
                Ok(reserved) => {
                    let (scheduled, entries, _) = reserved.emit(
                        &mut self.cache,
                        ring_writer,
                        &self.config.layout,
                        self.config.runtime_generation,
                    )?;
                    self.commit_in_flight(
                        ring_slot,
                        scheduled.header.step_id,
                        entries,
                        StepMode::Decode,
                    );
                    return Ok(Some(scheduled));
                }
                Err(ScheduleError::Cache(CacheError::OutOfMemory { .. })) => {
                    if !self.deferred_blocks.is_empty() {
                        return Ok(None);
                    }
                    // If another paused Prefilling request holds pages, preempt it first;
                    // otherwise if >1 Decoding requests are contending, preempt the lowest-priority victim.
                    if let Some(prefill_victim) = self.find_preemptable_prefill_victim() {
                        self.preempt(prefill_victim)?;
                        continue;
                    }
                    if active.len() > 1 {
                        let victim_idx = active.pop().expect("len > 1");
                        let victim_handle =
                            SlotHandle::new(SlotId(victim_idx as u32), self.slots[victim_idx].gen);
                        self.preempt(victim_handle)?;
                        continue;
                    }
                    return Ok(None);
                }
                Err(other) => return Err(other),
            }
        }

        Ok(None)
    }

    fn push_decode_entries(&self, draft: &mut StepPlan<DraftPlan>, decoding: &[usize], width: u32) {
        for &idx in decoding {
            let slot_rec = &self.slots[idx];
            let req = slot_rec.request.as_ref().expect("decoding present");
            let handle = SlotHandle::new(SlotId(idx as u32), slot_rec.gen);
            let prev_seq_len = req.provisional_len.unwrap_or(req.committed_len);
            let new_seq_len = prev_seq_len + width;
            let mut tokens = vec![0u32; width as usize];
            if req.provisional_len.is_none() {
                tokens[0] = req.last_token();
            }
            draft.push_entry(
                SlotEntry {
                    handle,
                    req_id: req.req_id,
                    was_prefill: false,
                    q_len: width,
                    max_commit_tokens: width,
                    prev_seq_len,
                    new_seq_len,
                    dependency_step: req.deferred_step,
                },
                &tokens,
                false,
                None,
            );
        }
    }

    fn find_preemptable_victim_excluding(&self, keep: &[(usize, bool, u32)]) -> Option<SlotHandle> {
        let pick = |target_state: RequestState| {
            self.slots
                .iter()
                .enumerate()
                .filter_map(|(idx, slot)| {
                    if keep.iter().any(|&(k_idx, _, _)| k_idx == idx) {
                        return None;
                    }
                    let req = slot.request.as_ref()?;
                    let handle = SlotHandle::new(SlotId(idx as u32), slot.gen);
                    if req.fsm.state() == target_state
                        && req.provisional_len.is_none()
                        && req.deferred_step.is_none()
                        && !self.handle_has_deferred_entry(handle)
                        && !self.is_handle_in_flight(handle)
                    {
                        Some((req.priority, Reverse(req.submit_seq), handle))
                    } else {
                        None
                    }
                })
                .min_by_key(|&(prio, rev_seq, _)| (prio, rev_seq))
                .map(|(_, _, handle)| handle)
        };

        pick(RequestState::Decoding).or_else(|| pick(RequestState::Prefilling))
    }

    fn find_preemptable_prefill_victim(&self) -> Option<SlotHandle> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| {
                let req = slot.request.as_ref()?;
                let handle = SlotHandle::new(SlotId(idx as u32), slot.gen);
                if req.fsm.state() == RequestState::Prefilling
                    && req.provisional_len.is_none()
                    && req.deferred_step.is_none()
                    && !self.handle_has_deferred_entry(handle)
                    && !self.is_handle_in_flight(handle)
                {
                    Some((req.priority, Reverse(req.submit_seq), handle))
                } else {
                    None
                }
            })
            .min_by_key(|&(prio, rev_seq, _)| (prio, rev_seq))
            .map(|(_, _, handle)| handle)
    }

    fn commit_in_flight(
        &mut self,
        ring_slot: usize,
        step_id: u64,
        entries: Vec<SlotEntry>,
        mode: StepMode,
    ) {
        self.in_flight[ring_slot] = InFlightSlot::InFlight {
            step_id,
            entries,
            cancel_mask: 0,
        };
        self.next_step_id = self.next_step_id.wrapping_add(1);
        self.next_ring_slot = (ring_slot + 1) % PLAN_RING_SLOTS;
        self.last_step_mode = Some(mode);
    }
}
