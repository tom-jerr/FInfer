//! PyO3 bindings exposing `PyEngineCore` over `finfer-control` and `PinnedRingWriter`.

use finfer_control::cache::CacheManager;
use finfer_control::scheduler::{
    DecodeCompletion, PlanTarget, RequestInput, ScheduleError, Scheduler, StepOutcome,
};
use finfer_core::config::RuntimeConfig;
use finfer_core::ids::{Generation, ReqId, SlotHandle, SlotId, StateId};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::ring_writer::{validate_core_capacities, PinnedRingWriter};

type StepHeaderTuple = (usize, u64, u32, u32, u32, u32, u32);

fn to_usize(name: &str, value: i128) -> PyResult<usize> {
    usize::try_from(value).map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a non-negative integer, got {value}"
        ))
    })
}

fn flatten_decode_completions(
    tokens_flat: Vec<u32>,
    lengths: Vec<u32>,
    stop_mask: u64,
) -> PyResult<Vec<DecodeCompletion>> {
    let mut completions = Vec::with_capacity(lengths.len());
    let mut offset = 0usize;
    for (idx, len) in lengths.into_iter().enumerate() {
        let end = offset
            .checked_add(len as usize)
            .filter(|&end| end <= tokens_flat.len())
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "decode completion lengths do not match tokens_flat length {}",
                    tokens_flat.len()
                ))
            })?;
        completions.push(DecodeCompletion {
            tokens: tokens_flat[offset..end].to_vec(),
            stop: idx < 64 && ((stop_mask >> idx) & 1) != 0,
        });
        offset = end;
    }
    if offset != tokens_flat.len() {
        return Err(PyValueError::new_err(format!(
            "decode completion lengths sum {offset} does not match tokens_flat length {}",
            tokens_flat.len()
        )));
    }
    Ok(completions)
}

fn schedule_err_to_py(err: ScheduleError) -> PyErr {
    match err {
        ScheduleError::Contract(_)
        | ScheduleError::InvalidRequest(_)
        | ScheduleError::InvalidSlotHandle(_)
        | ScheduleError::UnknownStep(_)
        | ScheduleError::TokenCountMismatch { .. }
        | ScheduleError::LayoutCapacityExceeded(_) => PyValueError::new_err(err.to_string()),
        ScheduleError::Fsm(_)
        | ScheduleError::Cache(_)
        | ScheduleError::BatchFull
        | ScheduleError::RequestInFlight(_) => PyRuntimeError::new_err(err.to_string()),
    }
}

/// PyO3 wrapper owning the Rust `Scheduler<CacheManager>` and `PinnedRingWriter`.
#[pyclass]
pub struct PyEngineCore {
    scheduler: Scheduler<CacheManager>,
    ring_writer: PinnedRingWriter,
    live_gens: Vec<Option<u32>>,
    live_count: usize,
}

impl PyEngineCore {
    fn apply_cancelled_live_gens(&mut self, outcome: &StepOutcome) {
        for (_req_id, handle) in &outcome.cancelled {
            if let Some(entry) = self.live_gens.get_mut(handle.slot.0 as usize) {
                if *entry == Some(handle.gen.0) {
                    *entry = None;
                    self.live_count = self.live_count.saturating_sub(1);
                }
            }
        }
    }
}

#[pymethods]
impl PyEngineCore {
    #[new]
    fn new(
        runtime_config_json: &str,
        ring_ptr: i128,
        ring_bytes: i128,
        slot_bytes: i128,
        num_slots: i128,
    ) -> PyResult<Self> {
        let config: RuntimeConfig = serde_json::from_str(runtime_config_json)
            .map_err(|e| PyValueError::new_err(format!("invalid runtime_config_json: {e}")))?;
        config
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        validate_core_capacities(&config.layout)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        let ptr = to_usize("ring_ptr", ring_ptr)?;
        let bytes = to_usize("ring_bytes", ring_bytes)?;
        let slot_sz = to_usize("slot_bytes", slot_bytes)?;
        let slots_n = to_usize("num_slots", num_slots)?;

        let ring_writer = PinnedRingWriter::new(&config.layout, ptr, bytes, slot_sz, slots_n)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        let cache = CacheManager::try_new(config.states.clone(), config.cost_gate_enabled)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let max_batch = config.layout.max_batch as usize;
        let scheduler =
            Scheduler::try_new(config, cache).map_err(|e| PyValueError::new_err(e.to_string()))?;

        Ok(Self {
            scheduler,
            ring_writer,
            live_gens: vec![None; max_batch],
            live_count: 0,
        })
    }

    /// Submits a request and returns its ABA-protected `(slot, generation)` handle.
    #[pyo3(signature = (req_id, prompt_tokens, max_new_tokens, priority = 0))]
    fn submit_request(
        &mut self,
        req_id: u64,
        prompt_tokens: Vec<u32>,
        max_new_tokens: u32,
        priority: u8,
    ) -> PyResult<(u32, u32)> {
        let handle = self
            .scheduler
            .submit(RequestInput {
                req_id: ReqId(req_id),
                prompt_tokens,
                max_new_tokens,
                priority,
            })
            .map_err(schedule_err_to_py)?;

        let slot = handle.slot.0 as usize;
        let gen = handle.gen.0;
        if let Some(entry) = self.live_gens.get_mut(slot) {
            if entry.is_none() {
                self.live_count += 1;
            }
            *entry = Some(gen);
        }
        Ok((handle.slot.0, gen))
    }

    /// Cancels a live request identified by `(slot, generation)`.
    fn cancel_request(&mut self, slot: u32, generation: u32) -> PyResult<()> {
        let handle = SlotHandle::new(SlotId(slot), Generation(generation));
        self.scheduler.cancel(handle).map_err(schedule_err_to_py)?;

        if let Some(entry) = self.live_gens.get_mut(slot as usize) {
            if *entry == Some(generation) {
                *entry = None;
                self.live_count = self.live_count.saturating_sub(1);
            }
        }
        Ok(())
    }

    /// Schedules at most one step while releasing the GIL, writing directly to `PlanRing`.
    #[pyo3(signature = (epoch = 0, allow_mixed = false))]
    fn schedule_step(
        &mut self,
        py: Python<'_>,
        epoch: u64,
        allow_mixed: bool,
    ) -> PyResult<Option<StepHeaderTuple>> {
        let scheduled = py
            .detach(|| {
                self.scheduler
                    .schedule_step_with_mixed(epoch, &mut self.ring_writer, allow_mixed)
            })
            .map_err(schedule_err_to_py)?;

        Ok(scheduled.map(|step| {
            let h = step.header;
            (
                step.ring_slot,
                h.step_id,
                h.step_mode,
                h.num_requests,
                h.num_tokens,
                h.num_page_updates,
                h.num_state_ops,
            )
        }))
    }

    /// Schedules a step reserving up to `max_burst_steps` decode steps worth of pages.
    #[pyo3(signature = (epoch = 0, max_burst_steps = 1, allow_mixed = false))]
    fn schedule_decode_burst(
        &mut self,
        py: Python<'_>,
        epoch: u64,
        max_burst_steps: u32,
        allow_mixed: bool,
    ) -> PyResult<Option<(StepHeaderTuple, Vec<u32>)>> {
        let scheduled = py
            .detach(|| {
                self.scheduler.schedule_decode_burst_with_mixed(
                    epoch,
                    max_burst_steps,
                    allow_mixed,
                    &mut self.ring_writer,
                )
            })
            .map_err(schedule_err_to_py)?;

        Ok(scheduled.map(|(step, reserve_lens)| {
            let h = step.header;
            (
                (
                    step.ring_slot,
                    h.step_id,
                    h.step_mode,
                    h.num_requests,
                    h.num_tokens,
                    h.num_page_updates,
                    h.num_state_ops,
                ),
                reserve_lens,
            )
        }))
    }

    /// Completes an in-flight step while releasing the GIL, returning `[(req_id, token_id, finished)]`.
    fn complete_step(
        &mut self,
        py: Python<'_>,
        step_id: u64,
        sampled_tokens: Vec<u32>,
        eos_mask: u64,
    ) -> PyResult<Vec<(u64, u32, u32)>> {
        let outcome = py
            .detach(|| {
                self.scheduler
                    .complete_step(step_id, &sampled_tokens, eos_mask)
            })
            .map_err(schedule_err_to_py)?;

        for (_, handle) in outcome.finished.iter().chain(outcome.cancelled.iter()) {
            if let Some(entry) = self.live_gens.get_mut(handle.slot.0 as usize) {
                if *entry == Some(handle.gen.0) {
                    *entry = None;
                    self.live_count = self.live_count.saturating_sub(1);
                }
            }
        }

        Ok(outcome
            .emitted
            .into_iter()
            .map(|e| (e.req_id.0, e.token_id, u32::from(e.finished)))
            .collect())
    }

    /// Completes a width-aware Decode step from flattened token blocks, returning `[(req_id, token_id, finished)]`.
    #[pyo3(signature = (step_id, tokens_flat, lengths, stop_mask))]
    fn complete_decode_step_blocks(
        &mut self,
        py: Python<'_>,
        step_id: u64,
        tokens_flat: Vec<u32>,
        lengths: Vec<u32>,
        stop_mask: u64,
    ) -> PyResult<Vec<(u64, u32, u32)>> {
        let completions = flatten_decode_completions(tokens_flat, lengths, stop_mask)?;

        let outcome = py
            .detach(|| {
                self.scheduler
                    .complete_decode_step_blocks(step_id, &completions)
            })
            .map_err(schedule_err_to_py)?;

        for (_, handle) in outcome.finished.iter().chain(outcome.cancelled.iter()) {
            if let Some(entry) = self.live_gens.get_mut(handle.slot.0 as usize) {
                if *entry == Some(handle.gen.0) {
                    *entry = None;
                    self.live_count = self.live_count.saturating_sub(1);
                }
            }
        }

        Ok(outcome
            .emitted
            .into_iter()
            .map(|e| (e.req_id.0, e.token_id, u32::from(e.finished)))
            .collect())
    }

    /// Defers a Decode step's token materialization so step N+1 can be scheduled immediately.
    fn complete_decode_deferred(
        &mut self,
        py: Python<'_>,
        step_id: u64,
    ) -> PyResult<Vec<(u64, u32, u32)>> {
        let active = py
            .detach(|| self.scheduler.complete_decode_deferred(step_id))
            .map_err(schedule_err_to_py)?;
        Ok(active
            .into_iter()
            .map(|(rid, h)| (rid.0, h.slot.0, h.gen.0))
            .collect())
    }

    /// Aborts an in-flight or deferred step, returning cancelled `(req_id, slot, gen)` handles.
    fn abort_step(&mut self, py: Python<'_>, step_id: u64) -> PyResult<Vec<(u64, u32, u32)>> {
        let outcome = py
            .detach(|| self.scheduler.abort_step(step_id))
            .map_err(schedule_err_to_py)?;
        self.apply_cancelled_live_gens(&outcome);
        Ok(outcome
            .cancelled
            .into_iter()
            .map(|(rid, h)| (rid.0, h.slot.0, h.gen.0))
            .collect())
    }

    /// Discards a deferred block step, returning cancelled `(req_id, slot, gen)` handles.
    fn discard_deferred(&mut self, py: Python<'_>, step_id: u64) -> PyResult<Vec<(u64, u32, u32)>> {
        let outcome = py
            .detach(|| self.scheduler.discard_deferred(step_id))
            .map_err(schedule_err_to_py)?;
        self.apply_cancelled_live_gens(&outcome);
        Ok(outcome
            .cancelled
            .into_iter()
            .map(|(rid, h)| (rid.0, h.slot.0, h.gen.0))
            .collect())
    }

    /// Defers a width-aware Decode step's block materialization, returning active `(req_id, slot, gen)`.
    fn complete_decode_deferred_blocks(
        &mut self,
        py: Python<'_>,
        step_id: u64,
    ) -> PyResult<Vec<(u64, u32, u32)>> {
        let active = py
            .detach(|| self.scheduler.complete_decode_deferred_blocks(step_id))
            .map_err(schedule_err_to_py)?;
        Ok(active
            .into_iter()
            .map(|(rid, h)| (rid.0, h.slot.0, h.gen.0))
            .collect())
    }

    /// Patches flattened decode blocks into a deferred block step, returning `[(req_id, tok_id, finished)]`.
    #[pyo3(signature = (step_id, tokens_flat, lengths, stop_mask))]
    fn patch_deferred_decode_blocks(
        &mut self,
        py: Python<'_>,
        step_id: u64,
        tokens_flat: Vec<u32>,
        lengths: Vec<u32>,
        stop_mask: u64,
    ) -> PyResult<Vec<(u64, u32, u32)>> {
        let completions = flatten_decode_completions(tokens_flat, lengths, stop_mask)?;
        let outcome = py
            .detach(|| {
                self.scheduler
                    .patch_deferred_decode_blocks(step_id, &completions)
            })
            .map_err(schedule_err_to_py)?;

        for (_, handle) in outcome.finished.iter().chain(outcome.cancelled.iter()) {
            if let Some(entry) = self.live_gens.get_mut(handle.slot.0 as usize) {
                if *entry == Some(handle.gen.0) {
                    *entry = None;
                    self.live_count = self.live_count.saturating_sub(1);
                }
            }
        }

        Ok(outcome
            .emitted
            .into_iter()
            .map(|e| (e.req_id.0, e.token_id, u32::from(e.finished)))
            .collect())
    }

    /// Patches real sampled tokens into a deferred Decode step, returning `[(req_id, tok_id, finished)]`.
    fn patch_deferred_decode(
        &mut self,
        py: Python<'_>,
        step_id: u64,
        sampled_tokens: Vec<u32>,
        eos_mask: u64,
    ) -> PyResult<Vec<(u64, u32, u32)>> {
        let outcome = py
            .detach(|| {
                self.scheduler
                    .patch_deferred_decode(step_id, &sampled_tokens, eos_mask)
            })
            .map_err(schedule_err_to_py)?;

        for (_, handle) in outcome.finished.iter().chain(outcome.cancelled.iter()) {
            if let Some(entry) = self.live_gens.get_mut(handle.slot.0 as usize) {
                if *entry == Some(handle.gen.0) {
                    *entry = None;
                    self.live_count = self.live_count.saturating_sub(1);
                }
            }
        }

        Ok(outcome
            .emitted
            .into_iter()
            .map(|e| (e.req_id.0, e.token_id, u32::from(e.finished)))
            .collect())
    }

    #[pyo3(signature = (state_id = 0))]
    fn free_pages(&self, state_id: u16) -> Option<u32> {
        self.scheduler.cache().free_pages(StateId(state_id))
    }

    #[pyo3(signature = (state_id = 0))]
    fn available_pages(&self, state_id: u16) -> Option<u32> {
        self.scheduler.cache().available_pages(StateId(state_id))
    }

    #[pyo3(signature = (state_id = 0))]
    fn evictable_pages(&self, state_id: u16) -> Option<u32> {
        self.scheduler.cache().evictable_pages(StateId(state_id))
    }

    #[pyo3(signature = (state_id = 0))]
    fn active_pages(&self, state_id: u16) -> Option<u32> {
        self.scheduler.cache().active_pages(StateId(state_id))
    }

    #[pyo3(signature = (state_id = 0))]
    fn total_pages(&self, state_id: u16) -> Option<u32> {
        self.scheduler.cache().total_pages(StateId(state_id))
    }

    fn leaked_pages(&self) -> u32 {
        self.scheduler.cache().leaked_pages()
    }

    fn live_requests(&self) -> usize {
        self.live_count
    }

    fn evict_unused(&mut self) -> u32 {
        self.scheduler.cache_mut().evict_unused()
    }

    fn write_count(&self) -> u64 {
        self.ring_writer.write_count()
    }
}
