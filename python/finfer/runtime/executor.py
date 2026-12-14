"""Outer execution loop driving `_finfer_core.PyEngineCore` and Python GPU adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from finfer import _finfer_core
from finfer.runtime.kv_pool import KVPool
from finfer.runtime.plan_ring import PlanRing
from finfer.specs import RuntimeConfigSpec

if TYPE_CHECKING:
    from finfer.adapters.base import AttentionAdapter, KVStoreAdapterProtocol
    from finfer.adapters.sampler import SamplerAdapter


@dataclass
class GenerateOutput:
    """Output container for a single inference request."""

    req_id: int
    prompt_ids: list[int]
    token_ids: list[int] = field(default_factory=list)
    text: str = ""
    finished: bool = False
    cancelled: bool = False

    @property
    def output_ids(self) -> list[int]:
        return self.token_ids


@dataclass
class _RequestState:
    req_id: int
    slot: int
    gen: int
    prompt_ids: list[int]
    max_new_tokens: int
    seed: int
    temperature: float
    top_k: int
    top_p: float
    token_ids: list[int] = field(default_factory=list)
    finished: bool = False
    cancelled: bool = False

    def to_output(self) -> GenerateOutput:
        return GenerateOutput(
            req_id=self.req_id,
            prompt_ids=list(self.prompt_ids),
            token_ids=list(self.token_ids),
            finished=self.finished,
            cancelled=self.cancelled,
        )


class Executor:
    """Drives the continuous-batching step loop over Rust `PyEngineCore` + `PlanRing`."""

    def __init__(
        self,
        *,
        runtime_config: RuntimeConfigSpec,
        plan_ring: PlanRing,
        kv_pool: KVPool,
        model: object,
        attention: AttentionAdapter,
        kv_store: KVStoreAdapterProtocol,
        sampler: SamplerAdapter,
    ) -> None:
        self.runtime_config = runtime_config
        self.plan_ring = plan_ring  # Kept alive for the entire lifetime of PyEngineCore.
        self.kv_pool = kv_pool
        self.model = model
        self.attention = attention
        self.kv_store = kv_store
        self.sampler = sampler

        self.core = _finfer_core.PyEngineCore(
            runtime_config.to_json(),
            plan_ring.ptr,
            plan_ring.ring_bytes,
            plan_ring.slot_bytes,
            plan_ring.num_slots,
        )

        model_eos = getattr(model, "eos_token_ids", None)
        if model_eos is None:
            model_eos = (int(model.config.eos_token_id),)
        self.eos_token_ids: frozenset[int] = frozenset(int(t) for t in model_eos)

        self._max_batch = int(runtime_config.layout.max_batch)
        self._max_seq_len = int(kv_pool.max_pages_per_req * kv_pool.page_size)
        self._next_req_id = 1
        self._requests: dict[int, _RequestState] = {}
        self._active_by_slot: dict[tuple[int, int], int] = {}

        self._seed_pin = torch.zeros(self._max_batch, dtype=torch.int64, pin_memory=True)
        self._seed_gpu = torch.zeros(
            self._max_batch, dtype=torch.int64, device=kv_pool.device
        )

    def submit(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 64,
        priority: int = 0,
        seed: int = 0,
        temperature: float = 0.0,
        top_k: int = -1,
        top_p: float = 1.0,
    ) -> tuple[int, int, int]:
        """Submits a request and returns ``(req_id, slot, generation)``."""
        prompt = [int(t) for t in prompt_ids]
        if not prompt:
            raise ValueError("prompt_ids must not be empty")
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        if len(prompt) + max_new_tokens > self._max_seq_len:
            raise ValueError(
                f"prompt_len ({len(prompt)}) + max_new_tokens ({max_new_tokens}) "
                f"exceeds max_seq_len ({self._max_seq_len})"
            )

        req_id = self._next_req_id
        self._next_req_id += 1
        slot, gen = self.core.submit_request(req_id, prompt, int(max_new_tokens), int(priority))
        rec = _RequestState(
            req_id=req_id,
            slot=int(slot),
            gen=int(gen),
            prompt_ids=prompt,
            max_new_tokens=int(max_new_tokens),
            seed=int(seed),
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=float(top_p),
        )
        self._requests[req_id] = rec
        self._active_by_slot[(int(slot), int(gen))] = req_id
        return req_id, int(slot), int(gen)

    def cancel(self, slot: int, generation: int) -> None:
        """Cancels a live request identified by ``(slot, generation)``."""
        self.core.cancel_request(int(slot), int(generation))
        req_id = self._active_by_slot.pop((int(slot), int(generation)), None)
        if req_id is not None and req_id in self._requests:
            rec = self._requests[req_id]
            rec.cancelled = True
            rec.finished = True

    def _sample_batch(
        self,
        logits: torch.Tensor,
        recs: list[_RequestState],
        seq_lens: torch.Tensor,
    ) -> list[int]:
        n = len(recs)
        if n == 0:
            return []
        first_cfg = (recs[0].temperature, recs[0].top_k, recs[0].top_p)
        uniform = all((r.temperature, r.top_k, r.top_p) == first_cfg for r in recs)
        if uniform:
            for i, rec in enumerate(recs):
                self._seed_pin[i] = rec.seed
            self._seed_gpu[:n].copy_(self._seed_pin[:n], non_blocking=True)
            toks = self.sampler.sample(
                logits,
                self._seed_gpu[:n],
                seq_lens,
                temperature=first_cfg[0],
                top_k=first_cfg[1],
                top_p=first_cfg[2],
            )
            return [int(t) for t in toks.tolist()]

        out: list[int] = []
        for i, rec in enumerate(recs):
            self._seed_pin[i] = rec.seed
            self._seed_gpu[i : i + 1].copy_(self._seed_pin[i : i + 1], non_blocking=True)
            tok = self.sampler.sample(
                logits[i : i + 1],
                self._seed_gpu[i : i + 1],
                seq_lens[i : i + 1],
                temperature=rec.temperature,
                top_k=rec.top_k,
                top_p=rec.top_p,
            )
            out.append(int(tok[0].item()))
        return out

    def step(self, epoch: int = 0) -> bool:
        """Schedules, executes, samples, and completes one step. Returns ``False`` if idle."""
        hdr = self.core.schedule_step(int(epoch))
        if hdr is None:
            return False

        ring_slot, step_id, _step_mode, num_requests, _num_tokens, _npd, _nso = hdr
        plan_view = self.plan_ring.view(ring_slot, hdr)

        self.kv_store.apply_page_deltas(plan_view, self.kv_pool)
        self.attention.prepare(plan_view, self.kv_pool)

        logits = self.model.forward_step(
            plan_view, self.kv_pool, self.attention, self.kv_store
        )

        req_slots = plan_view.req_slots.tolist()
        req_gens = plan_view.req_generations.tolist()
        seq_lens_list = plan_view.seq_lens.tolist()
        recs = [
            self._requests[self._active_by_slot[(int(s), int(g))]]
            for s, g in zip(req_slots, req_gens)
        ]

        sampled_list = self._sample_batch(logits, recs, plan_view.seq_lens)
        eos_mask = 0
        for idx, (rec, seq_len) in enumerate(zip(recs, seq_lens_list)):
            prefill_target = len(rec.prompt_ids) + len(rec.token_ids)
            if plan_view.is_prefill and seq_len < prefill_target:
                sampled_list[idx] = 0
                continue
            if rec.max_new_tokens == 0:
                sampled_list[idx] = 0
                continue
            if sampled_list[idx] in self.eos_token_ids:
                eos_mask |= 1 << idx

        emitted = self.core.complete_step(step_id, sampled_list, eos_mask)
        for req_id, tok_id, fin_flag in emitted:
            rec = self._requests[int(req_id)]
            if rec.cancelled:
                continue
            rec.token_ids.append(int(tok_id))
            if fin_flag:
                rec.finished = True
                self._active_by_slot.pop((rec.slot, rec.gen), None)

        for rec, seq_len in zip(recs, seq_lens_list):
            if rec.max_new_tokens == 0 and not rec.finished and seq_len >= len(rec.prompt_ids):
                rec.finished = True
                self._active_by_slot.pop((rec.slot, rec.gen), None)

        return True

    def run_until_done(self) -> None:
        """Steps continuously until no live requests remain in `PyEngineCore`."""
        while self.core.live_requests() > 0:
            progressed = self.step()
            if not progressed:
                raise RuntimeError(
                    "Executor stalled with live requests remaining and no step scheduled"
                )

    @torch.inference_mode()
    def forward_first_logits(self, token_ids: list[int]) -> torch.Tensor:
        """Runs prefill cleanly for `token_ids` and returns final-token `[vocab_size]` logits."""
        prompt = [int(t) for t in token_ids]
        if not prompt:
            raise ValueError("token_ids must not be empty")
        if self.core.live_requests() > 0:
            raise RuntimeError("forward_first_logits requires an idle scheduler")
        if len(prompt) > self._max_seq_len:
            raise ValueError(
                f"len(token_ids)={len(prompt)} exceeds max_seq_len={self._max_seq_len}"
            )

        _req_id, slot, gen = self.submit(prompt, max_new_tokens=1)
        captured: torch.Tensor | None = None
        try:
            while True:
                hdr = self.core.schedule_step(0)
                if hdr is None:
                    raise RuntimeError("forward_first_logits failed to schedule prefill step")
                ring_slot, step_id, *_ = hdr
                plan_view = self.plan_ring.view(ring_slot, hdr)
                self.kv_store.apply_page_deltas(plan_view, self.kv_pool)
                self.attention.prepare(plan_view, self.kv_pool)
                logits = self.model.forward_step(
                    plan_view, self.kv_pool, self.attention, self.kv_store
                )
                seq_len = int(plan_view.seq_lens[0].item())
                if seq_len >= len(prompt):
                    captured = logits[0].detach().clone()
                    # Cancel in-flight before complete_step so prefix cache is not polluted.
                    self.cancel(slot, gen)
                    self.core.complete_step(step_id, [0], 0)
                    break
                self.core.complete_step(step_id, [0], 0)
        finally:
            if self.core.live_requests() > 0:
                try:
                    self.cancel(slot, gen)
                except ValueError:
                    pass
        assert captured is not None
        return captured

    def outputs(self, req_id: int | None = None) -> GenerateOutput | list[GenerateOutput]:
        """Returns `GenerateOutput` for `req_id`, or all recorded outputs if `None`."""
        if req_id is not None:
            return self._requests[int(req_id)].to_output()
        return [rec.to_output() for rec in self._requests.values()]

    def free_pages(self, state_id: int = 0) -> int:
        """Returns free + evictable pages (`available_pages`) matching radix cache accounting."""
        val = self.core.available_pages(int(state_id))
        if val is None:
            raise ValueError(f"unknown state_id={state_id}")
        return int(val)

    def active_pages(self, state_id: int = 0) -> int:
        val = self.core.active_pages(int(state_id))
        if val is None:
            raise ValueError(f"unknown state_id={state_id}")
        return int(val)

    def evictable_pages(self, state_id: int = 0) -> int:
        val = self.core.evictable_pages(int(state_id))
        if val is None:
            raise ValueError(f"unknown state_id={state_id}")
        return int(val)

    def total_pages(self, state_id: int = 0) -> int:
        val = self.core.total_pages(int(state_id))
        if val is None:
            raise ValueError(f"unknown state_id={state_id}")
        return int(val)

    def live_requests(self) -> int:
        return int(self.core.live_requests())
