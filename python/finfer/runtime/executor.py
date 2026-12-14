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
    ignore_eos: bool = False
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


_DEFAULT_DECODE_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)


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
        enable_cuda_graph: bool = True,
        cuda_graph_buckets: tuple[int, ...] | list[int] | None = None,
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

        raw_buckets = _DEFAULT_DECODE_BUCKETS if cuda_graph_buckets is None else tuple(cuda_graph_buckets)
        buckets = sorted({int(b) for b in raw_buckets if 1 <= int(b) <= self._max_batch})
        if self._max_batch not in buckets:
            buckets.append(self._max_batch)
            buckets.sort()
        self._cuda_graph_buckets: tuple[int, ...] = tuple(buckets)
        self.enable_cuda_graph = bool(enable_cuda_graph)
        self._decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._graph_input_ids: dict[int, torch.Tensor] = {}
        self._graph_logits: dict[int, torch.Tensor] = {}
        self._graph_pool = None

        if (
            self.enable_cuda_graph
            and kv_pool.device.type == "cuda"
            and bool(getattr(attention, "supports_cuda_graph", False))
            and hasattr(model, "forward_step_decode_graph")
            and bool(getattr(model, "_weights_loaded", False))
            and hasattr(kv_store, "prepare_graph_capture")
            and hasattr(attention, "prepare_graph_capture")
        ):
            self._capture_decode_graphs()

    @torch.no_grad()
    def _capture_decode_graphs(self) -> None:
        device = self.kv_pool.device
        vocab_size = int(self.model.config.vocab_size)
        dtype = self.model.dtype
        with torch.cuda.device(device):
            self._graph_pool = torch.cuda.graph_pool_handle()
            cap_stream = torch.cuda.Stream(device=device)
            cap_stream.wait_stream(torch.cuda.current_stream(device=device))
            for b in self._cuda_graph_buckets:
                inp = torch.zeros(b, dtype=torch.int64, device=device)
                out_logits = torch.zeros((b, vocab_size), dtype=dtype, device=device)
                with torch.cuda.stream(cap_stream):
                    self.kv_store.prepare_graph_capture(self.kv_pool, b)  # type: ignore[attr-defined]
                    self.attention.prepare_graph_capture(self.kv_pool, b)  # type: ignore[attr-defined]
                    for _ in range(2):
                        self.model.forward_step_decode_graph(  # type: ignore[attr-defined]
                            b, inp, out_logits, self.kv_pool, self.attention, self.kv_store
                        )
                cap_stream.synchronize()

                g = torch.cuda.CUDAGraph()
                with torch.cuda.stream(cap_stream):
                    self.kv_store.prepare_graph_capture(self.kv_pool, b)  # type: ignore[attr-defined]
                    self.attention.prepare_graph_capture(self.kv_pool, b)  # type: ignore[attr-defined]
                with torch.cuda.graph(g, pool=self._graph_pool, stream=cap_stream):
                    self.model.forward_step_decode_graph(  # type: ignore[attr-defined]
                        b, inp, out_logits, self.kv_pool, self.attention, self.kv_store
                    )
                cap_stream.synchronize()
                self._graph_input_ids[b] = inp
                self._graph_logits[b] = out_logits
                self._decode_graphs[b] = g
            torch.cuda.current_stream(device=device).wait_stream(cap_stream)
            if hasattr(self.kv_store, "_prepared_key"):
                self.kv_store._prepared_key = None

    def _pick_decode_bucket(self, batch_size: int, plan_view) -> int | None:
        if (
            not self._decode_graphs
            or not plan_view.is_decode
            or batch_size <= 0
            or int(plan_view.num_tokens) != batch_size
        ):
            return None
        chosen: int | None = None
        for b in self._cuda_graph_buckets:
            if b >= batch_size:
                chosen = b
                break
        if chosen is None or chosen not in self._decode_graphs:
            return None
        max_pages = getattr(self.attention, "_max_pages", None)
        if max_pages is not None:
            pad_slots = chosen - batch_size
            if pad_slots > 0:
                ps = self.kv_pool.page_size
                used_pages = sum((int(s) + ps - 1) // ps for s in plan_view.seq_lens.tolist())
                if used_pages + pad_slots > int(max_pages):
                    return None
        return chosen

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
        ignore_eos: bool = False,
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
            ignore_eos=bool(ignore_eos),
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
            temp, tk, tp = first_cfg
            if temp <= 0.0 or tk == 1:
                toks = self.sampler.sample(
                    logits, None, None, temperature=temp, top_k=tk, top_p=tp
                )
                return [int(t) for t in toks.tolist()]
            for i, rec in enumerate(recs):
                self._seed_pin[i] = rec.seed
            self._seed_gpu[:n].copy_(self._seed_pin[:n], non_blocking=True)
            toks = self.sampler.sample(
                logits,
                self._seed_gpu[:n],
                seq_lens,
                temperature=temp,
                top_k=tk,
                top_p=tp,
            )
            return [int(t) for t in toks.tolist()]

        out: list[int] = []
        for i, rec in enumerate(recs):
            if rec.temperature <= 0.0 or rec.top_k == 1:
                tok = self.sampler.sample(
                    logits[i : i + 1],
                    None,
                    None,
                    temperature=rec.temperature,
                    top_k=rec.top_k,
                    top_p=rec.top_p,
                )
            else:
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

    @torch.no_grad()
    def step_with_outputs(self, epoch: int = 0) -> list[tuple[int, int, bool]] | None:
        """Schedules, executes, samples, completes one step, and returns emitted tokens (or ``None`` if idle)."""
        hdr = self.core.schedule_step(int(epoch))
        if hdr is None:
            return None

        ring_slot, step_id, _step_mode, num_requests, _num_tokens, _npd, _nso = hdr
        plan_view = self.plan_ring.view(ring_slot, hdr)

        self.kv_store.apply_page_deltas(plan_view, self.kv_pool)
        bucket = self._pick_decode_bucket(int(num_requests), plan_view)
        shared_meta = None
        if hasattr(self.kv_store, "prepare"):
            self.kv_store.prepare(plan_view, self.kv_pool, pad_to_batch=bucket)  # type: ignore[attr-defined]
            if bucket is not None and hasattr(self.kv_store, "_meta"):
                shared_meta = (
                    self.kv_store._meta,  # type: ignore[attr-defined]
                    self.kv_store._prepared_total_pages,  # type: ignore[attr-defined]
                    self.kv_store._prepared_pin_slot,  # type: ignore[attr-defined]
                )
        if bucket is not None:
            self.attention.prepare(
                plan_view,
                self.kv_pool,
                pad_to_batch=bucket,  # type: ignore[call-arg]
                shared_meta=shared_meta,  # type: ignore[call-arg]
            )
            n_req = int(num_requests)
            self._graph_input_ids[bucket][:n_req].copy_(
                plan_view.token_ids[:n_req], non_blocking=True
            )
            self._decode_graphs[bucket].replay()
            logits = self._graph_logits[bucket][:n_req]
        else:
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
            if not rec.ignore_eos and sampled_list[idx] in self.eos_token_ids:
                eos_mask |= 1 << idx

        emitted = self.core.complete_step(step_id, sampled_list, eos_mask)
        emitted_out: list[tuple[int, int, bool]] = []
        for req_id, tok_id, fin_flag in emitted:
            rid = int(req_id)
            tid = int(tok_id)
            fin = bool(fin_flag)
            rec = self._requests[rid]
            if rec.cancelled:
                continue
            rec.token_ids.append(tid)
            if fin:
                rec.finished = True
                self._active_by_slot.pop((rec.slot, rec.gen), None)
            emitted_out.append((rid, tid, fin))

        for rec, seq_len in zip(recs, seq_lens_list):
            if rec.max_new_tokens == 0 and not rec.finished and seq_len >= len(rec.prompt_ids):
                rec.finished = True
                self._active_by_slot.pop((rec.slot, rec.gen), None)

        return emitted_out

    def step(self, epoch: int = 0) -> bool:
        """Schedules, executes, samples, and completes one step. Returns ``False`` if idle."""
        return self.step_with_outputs(epoch) is not None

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
                if hasattr(self.kv_store, "prepare"):
                    self.kv_store.prepare(plan_view, self.kv_pool)  # type: ignore[attr-defined]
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
