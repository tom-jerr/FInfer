"""Outer execution loop driving `_finfer_core.PyEngineCore` and Python GPU adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
from typing import TYPE_CHECKING, Any, Callable

import torch

from finfer import _finfer_core
from finfer.logging_utils import get_logger, set_activity
from finfer.runtime.kv_pool import KVPool
from finfer.runtime.plan_ring import PlanRing
from finfer.specs import RuntimeConfigSpec, StepMode
from finfer.speculative import TokenBlock, finalize_emitted_tokens

log = get_logger(__name__)

if TYPE_CHECKING:
    from finfer.adapters.base import AttentionAdapter, KVStoreAdapterProtocol
    from finfer.adapters.sampler import SamplerAdapter
    from finfer.speculative import DSparkRunner, DeviceStepHandle


@dataclass
class GenerateOutput:
    """Output container for a single inference request."""

    req_id: int
    prompt_ids: list[int]
    token_ids: list[int] = field(default_factory=list)
    text: str = ""
    finished: bool = False
    cancelled: bool = False
    prompt_tokens: int = 0
    cached_tokens: int = 0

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
    computed_prompt_tokens: int = 0

    def to_output(self) -> GenerateOutput:
        prompt_tokens = len(self.prompt_ids)
        cached_tokens = max(0, prompt_tokens - min(prompt_tokens, self.computed_prompt_tokens))
        return GenerateOutput(
            req_id=self.req_id,
            prompt_ids=list(self.prompt_ids),
            token_ids=list(self.token_ids),
            finished=self.finished,
            cancelled=self.cancelled,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
        )


_DEFAULT_DECODE_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)


@dataclass
class _PendingDecode:
    step_id: int
    req_ids: list[int]
    recs: list[_RequestState]
    seq_lens: list[int]
    buf_idx: int
    n_req: int
    event: torch.cuda.Event
    is_prefill: bool = False


@dataclass
class _PendingSpecDecode:
    step_id: int
    recs: list[_RequestState]
    req_ids: list[int]
    req_slots: list[int]
    req_gens: list[int]
    handle: DeviceStepHandle
    event: torch.cuda.Event
    buf_idx: int
    deferred: bool = False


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
        prefill_graph_buckets: tuple[int, ...] = (),
        enable_mixed_batch: bool = False,
        enable_overlap: bool = True,
        spec_runner: DSparkRunner | None = None,
        max_seq_len: int | None = None,
        spec_burst_steps: int = 1,
    ) -> None:
        burst_steps_int = int(spec_burst_steps)
        if not 1 <= burst_steps_int <= 16:
            raise ValueError(
                f"spec_burst_steps must be in 1..16, got {spec_burst_steps}"
            )
        if (
            spec_runner is not None
            and enable_overlap
            and not callable(getattr(attention, "prepare_verify_device", None))
        ):
            raise ValueError(
                "DSpark overlap requires attention adapter with device metadata support"
            )
        self.runtime_config = runtime_config
        self.plan_ring = plan_ring  # Kept alive for the entire lifetime of PyEngineCore.
        self.kv_pool = kv_pool
        self.model = model
        self.attention = attention
        self.kv_store = kv_store
        self.sampler = sampler
        self.enable_mixed_batch = enable_mixed_batch
        self.spec_runner = spec_runner
        self.spec_burst_steps = burst_steps_int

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
        page_table_capacity = int(kv_pool.max_pages_per_req * kv_pool.page_size)
        if max_seq_len is None:
            self._max_seq_len = page_table_capacity
        else:
            self._max_seq_len = int(max_seq_len)
            if self._max_seq_len < 1:
                raise ValueError(f"max_seq_len must be >= 1, got {self._max_seq_len}")
            if self._max_seq_len > page_table_capacity:
                raise ValueError(
                    f"max_seq_len ({self._max_seq_len}) exceeds KVPool page-table capacity "
                    f"({page_table_capacity})"
                )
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
        self._spec_graph_buckets: tuple[int, ...] = ()
        self._graph_input_ids: dict[int, torch.Tensor] = {}
        self._graph_logits: dict[int, torch.Tensor] = {}
        self._graph_pool = None

        if self.enable_cuda_graph and kv_pool.device.type == "cuda":
            if spec_runner is not None:
                capture_fn = getattr(spec_runner, "capture_graphs", None)
                if callable(capture_fn):
                    cap_kwargs: dict[str, Any] = {}
                    try:
                        if "max_burst_steps" in inspect.signature(capture_fn).parameters:
                            cap_kwargs["max_burst_steps"] = max(self.spec_burst_steps, 8)
                    except (TypeError, ValueError):
                        pass
                    self._spec_graph_buckets = tuple(
                        int(b) for b in capture_fn(self._cuda_graph_buckets, **cap_kwargs)
                    )
            elif (
                bool(getattr(attention, "supports_cuda_graph", False))
                and hasattr(model, "forward_step_decode_graph")
                and bool(getattr(model, "_weights_loaded", False))
                and hasattr(kv_store, "prepare_graph_capture")
                and hasattr(attention, "prepare_graph_capture")
            ):
                self._capture_decode_graphs()

        self._prefill_graphs = ()
        if self.enable_cuda_graph and prefill_graph_buckets:
            if spec_runner is None:
                self._prefill_graphs = model.capture_prefill_graphs(prefill_graph_buckets)
            else:
                kv_store.metadata.qo_indptr_gpu.zero_()
                self._prefill_graphs = model.capture_prefill_graphs(
                    prefill_graph_buckets,
                    aux_layer_ids=spec_runner.target_layer_ids,
                    max_batch=self._max_batch,
                    consume_aux=spec_runner.inject_prefill_device,
                )

        self.enable_overlap = bool(enable_overlap) and (
            kv_pool.device.type == "cuda"
        ) and (spec_runner is not None or bool(self._decode_graphs))
        self._future_token_buf = torch.zeros(
            self._max_batch, dtype=torch.int64, device=kv_pool.device
        )
        self._slot_idx_buf = torch.zeros(
            self._max_batch, dtype=torch.int64, device=kv_pool.device
        )
        self._sampled_pin = [
            torch.zeros(self._max_batch, dtype=torch.int32, pin_memory=True)
            for _ in range(2)
        ]
        self._done_events = (
            [torch.cuda.Event() for _ in range(2)]
            if kv_pool.device.type == "cuda"
            else []
        )
        self._pending_decode: _PendingDecode | None = None
        self._pending_spec_decode: _PendingSpecDecode | None = None
        self._overlap_buf_idx: int = 0
        self._spec_done_events = (
            [torch.cuda.Event() for _ in range(2)]
            if spec_runner is not None and kv_pool.device.type == "cuda"
            else []
        )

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
            or plan_view.step_mode != StepMode.DECODE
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
        key = (int(slot), int(generation))
        req_id = self._active_by_slot.get(key)
        # Leave a peer's pending output for the next step. Rust masks only the
        # cancelled slot in an in-flight batch.
        pending = self._pending_spec_decode or self._pending_decode
        if pending is not None and all(
            r.req_id == req_id or r.cancelled or r.finished for r in pending.recs
        ):
            self._drain_pending_spec_decode()
            self._drain_pending_decode()
        if key in self._active_by_slot:
            self.core.cancel_request(*key)
            self._active_by_slot.pop(key, None)
            rec = self._requests.get(req_id) if req_id is not None else None
            if rec is not None:
                rec.cancelled = True
                rec.finished = True
        elif req_id is not None:
            # Draining a pending spec step can finish the request in Rust first.
            rec = self._requests.get(req_id)
            if rec is not None:
                rec.finished = True
        else:
            self.core.cancel_request(*key)

    def _sample_to_gpu(
        self,
        logits: torch.Tensor,
        recs: list[_RequestState],
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        n = len(recs)
        if n == 0:
            return torch.empty(0, dtype=torch.int32, device=logits.device)
        first_cfg = (recs[0].temperature, recs[0].top_k, recs[0].top_p)
        uniform = all((r.temperature, r.top_k, r.top_p) == first_cfg for r in recs)
        if uniform:
            temp, tk, tp = first_cfg
            if temp <= 0.0 or tk == 1:
                return self.sampler.sample(
                    logits, None, None, temperature=temp, top_k=tk, top_p=tp
                )
            for i, rec in enumerate(recs):
                self._seed_pin[i] = rec.seed
            self._seed_gpu[:n].copy_(self._seed_pin[:n], non_blocking=True)
            return self.sampler.sample(
                logits,
                self._seed_gpu[:n],
                seq_lens,
                temperature=temp,
                top_k=tk,
                top_p=tp,
            )

        out = torch.empty(n, dtype=torch.int32, device=logits.device)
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
            out[i : i + 1].copy_(tok[:1])
        return out

    def _sample_batch(
        self,
        logits: torch.Tensor,
        recs: list[_RequestState],
        seq_lens: torch.Tensor,
    ) -> list[int]:
        if not recs:
            return []
        return [int(t) for t in self._sample_to_gpu(logits, recs, seq_lens).tolist()]

    def _finish_synced_tokens(
        self,
        step_id: int,
        recs: list[_RequestState],
        seq_lens_list: list[int],
        sampled_list: list[int],
        *,
        is_prefill: bool,
        is_deferred: bool,
    ) -> list[tuple[int, int, bool]]:
        eos_mask = 0
        for idx, (rec, seq_len) in enumerate(zip(recs, seq_lens_list)):
            prefill_target = len(rec.prompt_ids) + len(rec.token_ids)
            if is_prefill and seq_len < prefill_target:
                sampled_list[idx] = 0
                continue
            if rec.max_new_tokens == 0:
                sampled_list[idx] = 0
                continue
            if not rec.ignore_eos and sampled_list[idx] in self.eos_token_ids:
                eos_mask |= 1 << idx

        if is_deferred:
            emitted = self.core.patch_deferred_decode(step_id, sampled_list, eos_mask)
        else:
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

    @staticmethod
    def _flatten_blocks(blocks: list[TokenBlock]) -> tuple[list[int], list[int], int]:
        tokens_flat: list[int] = []
        lengths: list[int] = []
        stop_mask = 0
        for idx, block in enumerate(blocks):
            tokens = [int(t) for t in block.tokens]
            tokens_flat.extend(tokens)
            lengths.append(len(tokens))
            if block.stop:
                stop_mask |= 1 << idx
        return tokens_flat, lengths, stop_mask

    def _apply_emitted_tokens(
        self, emitted: list[tuple]
    ) -> list[tuple[int, int, bool]]:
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
        return emitted_out

    def _complete_decode_blocks(
        self, step_id: int, blocks: list[TokenBlock]
    ) -> list[tuple[int, int, bool]]:
        tokens_flat, lengths, stop_mask = self._flatten_blocks(blocks)
        emitted = self.core.complete_decode_step_blocks(
            int(step_id), tokens_flat, lengths, stop_mask
        )
        return self._apply_emitted_tokens(emitted)

    def _patch_decode_blocks(
        self, step_id: int, blocks: list[TokenBlock]
    ) -> list[tuple[int, int, bool]]:
        tokens_flat, lengths, stop_mask = self._flatten_blocks(blocks)
        emitted = self.core.patch_deferred_decode_blocks(
            int(step_id), tokens_flat, lengths, stop_mask
        )
        return self._apply_emitted_tokens(emitted)

    def _finalize_device_blocks(
        self, pending: _PendingSpecDecode
    ) -> list[TokenBlock]:
        assert self.spec_runner is not None
        set_activity("decode overlap read sampled tokens (side stream)", watch=True)
        rows, counts = self.spec_runner.read_device_tokens(
            pending.handle, after_event=pending.event
        )
        live_indices: list[int] = []
        live_remaining: list[int] = []
        live_ignore: list[bool] = []
        for idx, rec in enumerate(pending.recs):
            if (
                rec.cancelled
                or rec.finished
                or self._active_by_slot.get((rec.slot, rec.gen)) != rec.req_id
            ):
                continue
            remaining = rec.max_new_tokens - len(rec.token_ids)
            if remaining <= 0:
                continue
            live_indices.append(idx)
            live_remaining.append(remaining)
            live_ignore.append(rec.ignore_eos)
        finalized = finalize_emitted_tokens(
            [rows[i] for i in live_indices],
            [counts[i] for i in live_indices],
            live_remaining,
            self.eos_token_ids,
            ignore_eos=live_ignore,
        )
        blocks: list[TokenBlock] = [
            TokenBlock(tokens=[0], stop=True) for _ in pending.recs
        ]
        for idx, block in zip(live_indices, finalized):
            blocks[idx] = block
        return blocks

    def _configure_spec_slots(
        self, recs: list[_RequestState], *, reset_stopped: bool
    ) -> None:
        assert self.spec_runner is not None
        if not recs:
            return
        slots = [r.slot for r in recs]
        cfg_limits = getattr(self.spec_runner, "configure_slot_limits", None)
        if callable(cfg_limits):
            cfg_limits(
                slots,
                [len(r.prompt_ids) + r.max_new_tokens - 1 for r in recs],
                [r.ignore_eos for r in recs],
                reset_stopped=reset_stopped,
            )
        cfg_sampling = getattr(self.spec_runner, "configure_slot_sampling", None)
        if callable(cfg_sampling):
            cfg_sampling(
                slots,
                [r.temperature for r in recs],
                [r.top_k for r in recs],
                [r.top_p for r in recs],
                [r.seed for r in recs],
            )

    def _launch_spec_step(
        self,
        plan_view,
        recs: list[_RequestState],
        *,
        initial_state: bool,
        buf_idx: int,
    ) -> _PendingSpecDecode:
        assert self.spec_runner is not None
        if initial_state:
            self._configure_spec_slots(recs, reset_stopped=True)
        set_activity("decode overlap prepare KV metadata", watch=True)
        self.kv_store.apply_page_deltas(plan_view, self.kv_pool)
        set_activity(
            f"decode overlap launch spec step {int(plan_view.step_id)}", watch=True
        )
        launch_kwargs: dict[str, int] = {}
        plan_budget = getattr(self.spec_runner, "plan_budget", None)
        if callable(plan_budget):
            launch_kwargs["total_budget"] = int(plan_budget(plan_view))
        handle = self.spec_runner.launch_decode_device(
            plan_view,
            initial_state=initial_state,
            buf_idx=buf_idx,
            **launch_kwargs,
        )
        event = self._spec_done_events[buf_idx]
        event.record()
        return _PendingSpecDecode(
            step_id=int(plan_view.step_id),
            recs=recs,
            req_ids=[r.req_id for r in recs],
            req_slots=[r.slot for r in recs],
            req_gens=[r.gen for r in recs],
            handle=handle,
            event=event,
            buf_idx=buf_idx,
            deferred=False,
        )

    def _abort_spec_steps(self, step_ids: list[int]) -> None:
        seen: set[int] = set()
        for step_id in step_ids:
            step_id = int(step_id)
            if step_id in seen:
                continue
            seen.add(step_id)
            try:
                cancelled = self.core.abort_step(step_id)
            except (ValueError, RuntimeError):
                continue
            for req_id, slot, gen in cancelled:
                slot = int(slot)
                gen = int(gen)
                self._active_by_slot.pop((slot, gen), None)
                rec = self._requests.get(int(req_id))
                if (
                    rec is not None
                    and rec.slot == slot
                    and rec.gen == gen
                    and not rec.finished
                ):
                    rec.cancelled = True
                    rec.finished = True
        self._pending_spec_decode = None

    def _drain_pending_spec_decode(self) -> list[tuple[int, int, bool]]:
        prev = self._pending_spec_decode
        if prev is None:
            return []
        self._pending_spec_decode = None
        try:
            blocks = self._finalize_device_blocks(prev)
            if prev.deferred:
                return self._patch_decode_blocks(prev.step_id, blocks)
            return self._complete_decode_blocks(prev.step_id, blocks)
        except Exception:
            self._abort_spec_steps([prev.step_id])
            raise

    def _drain_pending_decode(self) -> list[tuple[int, int, bool]]:
        prev = self._pending_decode
        if prev is None:
            return []
        self._pending_decode = None
        try:
            set_activity("overlap wait for GPU event", watch=True)
            prev.event.synchronize()
            sampled_list = self._sampled_pin[prev.buf_idx][: prev.n_req].tolist()
            return self._finish_synced_tokens(
                prev.step_id, prev.recs, prev.seq_lens, sampled_list,
                is_prefill=prev.is_prefill, is_deferred=False,
            )
        except Exception:
            self._abort_spec_steps([prev.step_id])
            raise

    @torch.no_grad()
    def _launch_decode_graph_async(
        self,
        plan_view,
        bucket: int,
        *,
        use_future_tokens: bool,
    ) -> _PendingDecode:
        n_req = int(plan_view.num_requests)
        req_slots = plan_view.req_slots.tolist()
        req_gens = plan_view.req_generations.tolist()
        seq_lens_list = plan_view.seq_lens.tolist()
        recs = [
            self._requests[self._active_by_slot[(int(s), int(g))]]
            for s, g in zip(req_slots, req_gens)
        ]

        set_activity(f"decode graph prepare KV metadata (batch={n_req}, bucket={bucket})", watch=True)
        self.kv_store.apply_page_deltas(plan_view, self.kv_pool)
        shared_meta = None
        if hasattr(self.kv_store, "prepare"):
            self.kv_store.prepare(plan_view, self.kv_pool, pad_to_batch=bucket)  # type: ignore[attr-defined]
            if hasattr(self.kv_store, "_meta"):
                shared_meta = (
                    self.kv_store._meta,  # type: ignore[attr-defined]
                    self.kv_store._prepared_total_pages,  # type: ignore[attr-defined]
                    self.kv_store._prepared_pin_slot,  # type: ignore[attr-defined]
                )
        self.attention.prepare(
            plan_view,
            self.kv_pool,
            pad_to_batch=bucket,  # type: ignore[call-arg]
            shared_meta=shared_meta,  # type: ignore[call-arg]
        )

        slot_idx_gpu = self._slot_idx_buf[:n_req]
        slot_idx_gpu.copy_(plan_view.req_slots[:n_req], non_blocking=True)
        if use_future_tokens:
            self._graph_input_ids[bucket][:n_req].copy_(
                self._future_token_buf.index_select(0, slot_idx_gpu)
            )
        else:
            self._graph_input_ids[bucket][:n_req].copy_(
                plan_view.token_ids[:n_req], non_blocking=True
            )

        set_activity(f"decode graph replay (batch={n_req}, bucket={bucket})", watch=True)
        self._decode_graphs[bucket].replay()
        logits = self._graph_logits[bucket][:n_req]
        set_activity(f"decode sampling (batch={n_req})", watch=True)
        sampled_gpu = self._sample_to_gpu(logits, recs, plan_view.seq_lens)
        self._future_token_buf.index_copy_(0, slot_idx_gpu, sampled_gpu.to(torch.int64))
        return self._queue_samples(plan_view, recs, seq_lens_list, sampled_gpu)

    def _queue_samples(self, plan_view, recs, seq_lens_list, sampled_gpu) -> _PendingDecode:
        n_req = len(recs)
        cur_buf = self._overlap_buf_idx
        self._overlap_buf_idx = 1 - cur_buf
        self._sampled_pin[cur_buf][:n_req].copy_(sampled_gpu, non_blocking=True)
        ev = self._done_events[cur_buf]
        ev.record()

        return _PendingDecode(
            step_id=int(plan_view.step_id),
            req_ids=[r.req_id for r in recs],
            recs=recs,
            seq_lens=seq_lens_list,
            buf_idx=cur_buf,
            n_req=n_req,
            event=ev,
            is_prefill=plan_view.is_prefill,
        )

    @torch.no_grad()
    def _step_overlap_spec(self, epoch: int) -> list[tuple[int, int, bool]] | None:
        assert self.spec_runner is not None
        if self._pending_decode is not None:
            return self._drain_pending_decode()
        prev = self._pending_spec_decode
        if prev is not None:
            can_overlap = (
                len(self._active_by_slot) == len(prev.recs)
                and all(
                    (not r.cancelled)
                    and (not r.finished)
                    and self._active_by_slot.get((r.slot, r.gen)) == r.req_id
                    for r in prev.recs
                )
            )
            if not can_overlap:
                if (
                    self.enable_mixed_batch and self._prefill_graphs
                    and not any(r.cancelled for r in prev.recs)
                    and any(rid not in prev.req_ids for rid in self._active_by_slot.values())
                ):
                    # Rust excludes the in-flight slots. Enqueue independent arrivals on
                    # the same stream, then read only the earlier decode's event.
                    abort_steps = [prev.step_id]
                    try:
                        hdr = self.core.schedule_step(int(epoch), allow_mixed=False)
                        if hdr is not None:
                            abort_steps.append(int(hdr[1]))
                            plan = self.plan_ring.view(hdr[0], hdr)
                            if plan.is_prefill:
                                self._execute_scheduled_sync(plan)
                                return self._drain_pending_spec_decode()
                            emitted = self._drain_pending_spec_decode()
                            emitted.extend(self._execute_scheduled_sync(plan))
                            return emitted
                    except Exception:
                        # Do not recycle pinned inputs while the failed plan still reads them.
                        try:
                            torch.cuda.current_stream(self.kv_pool.device).synchronize()
                        finally:
                            self._pending_decode = None
                            self._abort_spec_steps(abort_steps)
                        raise
                return self._drain_pending_spec_decode()

            abort_steps = [prev.step_id]
            try:
                self.core.complete_decode_deferred_blocks(prev.step_id)
                prev.deferred = True
                hdr = self.core.schedule_step(int(epoch), allow_mixed=False)
                if hdr is None:
                    self._pending_spec_decode = None
                    blocks = self._finalize_device_blocks(prev)
                    return self._patch_decode_blocks(prev.step_id, blocks)
                abort_steps.append(int(hdr[1]))
                ring_slot = hdr[0]
                plan_view = self.plan_ring.view(ring_slot, hdr)
                req_slots = plan_view.req_slots.tolist()
                req_gens = plan_view.req_generations.tolist()
                if (
                    plan_view.is_prefill
                    or req_slots != prev.req_slots
                    or req_gens != prev.req_gens
                ):
                    # Never leave N deferred: patch N, then run the scheduled step synchronously.
                    self._pending_spec_decode = None
                    blocks = self._finalize_device_blocks(prev)
                    emitted = self._patch_decode_blocks(prev.step_id, blocks)
                    emitted.extend(self._execute_scheduled_sync(plan_view))
                    return emitted
                self._pending_spec_decode = self._launch_spec_step(
                    plan_view,
                    prev.recs,
                    initial_state=False,
                    buf_idx=1 - prev.buf_idx,
                )
                blocks = self._finalize_device_blocks(prev)
                return self._patch_decode_blocks(prev.step_id, blocks)
            except Exception:
                self._abort_spec_steps(abort_steps)
                raise

        abort_steps = []
        try:
            hdr = self.core.schedule_step(int(epoch), allow_mixed=self.enable_mixed_batch)
            if hdr is None:
                return None
            abort_steps.append(int(hdr[1]))
            ring_slot = hdr[0]
            plan_view = self.plan_ring.view(ring_slot, hdr)
            if plan_view.is_prefill:
                return self._execute_scheduled_sync(plan_view)
            req_slots = plan_view.req_slots.tolist()
            req_gens = plan_view.req_generations.tolist()
            recs = [
                self._requests[self._active_by_slot[(int(s), int(g))]]
                for s, g in zip(req_slots, req_gens)
            ]
            self._pending_spec_decode = self._launch_spec_step(
                plan_view, recs, initial_state=True, buf_idx=0
            )
            return []
        except Exception:
            self._abort_spec_steps(abort_steps)
            raise

    @torch.no_grad()
    def step_overlap_with_outputs(self, epoch: int = 0) -> list[tuple[int, int, bool]] | None:
        """Single-thread ZOS depth=1 overlap step: launches N+1 before syncing step N."""
        if not self.enable_overlap:
            return self.step_with_outputs(epoch)
        if self.spec_runner is not None:
            if self.spec_burst_steps > 1 and self._pending_spec_decode is None:
                return self.step_persistent_with_outputs(epoch)
            return self._step_overlap_spec(epoch)

        prev = self._pending_decode
        if prev is not None:
            can_overlap = (
                len(self._active_by_slot) == prev.n_req
                and all(
                    (not r.cancelled)
                    and (len(r.token_ids) + 1 < r.max_new_tokens)
                    for r in prev.recs
                )
            )
            if not can_overlap:
                return self._drain_pending_decode()

            # Schedule only homogeneous steps while the previous decode token is still in flight.
            self.core.complete_decode_deferred(prev.step_id)
            hdr = self.core.schedule_step(int(epoch))
            if hdr is None:
                self._pending_decode = None
                prev.event.synchronize()
                sampled_list = [
                    int(t) for t in self._sampled_pin[prev.buf_idx][: prev.n_req].tolist()
                ]
                return self._finish_synced_tokens(
                    prev.step_id,
                    prev.recs,
                    prev.seq_lens,
                    sampled_list,
                    is_prefill=False,
                    is_deferred=True,
                )

            ring_slot, _step_id, _step_mode, num_requests, _num_tokens, _npd, _nso = hdr
            plan_view = self.plan_ring.view(ring_slot, hdr)
            bucket = self._pick_decode_bucket(int(num_requests), plan_view)
            if bucket is None:
                # Fallback: drain prev via deferred patch, then finish this step synchronously.
                self._pending_decode = None
                prev.event.synchronize()
                sampled_list = [
                    int(t) for t in self._sampled_pin[prev.buf_idx][: prev.n_req].tolist()
                ]
                out = self._finish_synced_tokens(
                    prev.step_id,
                    prev.recs,
                    prev.seq_lens,
                    sampled_list,
                    is_prefill=False,
                    is_deferred=True,
                )
                out.extend(self._execute_scheduled_sync(plan_view))
                return out

            new_pending = self._launch_decode_graph_async(
                plan_view, bucket, use_future_tokens=True
            )
            self._pending_decode = new_pending

            # CPU work for step N overlaps GPU execution of step N+1!
            prev.event.synchronize()
            sampled_list = [
                int(t) for t in self._sampled_pin[prev.buf_idx][: prev.n_req].tolist()
            ]
            return self._finish_synced_tokens(
                prev.step_id,
                prev.recs,
                prev.seq_lens,
                sampled_list,
                is_prefill=False,
                is_deferred=True,
            )

        # No pending decode yet: schedule a new step.
        hdr = self.core.schedule_step(int(epoch), allow_mixed=self.enable_mixed_batch)
        if hdr is None:
            return None
        ring_slot, _step_id, _step_mode, num_requests, _num_tokens, _npd, _nso = hdr
        plan_view = self.plan_ring.view(ring_slot, hdr)
        bucket = self._pick_decode_bucket(int(num_requests), plan_view)
        if bucket is not None:
            req_slots = plan_view.req_slots.tolist()
            req_gens = plan_view.req_generations.tolist()
            recs = [
                self._requests[self._active_by_slot[(int(s), int(g))]]
                for s, g in zip(req_slots, req_gens)
            ]
            if all(len(r.token_ids) + 1 < r.max_new_tokens for r in recs):
                self._pending_decode = self._launch_decode_graph_async(
                    plan_view, bucket, use_future_tokens=False
                )
                return []
        return self._execute_scheduled_sync(plan_view)

    def _record_prefill_progress(self, plan_view) -> None:
        if not plan_view.is_prefill:
            return
        q_lens = plan_view.q_lens.tolist()
        req_slots = plan_view.req_slots.tolist()
        req_gens = plan_view.req_generations.tolist()
        for slot, gen, q_len in zip(req_slots, req_gens, q_lens):
            req_id = self._active_by_slot.get((int(slot), int(gen)))
            if req_id is None:
                continue
            rec = self._requests.get(req_id)
            if rec is not None and not rec.token_ids:
                rec.computed_prompt_tokens += int(q_len)

    def _execute_scheduled_sync(self, plan_view) -> list[tuple[int, int, bool]]:
        num_requests = int(plan_view.num_requests)
        num_tokens = int(plan_view.num_tokens)
        mode_name = "prefill" if plan_view.is_prefill else "decode"
        set_activity(
            f"{mode_name} step: {num_requests} reqs, {num_tokens} tokens: kv page deltas",
            watch=True,
        )
        self._record_prefill_progress(plan_view)
        self.kv_store.apply_page_deltas(plan_view, self.kv_pool)
        bucket = self._pick_decode_bucket(num_requests, plan_view)
        set_activity(
            f"{mode_name} step: prepare KV/attention metadata (reqs={num_requests}, tokens={num_tokens})",
            watch=True,
        )
        shared_meta = None
        if hasattr(self.kv_store, "prepare"):
            self.kv_store.prepare(plan_view, self.kv_pool, pad_to_batch=bucket)  # type: ignore[attr-defined]
            if bucket is not None and hasattr(self.kv_store, "_meta"):
                shared_meta = (
                    self.kv_store._meta,  # type: ignore[attr-defined]
                    self.kv_store._prepared_total_pages,  # type: ignore[attr-defined]
                    self.kv_store._prepared_pin_slot,  # type: ignore[attr-defined]
                )
        req_slots = plan_view.req_slots.tolist()
        req_gens = plan_view.req_generations.tolist()
        seq_lens_list = plan_view.seq_lens.tolist()
        recs = [
            self._requests[self._active_by_slot[(int(s), int(g))]]
            for s, g in zip(req_slots, req_gens)
        ]
        if bucket is not None:
            self.attention.prepare(
                plan_view,
                self.kv_pool,
                pad_to_batch=bucket,  # type: ignore[call-arg]
                shared_meta=shared_meta,  # type: ignore[call-arg]
            )
            self._graph_input_ids[bucket][:num_requests].copy_(
                plan_view.token_ids[:num_requests], non_blocking=True
            )
            set_activity(
                f"decode graph replay (batch={num_requests}, bucket={bucket})", watch=True
            )
            self._decode_graphs[bucket].replay()
            logits = self._graph_logits[bucket][:num_requests]
        else:
            self.attention.prepare(plan_view, self.kv_pool)
            set_activity(
                f"{mode_name} forward ({num_requests} reqs, {num_tokens} tokens)", watch=True
            )
            if self.spec_runner is not None:
                return self._execute_spec_sync(plan_view, recs, seq_lens_list)
            logits = self._forward_step(plan_view)

        set_activity(f"{mode_name} sampling ({num_requests} reqs)", watch=True)
        sampled_list = self._sample_batch(logits, recs, plan_view.seq_lens)
        set_activity(f"{mode_name} step complete/deferred patch", watch=True)
        log.debug(
            "executor step %s: mode=%s reqs=%d tokens=%d bucket=%s",
            int(plan_view.step_id),
            mode_name,
            num_requests,
            num_tokens,
            bucket,
        )
        return self._finish_synced_tokens(
            int(plan_view.step_id),
            recs,
            seq_lens_list,
            sampled_list,
            is_prefill=bool(plan_view.is_prefill),
            is_deferred=False,
        )

    @torch.no_grad()
    def _execute_spec_sync(
        self,
        plan_view,
        recs: list[_RequestState],
        seq_lens_list: list[int],
    ) -> list[tuple[int, int, bool]]:
        assert self.spec_runner is not None
        step_id = int(plan_view.step_id)
        if plan_view.is_prefill:
            graph = self._pick_prefill_graph(plan_view.num_tokens)
            if graph is not None:
                self.spec_runner.reset_history(plan_view)
                logits = self.model.forward_step_prefill_graph(
                    graph, plan_view, self.kv_pool, self.attention, self.kv_store
                )
            else:
                logits, aux_hidden = self.model.forward_step_with_hidden(
                    plan_view, self.kv_pool, self.attention, self.kv_store,
                    self.spec_runner.target_layer_ids,
                )
                self.spec_runner.inject_prefill(plan_view, aux_hidden)
            if self._pending_spec_decode is not None:
                sampled = self._sample_to_gpu(logits, recs, plan_view.seq_lens)
                self._pending_decode = self._queue_samples(plan_view, recs, seq_lens_list, sampled)
                return []
            sampled_list = self._sample_batch(logits, recs, plan_view.seq_lens)
            log.debug(
                "executor step %s: mode=prefill reqs=%d tokens=%d spec",
                step_id,
                int(plan_view.num_requests),
                int(plan_view.num_tokens),
            )
            return self._finish_synced_tokens(
                step_id,
                recs,
                seq_lens_list,
                sampled_list,
                is_prefill=True,
                is_deferred=False,
            )
        remaining = [r.max_new_tokens - len(r.token_ids) for r in recs]
        ignore_eos = [r.ignore_eos for r in recs]
        cfg_slots = getattr(self, "_configure_spec_slots", None)
        if callable(cfg_slots):
            cfg_slots(recs, reset_stopped=True)
        kv_store = getattr(self, "kv_store", None)
        verify_mode = getattr(self.spec_runner, "verify_mode", "compact")
        kv_method = (
            "prepare_verify_device_packed"
            if verify_mode == "compact"
            else "prepare_verify_device"
        )
        use_device_sync = (
            callable(getattr(self.spec_runner, "decode_step_device_sync", None))
            and callable(getattr(self.attention, "prepare_verify_device", None))
            and callable(getattr(kv_store, kv_method, None))
        )
        if use_device_sync:
            blocks = self.spec_runner.decode_step_device_sync(
                plan_view, remaining, ignore_eos=ignore_eos
            )
        else:
            blocks = self.spec_runner.decode_step(
                plan_view, remaining, ignore_eos=ignore_eos
            )
        log.debug(
            "executor step %s: mode=decode reqs=%d tokens=%d spec blocks=%d",
            step_id,
            int(plan_view.num_requests),
            int(plan_view.num_tokens),
            len(blocks),
        )
        return self._complete_decode_blocks(step_id, blocks)

    def _pick_prefill_graph(self, num_tokens: int):
        for graph in self._prefill_graphs:
            if graph.min_tokens <= num_tokens <= graph.input_ids.numel():
                return graph
        return None

    def _forward_step(self, plan_view) -> torch.Tensor:
        if plan_view.is_prefill:
            graph = self._pick_prefill_graph(plan_view.num_tokens)
            if graph is not None:
                return self.model.forward_step_prefill_graph(
                    graph, plan_view, self.kv_pool, self.attention, self.kv_store
                )
        return self.model.forward_step(plan_view, self.kv_pool, self.attention, self.kv_store)

    @torch.no_grad()
    def step_with_outputs(self, epoch: int = 0) -> list[tuple[int, int, bool]] | None:
        """Schedules, executes, samples, completes one step, and returns emitted tokens (or ``None`` if idle)."""
        if self._pending_spec_decode is not None:
            return self._drain_pending_spec_decode()
        if self._pending_decode is not None:
            return self._drain_pending_decode()
        hdr = self.core.schedule_step(int(epoch), allow_mixed=self.enable_mixed_batch)
        if hdr is None:
            return None
        ring_slot = hdr[0]
        plan_view = self.plan_ring.view(ring_slot, hdr)
        return self._execute_scheduled_sync(plan_view)

    @torch.no_grad()
    def step_persistent_with_outputs(
        self,
        epoch: int = 0,
        *,
        burst_steps: int | None = None,
        on_step_tokens: Callable[[int, dict[str, Any]], None] | None = None,
    ) -> list[tuple[int, int, bool]] | None:
        """Runs up to ``burst_steps`` speculative decode iterations in a single CUDA WHILE+SWITCH graph."""
        if self._pending_spec_decode is not None:
            return self._drain_pending_spec_decode()
        if self._pending_decode is not None:
            return self._drain_pending_decode()
        if self.spec_runner is None or not hasattr(self.core, "schedule_decode_burst"):
            return self.step_with_outputs(epoch)
        max_burst = (
            self.spec_burst_steps if burst_steps is None else max(1, min(16, int(burst_steps)))
        )
        res = self.core.schedule_decode_burst(
            int(epoch), int(max_burst), allow_mixed=self.enable_mixed_batch
        )
        if res is None:
            return None
        hdr, reserved_lens = res
        ring_slot = hdr[0]
        step_id = int(hdr[1])
        plan_view = self.plan_ring.view(ring_slot, hdr)
        if plan_view.is_prefill:
            return self._execute_scheduled_sync(plan_view)
        req_slots = plan_view.req_slots.tolist()
        req_gens = plan_view.req_generations.tolist()
        recs = [
            self._requests[self._active_by_slot[(int(s), int(g))]]
            for s, g in zip(req_slots, req_gens)
        ]
        try:
            self._configure_spec_slots(recs, reset_stopped=True)
            can_run_fn = getattr(self.spec_runner, "can_run_persistent_burst", None)
            if not callable(can_run_fn) or not can_run_fn(plan_view):
                return self._execute_scheduled_sync(plan_view)
            self.kv_store.apply_page_deltas(plan_view, self.kv_pool)
            accum_tokens, counts, _ = self.spec_runner.launch_persistent_burst(
                plan_view,
                reserved_lens,
                max_steps=max_burst,
                on_step_tokens=on_step_tokens,
            )
            remaining = [r.max_new_tokens - len(r.token_ids) for r in recs]
            ignore_eos = [r.ignore_eos for r in recs]
            blocks = finalize_emitted_tokens(
                accum_tokens,
                counts,
                remaining,
                self.eos_token_ids,
                ignore_eos=ignore_eos,
            )
            return self._complete_decode_blocks(step_id, blocks)
        except Exception:
            self._abort_spec_steps([step_id])
            raise

    def step(self, epoch: int = 0) -> bool:
        """Schedules, executes, samples, and completes one step. Returns ``False`` if idle."""
        return self.step_with_outputs(epoch) is not None

    def run_until_done(
        self,
        *,
        overlap: bool = False,
        persistent_burst_steps: int | None = None,
    ) -> None:
        """Steps continuously until no live requests remain in `PyEngineCore`."""
        while (
            self.core.live_requests() > 0
            or self._pending_decode is not None
            or self._pending_spec_decode is not None
        ):
            if persistent_burst_steps is not None:
                res = self.step_persistent_with_outputs(
                    burst_steps=persistent_burst_steps
                )
                progressed = res is not None
            elif overlap and self.enable_overlap:
                res = self.step_overlap_with_outputs()
                progressed = res is not None
            else:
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
                logits = self._forward_step(plan_view)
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

    def debug_state(self) -> dict:
        """Returns a concise snapshot of scheduler requests and KV/engine state."""
        active_requests = []
        for rid, rec in self._requests.items():
            if rec.finished or rec.cancelled:
                continue
            active_requests.append(
                {
                    "req_id": int(rid),
                    "slot": int(rec.slot),
                    "gen": int(rec.gen),
                    "prompt_tokens": len(rec.prompt_ids),
                    "computed_prompt_tokens": int(rec.computed_prompt_tokens),
                    "generated_tokens": len(rec.token_ids),
                    "max_new_tokens": int(rec.max_new_tokens),
                }
            )
        pending = self._pending_decode
        pending_spec = self._pending_spec_decode
        return {
            "live_requests": self.live_requests(),
            "active_slots": len(self._active_by_slot),
            "kv": {
                "active_pages": self.active_pages(),
                "free_pages": self.free_pages(),
                "evictable_pages": self.evictable_pages(),
                "total_pages": self.total_pages(),
            },
            "pending_decode": None
            if pending is None
            else {
                "step_id": int(pending.step_id),
                "n_req": int(pending.n_req),
                "req_ids": [int(x) for x in pending.req_ids],
            },
            "pending_spec_decode": None
            if pending_spec is None
            else {
                "step_id": int(pending_spec.step_id),
                "n_req": len(pending_spec.recs),
                "req_ids": [int(x) for x in pending_spec.req_ids],
                "buf_idx": int(pending_spec.buf_idx),
                "deferred": bool(pending_spec.deferred),
            },
            "spec": None
            if self.spec_runner is None
            else {
                "verify_mode": getattr(self.spec_runner, "verify_mode", None),
                "last_verify_lens": [
                    int(x) for x in getattr(self.spec_runner, "last_verify_lens", ())
                ],
                "last_total_verify_rows": int(
                    getattr(self.spec_runner, "last_total_verify_rows", 0)
                ),
                "last_verify_margin_min": getattr(
                    self.spec_runner, "last_verify_margin_min", None
                ),
            },
            "requests": active_requests,
        }

    def live_requests(self) -> int:
        return int(self.core.live_requests())
