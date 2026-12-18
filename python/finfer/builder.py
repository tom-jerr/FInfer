"""Startup builder (`EngineBuilder`) and public inference `Engine`."""

from __future__ import annotations

from collections import deque
import time
from typing import Any

import torch

from finfer.adapters.attention_adallm import AdaLLMFP8AttentionAdapter
from finfer.adapters.attention_flashinfer import FlashInferAttentionAdapter
from finfer.adapters.base import AttentionAdapter
from finfer.adapters.kv_store import KVStoreAdapter
from finfer.adapters.sampler import SamplerAdapter
from finfer.parallel.base import (
    ParallelStrategy,
    local_rank_sync_rule,
    validate_sync_rule,
)
from finfer.parallel.single_gpu import SingleGPU
from finfer.runtime.executor import Executor, GenerateOutput
from finfer.runtime.kv_pool import KVPool
from finfer.runtime.plan_ring import PlanRing
from finfer.logging_utils import (
    clear_activity,
    cuda_memory,
    format_bytes,
    format_vram,
    get_logger,
    set_activity,
)
from finfer.specs import PlanLayoutSpec, RuntimeConfigSpec, canonical_device
from finfer.speculative import DSparkRunner

log = get_logger(__name__)

_GIB: int = 1024 ** 3
_SAFE_4060_TOTAL_BUDGET_GB: float = 5.5
_SAFE_KV_WORKSPACE_CEILING_BYTES: int = int(4.5 * _GIB)
_EXTRA_WORKSPACE_OVERHEAD_BYTES: int = 72 * 1024 * 1024  # metadata + staging + scratch
_DRAFT_REQUIRED_ATTRS: tuple[str, ...] = (
    "config",
    "verify_width",
    "target_layer_ids",
    "estimate_weight_bytes",
    "kv_bytes_per_token",
    "load_weights",
    "attach_shared_modules",
)


class Engine:
    """High-level inference engine wrapping `Executor` and optional tokenizer."""

    def __init__(self, executor: Executor, model_path: str | None = None) -> None:
        self.executor = executor
        self._model_path = model_path
        self._tokenizer: Any | None = None

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            if not self._model_path:
                raise ValueError("model_path is required to tokenize string prompts")
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self._model_path)
        return self._tokenizer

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
        return self.executor.submit(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            priority=priority,
            seed=seed,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            ignore_eos=ignore_eos,
        )

    def cancel(self, slot: int, generation: int) -> None:
        self.executor.cancel(slot, generation)

    def step(self, epoch: int = 0) -> bool:
        return self.executor.step(epoch)

    def step_with_outputs(self, epoch: int = 0) -> list[tuple[int, int, bool]] | None:
        return self.executor.step_with_outputs(epoch)

    def step_overlap_with_outputs(self, epoch: int = 0) -> list[tuple[int, int, bool]] | None:
        return self.executor.step_overlap_with_outputs(epoch)

    def step_persistent_with_outputs(
        self,
        epoch: int = 0,
        *,
        burst_steps: int | None = None,
        on_step_tokens: Any = None,
    ) -> list[tuple[int, int, bool]] | None:
        return self.executor.step_persistent_with_outputs(
            epoch, burst_steps=burst_steps, on_step_tokens=on_step_tokens
        )

    def run_until_done(
        self,
        *,
        overlap: bool = False,
        persistent_burst_steps: int | None = None,
    ) -> None:
        self.executor.run_until_done(
            overlap=overlap, persistent_burst_steps=persistent_burst_steps
        )

    def outputs(self, req_id: int | None = None) -> GenerateOutput | list[GenerateOutput]:
        return self.executor.outputs(req_id)

    def forward_first_logits(self, token_ids: list[int]) -> torch.Tensor:
        return self.executor.forward_first_logits(token_ids)

    def free_pages(self, state_id: int = 0) -> int:
        return self.executor.free_pages(state_id)

    def active_pages(self, state_id: int = 0) -> int:
        return self.executor.active_pages(state_id)

    def evictable_pages(self, state_id: int = 0) -> int:
        return self.executor.evictable_pages(state_id)

    def total_pages(self, state_id: int = 0) -> int:
        return self.executor.total_pages(state_id)

    def debug_state(self) -> dict:
        """Returns scheduler/KV state plus engine geometry for debug logging."""
        state = self.executor.debug_state()
        kv_pool = self.executor.kv_pool
        kv_dtype_bytes = torch.empty((), dtype=kv_pool.dtype).element_size()
        per_token = (
            kv_pool.num_layers * 2 * kv_pool.num_kv_heads * kv_pool.head_dim * kv_dtype_bytes
        )
        state["engine"] = {
            "kv_per_token_bytes": int(per_token),
            "kv_capacity_tokens": int(kv_pool.num_pages * kv_pool.page_size),
            "kv_page_size": int(kv_pool.page_size),
            "kv_pool_bytes": int(kv_pool.vram_bytes),
        }
        return state

    def live_requests(self) -> int:
        return self.executor.live_requests()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = -1,
        top_p: float = 1.0,
        seed: int = 0,
    ) -> list[GenerateOutput]:
        """Generates completions for string or token-ID prompts via continuous batching."""
        if not prompts:
            return []

        is_text = isinstance(prompts[0], str)
        tokenizer = self._get_tokenizer() if is_text else None
        prompt_token_lists: list[list[int]] = []
        for p in prompts:
            if isinstance(p, str):
                assert tokenizer is not None
                prompt_token_lists.append(
                    [int(t) for t in tokenizer.encode(p, add_special_tokens=False)]
                )
            else:
                prompt_token_lists.append([int(t) for t in p])

        max_batch = self.executor._max_batch
        pending: deque[tuple[int, list[int]]] = deque(enumerate(prompt_token_lists))
        req_id_by_idx: dict[int, int] = {}

        while pending or self.executor.live_requests() > 0:
            while pending and self.executor.live_requests() < max_batch:
                idx, p_ids = pending.popleft()
                req_id, _, _ = self.submit(
                    p_ids,
                    max_new_tokens=max_new_tokens,
                    seed=seed + idx,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )
                req_id_by_idx[idx] = req_id
            if self.executor.live_requests() > 0:
                if not self.step():
                    raise RuntimeError("Engine.generate stalled with live requests remaining")

        results: list[GenerateOutput] = []
        for idx in range(len(prompt_token_lists)):
            out = self.outputs(req_id_by_idx[idx])
            assert isinstance(out, GenerateOutput)
            if tokenizer is not None:
                out.text = tokenizer.decode(out.token_ids, skip_special_tokens=True)
            results.append(out)
        return results

    def close(self) -> None:
        """Releases heavy GPU references cleanly."""
        self.executor._prefill_graphs = ()
        self.executor._decode_graphs.clear()
        self.executor._graph_input_ids.clear()
        self.executor._graph_logits.clear()
        self.executor._graph_pool = None
        self.executor.kv_pool.kv_cache = torch.empty(0)
        spec_runner = self.executor.spec_runner
        if spec_runner is not None:
            close_graphs = getattr(spec_runner, "close_graphs", None)
            if callable(close_graphs):
                close_graphs()
            draft_pool = getattr(spec_runner, "draft_kv_pool", None)
            if isinstance(draft_pool, KVPool):
                draft_pool.kv_cache = torch.empty(0)
                draft_pool.page_table_gpu = torch.empty(0)
            draft_model = getattr(spec_runner, "draft_model", None)
            if draft_model is not None:
                for name in (
                    "fc",
                    "hidden_norm",
                    "norm",
                    "markov_head",
                    "confidence_head",
                    "_shared_embed_tokens",
                    "_shared_lm_head",
                    "_ctx_kv_weight",
                    "_k_norm_weights",
                    "_markov_ws",
                    "_draft_vocab_ids",
                ):
                    if hasattr(draft_model, name):
                        setattr(draft_model, name, None)
                if hasattr(draft_model, "layers"):
                    draft_model.layers = []
            self.executor.spec_runner = None
        self.executor.model.layers = []
        self.executor.model.embed_tokens = None
        self.executor.model.lm_head = None
        if hasattr(self.executor.model, "_weights_loaded"):
            self.executor.model._weights_loaded = False
        for buf_name in ("_input_ids_buf", "_attn_out_buf", "_q_buf", "_k_buf", "_v_buf"):
            if hasattr(self.executor.model, buf_name):
                setattr(self.executor.model, buf_name, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class EngineBuilder:
    """Thin startup validator and static resource assembler."""

    def __init__(
        self,
        model: Any,
        parallel: ParallelStrategy | None = None,
        attention: AttentionAdapter | None = None,
        cache: Any = None,
        *,
        max_batch: int = 16,
        max_seq_len: int = 4096,
        max_prefill_tokens: int = 512,
        page_size: int = 16,
        vram_budget_gb: float = 4.5,
        max_pages: int | None = None,
        decode_headroom_pages: int = 0,
        recompute_cost_per_token: int = 4,
        cost_gate_enabled: bool = True,
        enable_cuda_graph: bool = True,
        cuda_graph_buckets: tuple[int, ...] | list[int] | None = None,
        prefill_graph_buckets: tuple[int, ...] | list[int] = (),
        enable_mixed_batch: bool = True,
        enable_overlap: bool = True,
        draft_model: Any | None = None,
        draft_budget_planner: Any | None = None,
        draft_verify_mode: str = "compact",
        draft_kv_update: str = "all",
        draft_graph_mode: str = "split",
        spec_burst_steps: int = 1,
    ) -> None:
        burst_steps_int = int(spec_burst_steps)
        if not 1 <= burst_steps_int <= 16:
            raise ValueError(
                f"spec_burst_steps must be in 1..16, got {spec_burst_steps}"
            )
        if draft_verify_mode not in {"cap-accept", "compact"}:
            raise ValueError(
                f"draft_verify_mode must be 'cap-accept' or 'compact', got {draft_verify_mode!r}"
            )
        if draft_kv_update not in {"all", "last"}:
            raise ValueError(
                f"draft_kv_update must be 'all' or 'last', got {draft_kv_update!r}"
            )
        if draft_graph_mode not in ("single", "split"):
            raise ValueError("draft_graph_mode must be 'single' or 'split'")
        if draft_graph_mode == "single" and (
            draft_model is None or not enable_cuda_graph or draft_verify_mode != "compact"
        ):
            raise ValueError("single draft graph requires CUDA graphs and a compact draft model")
        self.draft_graph_mode = draft_graph_mode
        if draft_budget_planner is not None:
            if not callable(getattr(draft_budget_planner, "plan_batch_budget", None)):
                raise ValueError(
                    "draft_budget_planner must provide a callable plan_batch_budget"
                )
            if draft_model is None:
                raise ValueError("draft_budget_planner requires draft_model")
        if draft_model is None and draft_verify_mode != "compact":
            raise ValueError(
                f"draft_verify_mode={draft_verify_mode!r} requires draft_model"
            )
        if draft_model is None and draft_kv_update != "all":
            raise ValueError(
                f"draft_kv_update={draft_kv_update!r} requires draft_model"
            )
        self.model = model
        self.draft_model = draft_model
        self.draft_budget_planner = draft_budget_planner
        self.draft_verify_mode = draft_verify_mode
        self.draft_kv_update = draft_kv_update
        self.spec_burst_steps = burst_steps_int
        self.parallel: ParallelStrategy = parallel if parallel is not None else SingleGPU()
        if attention is None:
            attention = (
                AdaLLMFP8AttentionAdapter() if getattr(model, "is_nvfp4", False)
                else FlashInferAttentionAdapter()
            )
        self.attention = attention
        self.cache = cache
        self.max_batch = int(max_batch)
        self.max_seq_len = int(max_seq_len)
        self.max_prefill_tokens = int(max_prefill_tokens)
        self.page_size = int(page_size)
        self.vram_budget_gb = float(vram_budget_gb)
        self.max_pages = None if max_pages is None else int(max_pages)
        self.decode_headroom_pages = int(decode_headroom_pages)
        self.recompute_cost_per_token = int(recompute_cost_per_token)
        self.cost_gate_enabled = bool(cost_gate_enabled)
        self.enable_cuda_graph = bool(enable_cuda_graph)
        self.cuda_graph_buckets = cuda_graph_buckets
        self.prefill_graph_buckets = tuple(prefill_graph_buckets)
        self.enable_mixed_batch = bool(enable_mixed_batch)
        self.enable_overlap = bool(enable_overlap)
        if draft_model is not None and self.cuda_graph_buckets is None:
            default_buckets = tuple(range(1, min(self.max_batch, 4) + 1))
            self.cuda_graph_buckets = default_buckets or (self.max_batch,)

    def _validate_draft_model(self, draft_model: Any) -> None:
        if self.parallel.mesh.world_size != 1:
            raise ValueError(
                "DSpark draft_model Phase 1 requires a single-GPU parallel strategy "
                f"(world_size=1), got world_size={self.parallel.mesh.world_size}"
            )
        for attr in _DRAFT_REQUIRED_ATTRS:
            if not hasattr(draft_model, attr):
                raise ValueError(f"draft model missing required attribute '{attr}'")
        for attr in (
            "estimate_weight_bytes",
            "kv_bytes_per_token",
            "load_weights",
            "attach_shared_modules",
        ):
            if not callable(getattr(draft_model, attr)):
                raise ValueError(f"draft model attribute '{attr}' must be callable")

        cfg = self.model.config
        dcfg = draft_model.config
        if not hasattr(dcfg, "num_hidden_layers"):
            raise ValueError("draft config missing required field 'num_hidden_layers'")
        if int(dcfg.num_hidden_layers) <= 0:
            raise ValueError(
                f"draft config num_hidden_layers must be > 0, got {dcfg.num_hidden_layers}"
            )
        for field in ("hidden_size", "vocab_size"):
            if not hasattr(dcfg, field):
                raise ValueError(f"draft config missing required field '{field}'")
            actual = int(getattr(dcfg, field))
            expected = int(getattr(cfg, field))
            if actual != expected:
                raise ValueError(
                    f"draft {field} ({actual}) does not match target {field} ({expected})"
                )

        try:
            layer_ids = tuple(int(x) for x in draft_model.target_layer_ids)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"draft target_layer_ids must be an iterable of integers: {draft_model.target_layer_ids!r}"
            ) from exc
        if not layer_ids:
            raise ValueError("draft target_layer_ids must not be empty")
        num_target_layers = int(cfg.num_hidden_layers)
        for layer_id in layer_ids:
            if layer_id < 0 or layer_id >= num_target_layers:
                raise ValueError(
                    f"draft target_layer_ids entry {layer_id} is out of range for "
                    f"target num_hidden_layers={num_target_layers}"
                )

        for field in ("num_attention_heads", "num_key_value_heads", "head_dim"):
            if not hasattr(dcfg, field):
                raise ValueError(f"draft config missing required field '{field}'")
            actual = int(getattr(dcfg, field))
            expected = int(getattr(cfg, field))
            if actual != expected:
                raise ValueError(
                    f"draft {field} ({actual}) does not match target {field} ({expected})"
                )

        try:
            verify_width = int(draft_model.verify_width)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"draft verify_width must be an integer, got {draft_model.verify_width!r}"
            ) from exc
        if verify_width < 2:
            raise ValueError(f"draft verify_width must be >= 2, got {verify_width}")

        draft_device = getattr(draft_model, "device", None)
        if draft_device is not None:
            draft_dev = canonical_device(draft_device)
            target_dev = canonical_device(self.model.device)
            if draft_dev.type != "cpu" and draft_dev != target_dev:
                raise ValueError(
                    f"draft device ({draft_dev}) does not match target device ({target_dev})"
                )

    def _validate_pre_initialized_attention(
        self,
        *,
        required_max_pages: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> None:
        attn = self.attention
        if not getattr(attn, "_initialized", False):
            return
        if getattr(attn, "_max_batch", 0) < self.max_batch:
            raise ValueError(
                f"pre-initialized attention max_batch ({attn._max_batch}) < {self.max_batch}"
            )
        if getattr(attn, "_max_pages", 0) < required_max_pages:
            raise ValueError(
                f"pre-initialized attention max_pages ({attn._max_pages}) < {required_max_pages}"
            )
        if getattr(attn, "max_total_num_rows", 0) < self.max_prefill_tokens:
            raise ValueError(
                f"pre-initialized attention max_total_num_rows ({attn.max_total_num_rows}) < {self.max_prefill_tokens}"
            )
        if getattr(attn, "_page_size", None) not in (None, self.page_size):
            raise ValueError(
                f"pre-initialized attention page_size ({attn._page_size}) != {self.page_size}"
            )
        if getattr(attn, "_num_qo_heads", None) not in (None, num_qo_heads):
            raise ValueError(
                f"pre-initialized attention num_qo_heads ({attn._num_qo_heads}) != {num_qo_heads}"
            )
        if getattr(attn, "_num_kv_heads", None) not in (None, num_kv_heads):
            raise ValueError(
                f"pre-initialized attention num_kv_heads ({attn._num_kv_heads}) != {num_kv_heads}"
            )
        if getattr(attn, "_head_dim", None) not in (None, head_dim):
            raise ValueError(
                f"pre-initialized attention head_dim ({attn._head_dim}) != {head_dim}"
            )
        if getattr(attn, "dtype", self.model.dtype) != self.model.dtype:
            raise ValueError(
                f"pre-initialized attention dtype ({attn.dtype}) != {self.model.dtype}"
            )

    def build(self) -> Engine:
        """Validates contracts & VRAM budget, freezes `RuntimeConfig`, and builds `Engine`."""
        build_started = time.perf_counter()
        log.debug(
            "builder start: model=%s device=%s dtype=%s max_batch=%d max_seq_len=%d "
            "page_size=%d max_prefill_tokens=%d vram_budget=%.2f GiB enable_cuda_graph=%s enable_overlap=%s",
            getattr(self.model, "model_path", "?"),
            getattr(self.model, "device", "?"),
            getattr(self.model, "dtype", "?"),
            self.max_batch,
            self.max_seq_len,
            self.page_size,
            self.max_prefill_tokens,
            self.vram_budget_gb,
            self.enable_cuda_graph,
            self.enable_overlap,
        )
        # 1. Scalar & adapter capability checks
        if self.max_batch < 1 or self.max_seq_len < 1 or self.max_prefill_tokens < 1:
            raise ValueError("max_batch, max_seq_len, and max_prefill_tokens must be >= 1")
        if self.page_size < 1:
            raise ValueError(f"page_size must be >= 1, got {self.page_size}")
        draft_model = self.draft_model
        verify_width = 1
        if draft_model is not None:
            self._validate_draft_model(draft_model)
            if self.enable_overlap and not callable(
                getattr(self.attention, "prepare_verify_device", None)
            ):
                raise ValueError(
                    "DSpark overlap requires attention adapter with device metadata support"
                )
            verify_width = int(draft_model.verify_width)
        max_tokens = max(self.max_prefill_tokens, self.max_batch * verify_width)
        prefill_graph_buckets = self.prefill_graph_buckets if self.enable_cuda_graph else ()
        if prefill_graph_buckets:
            if any(
                not isinstance(bucket, int) or not 1 <= bucket <= max_tokens
                for bucket in prefill_graph_buckets
            ):
                raise ValueError(f"prefill graph buckets must be integers in [1, {max_tokens}]")
            if (
                self.parallel.mesh.world_size != 1
                or self.model.device.type != "cuda"
                or not callable(getattr(self.model, "capture_prefill_graphs", None))
                or not callable(getattr(self.model, "forward_step_prefill_graph", None))
            ):
                raise ValueError("prefill graph buckets require a supported single-GPU CUDA model")
            if draft_model is not None and not callable(getattr(draft_model, "write_prefill_kv", None)):
                raise ValueError("prefill graphs require draft_model.write_prefill_kv")
            prefill_graph_buckets = tuple(sorted(set(prefill_graph_buckets)))

        supported_ps = getattr(self.attention, "supported_page_sizes", ())
        if self.page_size not in supported_ps:
            raise ValueError(
                f"page_size {self.page_size} is unsupported by {type(self.attention).__name__}; "
                f"supported={supported_ps}"
            )

        if self.vram_budget_gb <= 0.0 or self.vram_budget_gb > _SAFE_4060_TOTAL_BUDGET_GB:
            raise ValueError(
                f"vram_budget_gb={self.vram_budget_gb} exceeds safe RTX 4060 budget "
                f"(0 < budget <= {_SAFE_4060_TOTAL_BUDGET_GB} GB)"
            )

        # 2. Static SyncRule deadlock & SkipWhenGroupIdle check
        sync_rule = self.parallel.export_sync_rule()
        validate_sync_rule(sync_rule, mesh=self.parallel.mesh)
        local_sync_rule = local_rank_sync_rule(sync_rule, self.parallel.mesh)

        # 3. Compute exact memory footprint & page count against RTX 4060 budget
        cfg = self.model.config
        tp_size = self.parallel.mesh.tp_size
        if cfg.num_attention_heads % tp_size != 0 or cfg.num_key_value_heads % tp_size != 0:
            raise ValueError(
                f"model attention heads ({cfg.num_attention_heads}, {cfg.num_key_value_heads}) "
                f"not divisible by tp={tp_size}"
            )
        local_qo_heads = cfg.num_attention_heads // tp_size
        local_kv_heads = cfg.num_key_value_heads // tp_size
        max_pages_per_req = (self.max_seq_len + self.page_size - 1) // self.page_size
        if draft_model is not None:
            # Sync decode reserves committed_len + W; overlap also reserves the deferred
            # successor's worst-case upper bound (committed_len + 2W).
            slack = (2 if self.enable_overlap else 1) * verify_width
            max_pages_per_req = (
                self.max_seq_len + slack - 1 + self.page_size - 1
            ) // self.page_size
        ada_attention = self.attention if isinstance(self.attention, AdaLLMFP8AttentionAdapter) else None
        kv_dtype = ada_attention.kv_dtype if ada_attention is not None else self.model.dtype
        kv_dtype_bytes = torch.empty((), dtype=kv_dtype).element_size()

        bytes_per_page = (
            cfg.num_hidden_layers
            * 2
            * self.page_size
            * local_kv_heads
            * cfg.head_dim
            * kv_dtype_bytes
        )
        weight_bytes = int(self.model.estimate_weight_bytes(self.parallel))
        attn_ws_bytes = (
            ada_attention.estimate_workspace_bytes(self.max_batch, local_qo_heads, cfg.head_dim)
            if ada_attention is not None else int(getattr(self.attention, "workspace_bytes", 0))
        )
        ws_bytes = attn_ws_bytes + _EXTRA_WORKSPACE_OVERHEAD_BYTES
        draft_weight_bytes = 0
        draft_kv_bytes_per_page = 0
        if draft_model is not None:
            draft_weight_bytes = int(draft_model.estimate_weight_bytes())
            draft_kv_bytes_per_page = int(draft_model.kv_bytes_per_token()) * self.page_size
        total_weight_bytes = weight_bytes + draft_weight_bytes
        total_bytes_per_page = bytes_per_page + draft_kv_bytes_per_page

        total_budget_bytes = int(self.vram_budget_gb * _GIB)
        kv_ws_limit = min(
            _SAFE_KV_WORKSPACE_CEILING_BYTES, total_budget_bytes - total_weight_bytes
        )
        if kv_ws_limit <= ws_bytes:
            raise ValueError(
                f"vram_budget_gb={self.vram_budget_gb} ({total_budget_bytes} B) cannot fit "
                f"target+draft weights ({total_weight_bytes} B) + workspace ({ws_bytes} B)"
            )

        max_affordable_pages = (kv_ws_limit - ws_bytes) // total_bytes_per_page
        if self.max_pages is None:
            if max_affordable_pages < max_pages_per_req:
                raise ValueError(
                    f"VRAM budget allows only {max_affordable_pages} pages, fewer than "
                    f"max_pages_per_req={max_pages_per_req}"
                )
            default_cap = max(512, 2 * max_pages_per_req)
            num_pages = min(self.max_batch * max_pages_per_req, max_affordable_pages, default_cap)
        else:
            if self.max_pages < 1:
                raise ValueError(f"max_pages must be >= 1, got {self.max_pages}")
            num_pages = self.max_pages

        est_kv_bytes = num_pages * total_bytes_per_page
        kv_bytes_per_token = bytes_per_page // self.page_size
        kv_capacity_tokens = num_pages * self.page_size
        padded_req_tokens = max_pages_per_req * self.page_size
        log.debug(
            "KV cache geometry: layers=%d kv_heads=%d(local) head_dim=%d dtype=%s (%d B/elem) "
            "page_size=%d -> bytes_per_token=%s (%d B), bytes_per_page=%s (%d B)",
            cfg.num_hidden_layers,
            local_kv_heads,
            cfg.head_dim,
            kv_dtype,
            kv_dtype_bytes,
            self.page_size,
            format_bytes(kv_bytes_per_token),
            kv_bytes_per_token,
            format_bytes(bytes_per_page),
            bytes_per_page,
        )
        log.debug(
            "KV cache capacity: pages=%d -> max_tokens=%d (%d tokens/page); "
            "per_request_limit=%d tokens (padded=%d, %d pages); "
            "max_affordable_pages=%d (~%d tokens under budget=%s); "
            "max_concurrent_full_context_requests=%d",
            num_pages,
            kv_capacity_tokens,
            self.page_size,
            self.max_seq_len,
            padded_req_tokens,
            max_pages_per_req,
            max_affordable_pages,
            max_affordable_pages * self.page_size,
            format_bytes(total_budget_bytes),
            num_pages // max_pages_per_req,
        )
        log.debug(
            "VRAM plan: total_budget=%s weights=%s (target %s + draft %s) workspace=%s "
            "kv_pool=%s sum=%s headroom=%s",
            format_bytes(total_budget_bytes),
            format_bytes(total_weight_bytes),
            format_bytes(weight_bytes),
            format_bytes(draft_weight_bytes),
            format_bytes(ws_bytes),
            format_bytes(est_kv_bytes),
            format_bytes(total_weight_bytes + est_kv_bytes + ws_bytes),
            format_bytes(total_budget_bytes - total_weight_bytes - est_kv_bytes - ws_bytes),
        )
        if est_kv_bytes + ws_bytes > _SAFE_KV_WORKSPACE_CEILING_BYTES:
            raise ValueError(
                f"estimated target+draft KV + workspace ({(est_kv_bytes + ws_bytes) / _GIB:.2f} GiB) "
                f"exceeds 4.5 GiB RTX 4060 ceiling"
            )
        if total_weight_bytes + est_kv_bytes + ws_bytes > total_budget_bytes:
            raise ValueError(
                f"estimated total VRAM ({(total_weight_bytes + est_kv_bytes + ws_bytes) / _GIB:.2f} GiB) "
                f"exceeds vram_budget_gb={self.vram_budget_gb}"
            )

        # 4. Freeze PlanLayout & RuntimeConfig and initialize PlanRing
        max_page_updates = self.max_batch * max_pages_per_req
        layout = PlanLayoutSpec.new_core(
            layout_id=1,
            max_batch=self.max_batch,
            max_tokens=max_tokens,
            max_page_updates=max_page_updates,
            max_state_ops=0,
        )
        state_specs = self.model.state_specs(
            page_size=self.page_size,
            num_pages=num_pages,
            parallel=self.parallel,
            **({"kv_dtype": kv_dtype} if ada_attention is not None else {}),
        )
        runtime_config = RuntimeConfigSpec(
            layout=layout,
            max_prefill_tokens=self.max_prefill_tokens,
            # One independent prefill may be submitted behind an in-flight decode.
            max_in_flight=2 if (
                draft_model is not None and prefill_graph_buckets
                and self.enable_overlap and self.enable_mixed_batch
            ) else 1,
            decode_headroom_pages=self.decode_headroom_pages,
            recompute_cost_per_token=self.recompute_cost_per_token,
            cost_gate_enabled=self.cost_gate_enabled,
            states=state_specs,
            sync_rule=local_sync_rule,
            runtime_generation=1,
            decode_verify_width=verify_width,
        )
        plan_ring = PlanRing(layout)

        # 5. Load target weights + allocate target KV, then draft weights + draft KV;
        # finally configure adapters and capture CUDA graphs.
        required_attn_max_pages = max(num_pages, self.max_batch * max_pages_per_req)
        self._validate_pre_initialized_attention(
            required_max_pages=required_attn_max_pages,
            num_qo_heads=local_qo_heads,
            num_kv_heads=local_kv_heads,
            head_dim=cfg.head_dim,
        )
        device = self.model.device

        set_activity("loading model weights", watch=True)
        weight_load_started = time.perf_counter()
        self.model.load_weights(self.parallel, device=device, dtype=self.model.dtype)
        weight_load_elapsed = time.perf_counter() - weight_load_started
        clear_activity()
        if hasattr(self.model, "allocate_scratch"):
            self.model.allocate_scratch(max_tokens)

        # Target weight + target KV are fully allocated before draft weights+KV load.
        kv_pool = KVPool(
            num_layers=cfg.num_hidden_layers,
            num_kv_heads=local_kv_heads,
            head_dim=cfg.head_dim,
            num_pages=num_pages,
            page_size=self.page_size,
            max_batch=self.max_batch,
            max_pages_per_req=max_pages_per_req,
            dtype=kv_dtype,
            device=device,
        )

        if draft_model is not None:
            set_activity("loading draft model weights", watch=True)
            draft_model.load_weights(device=device, dtype=torch.bfloat16)
            draft_model.attach_shared_modules(self.model.embed_tokens, self.model.lm_head)
            clear_activity()

        draft_kv_pool: KVPool | None = None
        if draft_model is not None:
            draft_cfg = draft_model.config
            draft_kv_pool = KVPool(
                num_layers=int(draft_cfg.num_hidden_layers),
                num_kv_heads=int(draft_cfg.num_key_value_heads),
                head_dim=int(draft_cfg.head_dim),
                num_pages=num_pages,
                page_size=self.page_size,
                max_batch=self.max_batch,
                max_pages_per_req=max_pages_per_req,
                dtype=torch.bfloat16,
                device=device,
            )
            expected_draft_cache = (
                int(draft_cfg.num_hidden_layers),
                num_pages + 1,
                2,
                self.page_size,
                int(draft_cfg.num_key_value_heads),
                int(draft_cfg.head_dim),
            )
            if tuple(draft_kv_pool.kv_cache.shape) != expected_draft_cache:
                raise ValueError(
                    f"draft KV cache shape {tuple(draft_kv_pool.kv_cache.shape)} "
                    f"!= expected {expected_draft_cache}"
                )
            if tuple(draft_kv_pool.page_table_gpu.shape) != tuple(
                kv_pool.page_table_gpu.shape
            ):
                raise ValueError(
                    f"draft page_table shape {tuple(draft_kv_pool.page_table_gpu.shape)} "
                    f"!= target {tuple(kv_pool.page_table_gpu.shape)}"
                )
            draft_kv_pool.page_table_gpu = kv_pool.page_table_gpu
        draft_pool_bytes = draft_kv_pool.vram_bytes if draft_kv_pool is not None else 0
        combined_kv_bytes = kv_pool.vram_bytes + draft_pool_bytes
        if combined_kv_bytes + ws_bytes > _SAFE_KV_WORKSPACE_CEILING_BYTES:
            raise ValueError(
                f"KVPool + draft KVPool + workspace ({(combined_kv_bytes + ws_bytes) / _GIB:.2f} GiB) "
                f"exceeds 4.5 GiB ceiling"
            )
        if total_weight_bytes + combined_kv_bytes + ws_bytes > total_budget_bytes:
            raise ValueError(
                f"weights + KVPool + draft KVPool + workspace "
                f"({(total_weight_bytes + combined_kv_bytes + ws_bytes) / _GIB:.2f} GiB) "
                f"exceeds vram_budget_gb={self.vram_budget_gb}"
            )
        info_kv = cuda_memory(device)
        total_vram = int(info_kv["total"]) if info_kv else total_budget_bytes
        kv_pct = 100.0 * kv_pool.vram_bytes / max(1, total_vram)
        log.info(
            "KV cache: %s (%.1f%% of GPU VRAM) | %d pages x %d = %d tokens (%s/token) | "
            "max %d tokens/request | budget max %d pages (%d tokens) | VRAM %s",
            format_bytes(kv_pool.vram_bytes),
            kv_pct,
            num_pages,
            self.page_size,
            kv_capacity_tokens,
            format_bytes(kv_bytes_per_token),
            self.max_seq_len,
            max_affordable_pages,
            max_affordable_pages * self.page_size,
            format_vram(info_kv),
        )
        if draft_model is not None:
            log.info(
                "DSpark draft: weights=%s, KV=%s, verify_width=%d | VRAM %s",
                format_bytes(draft_weight_bytes),
                format_bytes(draft_pool_bytes),
                verify_width,
                format_vram(cuda_memory(device)),
            )

        if hasattr(self.attention, "configure") and not getattr(
            self.attention, "_initialized", False
        ):
            self.attention.configure(
                max_batch=self.max_batch,
                max_pages=required_attn_max_pages + self.max_batch,
                num_qo_heads=local_qo_heads,
                num_kv_heads=local_kv_heads,
                head_dim=cfg.head_dim,
                page_size=self.page_size,
                max_total_num_rows=max_tokens,
                dtype=self.model.dtype,
                device=device,
            )

        kv_store = KVStoreAdapter(
            rope_theta=cfg.rope_theta,
            interleave=False,
            max_batch=self.max_batch,
            max_tokens=max_tokens,
            max_pages_per_req=max_pages_per_req,
            device=device,
            kv_dtype=kv_dtype,
        )
        # A metadata resize after capture would leave CUDA graphs referencing freed buffers.
        kv_store.metadata.ensure_capacity(
            self.max_batch, required_attn_max_pages + self.max_batch, max_tokens + 1, device
        )
        if ada_attention is not None:
            ada_attention.bind_kv_metadata(kv_store.metadata)
        sampler = SamplerAdapter(max_batch=self.max_batch, device=device)

        spec_runner: DSparkRunner | None = None
        if draft_model is not None:
            assert draft_kv_pool is not None
            model_eos = getattr(self.model, "eos_token_ids", None)
            if model_eos is None:
                model_eos = (int(self.model.config.eos_token_id),)
            spec_runner = DSparkRunner(
                target_model=self.model,
                draft_model=draft_model,
                target_kv_pool=kv_pool,
                draft_kv_pool=draft_kv_pool,
                target_attention=self.attention,
                target_kv_store=kv_store,
                eos_token_ids=frozenset(int(t) for t in model_eos),
                budget_planner=self.draft_budget_planner,
                verify_mode=self.draft_verify_mode,
                draft_kv_update=self.draft_kv_update,
                single_graph=self.draft_graph_mode == "single",
            )
        if device.type == "cuda":
            torch.cuda.empty_cache()
        reserved_before_capture = torch.cuda.memory_reserved(device)
        executor = Executor(
            runtime_config=runtime_config,
            plan_ring=plan_ring,
            kv_pool=kv_pool,
            model=self.model,
            attention=self.attention,
            kv_store=kv_store,
            sampler=sampler,
            enable_cuda_graph=self.enable_cuda_graph,
            cuda_graph_buckets=self.cuda_graph_buckets,
            prefill_graph_buckets=prefill_graph_buckets,
            enable_mixed_batch=self.enable_mixed_batch and self.parallel.mesh.world_size == 1,
            enable_overlap=self.enable_overlap,
            spec_runner=spec_runner,
            max_seq_len=self.max_seq_len if draft_model is not None else None,
            spec_burst_steps=self.spec_burst_steps,
        )
        reserved_after_capture = torch.cuda.memory_reserved(device)
        capture_bytes = max(0, reserved_after_capture - reserved_before_capture)
        if prefill_graph_buckets or (draft_model is not None and self.enable_cuda_graph):
            torch.cuda.empty_cache()
        if prefill_graph_buckets or (draft_model is not None and self.enable_cuda_graph):
            graph_workspace = combined_kv_bytes + ws_bytes + capture_bytes
            if (
                graph_workspace > _SAFE_KV_WORKSPACE_CEILING_BYTES
                or total_weight_bytes + graph_workspace > total_budget_bytes
            ):
                raise ValueError(
                    f"CUDA graph capture reserved {capture_bytes / _GIB:.2f} GiB, "
                    "exceeding the remaining VRAM budget"
                )
        if device.type == "cuda":
            torch.cuda.empty_cache()
        decode_buckets = sorted(int(b) for b in getattr(executor, "_decode_graphs", {}).keys())
        spec_buckets = list(getattr(executor, "_spec_graph_buckets", ()))
        prefill_buckets = [
            int(graph.input_ids.numel()) for graph in getattr(executor, "_prefill_graphs", ())
        ]
        info_graph = cuda_memory(device)
        graph_pct = 100.0 * capture_bytes / max(1, total_vram)
        log.info(
            "CUDA graphs: decode=%s spec=%s prefill=%s | extra %s (%.1f%% of GPU VRAM) | build %.2fs | VRAM %s",
            decode_buckets,
            spec_buckets,
            prefill_buckets,
            format_bytes(capture_bytes),
            graph_pct,
            time.perf_counter() - build_started,
            format_vram(info_graph),
        )
        model_path = getattr(self.model, "model_path", None)
        return Engine(executor, model_path=str(model_path) if model_path is not None else None)
