"""Startup builder (`EngineBuilder`) and public inference `Engine`."""

from __future__ import annotations

from collections import deque
from typing import Any

import torch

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
from finfer.specs import PlanLayoutSpec, RuntimeConfigSpec

_GIB: int = 1024 ** 3
_SAFE_4060_TOTAL_BUDGET_GB: float = 5.5
_SAFE_KV_WORKSPACE_CEILING_BYTES: int = int(4.5 * _GIB)
_EXTRA_WORKSPACE_OVERHEAD_BYTES: int = 72 * 1024 * 1024  # metadata + staging + scratch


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

    def run_until_done(self, *, overlap: bool = False) -> None:
        self.executor.run_until_done(overlap=overlap)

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
        self.executor._decode_graphs.clear()
        self.executor._graph_input_ids.clear()
        self.executor._graph_logits.clear()
        self.executor._graph_pool = None
        self.executor.kv_pool.kv_cache = torch.empty(0)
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
    ) -> None:
        self.model = model
        self.parallel: ParallelStrategy = parallel if parallel is not None else SingleGPU()
        self.attention: AttentionAdapter = (
            attention if attention is not None else FlashInferAttentionAdapter()
        )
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
        # 1. Scalar & adapter capability checks
        if self.max_batch < 1 or self.max_seq_len < 1 or self.max_prefill_tokens < 1:
            raise ValueError("max_batch, max_seq_len, and max_prefill_tokens must be >= 1")
        if self.page_size < 1:
            raise ValueError(f"page_size must be >= 1, got {self.page_size}")
        max_tokens = max(self.max_prefill_tokens, self.max_batch)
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

        bytes_per_page = (
            cfg.num_hidden_layers
            * 2
            * self.page_size
            * local_kv_heads
            * cfg.head_dim
            * self.model.dtype_bytes
        )
        weight_bytes = int(self.model.estimate_weight_bytes(self.parallel))
        attn_ws_bytes = int(getattr(self.attention, "workspace_bytes", 0))
        ws_bytes = attn_ws_bytes + _EXTRA_WORKSPACE_OVERHEAD_BYTES

        total_budget_bytes = int(self.vram_budget_gb * _GIB)
        kv_ws_limit = min(_SAFE_KV_WORKSPACE_CEILING_BYTES, total_budget_bytes - weight_bytes)
        if kv_ws_limit <= ws_bytes:
            raise ValueError(
                f"vram_budget_gb={self.vram_budget_gb} ({total_budget_bytes} B) cannot fit "
                f"weights ({weight_bytes} B) + workspace ({ws_bytes} B)"
            )

        max_affordable_pages = (kv_ws_limit - ws_bytes) // bytes_per_page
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

        est_kv_bytes = num_pages * bytes_per_page
        if est_kv_bytes + ws_bytes > _SAFE_KV_WORKSPACE_CEILING_BYTES:
            raise ValueError(
                f"estimated KV + workspace ({(est_kv_bytes + ws_bytes) / _GIB:.2f} GiB) "
                f"exceeds 4.5 GiB RTX 4060 ceiling"
            )
        if weight_bytes + est_kv_bytes + ws_bytes > total_budget_bytes:
            raise ValueError(
                f"estimated total VRAM ({(weight_bytes + est_kv_bytes + ws_bytes) / _GIB:.2f} GiB) "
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
        )
        runtime_config = RuntimeConfigSpec(
            layout=layout,
            max_prefill_tokens=self.max_prefill_tokens,
            max_in_flight=1,
            decode_headroom_pages=self.decode_headroom_pages,
            recompute_cost_per_token=self.recompute_cost_per_token,
            cost_gate_enabled=self.cost_gate_enabled,
            states=state_specs,
            sync_rule=local_sync_rule,
            runtime_generation=1,
        )
        plan_ring = PlanRing(layout)

        # 5. Allocate GPU KVPool, configure adapters, verify exact KVPool.vram_bytes, load weights
        required_attn_max_pages = max(num_pages, self.max_batch * max_pages_per_req)
        self._validate_pre_initialized_attention(
            required_max_pages=required_attn_max_pages,
            num_qo_heads=local_qo_heads,
            num_kv_heads=local_kv_heads,
            head_dim=cfg.head_dim,
        )

        device = self.model.device
        kv_pool = KVPool(
            num_layers=cfg.num_hidden_layers,
            num_kv_heads=local_kv_heads,
            head_dim=cfg.head_dim,
            num_pages=num_pages,
            page_size=self.page_size,
            max_batch=self.max_batch,
            max_pages_per_req=max_pages_per_req,
            dtype=self.model.dtype,
            device=device,
        )

        if kv_pool.vram_bytes + ws_bytes > _SAFE_KV_WORKSPACE_CEILING_BYTES:
            raise ValueError(
                f"KVPool + workspace ({(kv_pool.vram_bytes + ws_bytes) / _GIB:.2f} GiB) "
                f"exceeds 4.5 GiB ceiling"
            )
        if weight_bytes + kv_pool.vram_bytes + ws_bytes > total_budget_bytes:
            raise ValueError(
                f"weights + KVPool + workspace ({(weight_bytes + kv_pool.vram_bytes + ws_bytes) / _GIB:.2f} GiB) "
                f"exceeds vram_budget_gb={self.vram_budget_gb}"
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
        )
        sampler = SamplerAdapter(max_batch=self.max_batch, device=device)

        self.model.load_weights(self.parallel, device=device, dtype=self.model.dtype)
        if hasattr(self.model, "allocate_scratch"):
            self.model.allocate_scratch(max_tokens)

        if prefill_graph_buckets:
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
        )
        if prefill_graph_buckets:
            torch.cuda.empty_cache()
            capture_bytes = max(0, torch.cuda.memory_reserved(device) - reserved_before_capture)
            graph_workspace = kv_pool.vram_bytes + ws_bytes + capture_bytes
            if (
                graph_workspace > _SAFE_KV_WORKSPACE_CEILING_BYTES
                or weight_bytes + graph_workspace > total_budget_bytes
            ):
                raise ValueError(
                    f"CUDA graph capture reserved {capture_bytes / _GIB:.2f} GiB, "
                    "exceeding the remaining VRAM budget"
                )
        model_path = getattr(self.model, "model_path", None)
        return Engine(executor, model_path=str(model_path) if model_path is not None else None)
