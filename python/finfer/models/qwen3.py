"""Declarative Qwen3 model assembly and safetensors loader for FInfer V2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

from finfer.adapters.linear_torch import TorchLinearAdapter
from finfer.adapters.norm import NormAdapter
from finfer.parallel.single_gpu import SingleGPU
from finfer.runtime.kv_pool import KVPool
from finfer.runtime.plan_ring import PlanView
from finfer.specs import (
    ModelConfig,
    PagedStorageSpec,
    PrefixReusePolicy,
    RollbackPolicy,
    StateKind,
    StateSpec,
)

if TYPE_CHECKING:
    from finfer.adapters.base import AttentionAdapter, KVStoreAdapterProtocol
    from finfer.parallel.base import ParallelStrategy

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def canonical_device(device: str | torch.device) -> torch.device:
    """Normalizes ``cuda`` to ``cuda:<current_device>`` so device equality checks match."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


class _Qwen3Layer(nn.Module):
    """Single Qwen3 transformer block bound to thin adapters and ParallelStrategy."""

    def __init__(
        self,
        *,
        input_layernorm_weight: torch.Tensor,
        post_attention_layernorm_weight: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        q_proj: nn.Module,
        k_proj: nn.Module,
        v_proj: nn.Module,
        o_proj: nn.Module,
        gate_proj: nn.Module,
        up_proj: nn.Module,
        down_proj: nn.Module,
    ) -> None:
        super().__init__()
        self.register_buffer("input_layernorm_weight", input_layernorm_weight, persistent=False)
        self.register_buffer(
            "post_attention_layernorm_weight", post_attention_layernorm_weight, persistent=False
        )
        self.register_buffer("q_norm_weight", q_norm_weight, persistent=False)
        self.register_buffer("k_norm_weight", k_norm_weight, persistent=False)
        self.q_proj = q_proj
        self.k_proj = k_proj
        self.v_proj = v_proj
        self.o_proj = o_proj
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj


class Qwen3:
    """Declarative Qwen3 model owning config, sharded weights, and forward step execution."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        dtype: torch.dtype | None = None,
        device: str | torch.device = "cuda",
        norm_adapter: NormAdapter | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        config_file = self.model_path / "config.json"
        if not config_file.is_file():
            raise FileNotFoundError(f"Qwen3 config.json not found at {config_file}")

        raw: dict[str, Any] = json.loads(config_file.read_text(encoding="utf-8"))
        hidden_size = int(raw["hidden_size"])
        num_attention_heads = int(raw["num_attention_heads"])
        head_dim = int(raw.get("head_dim", hidden_size // num_attention_heads))
        dtype_name = str(raw.get("torch_dtype", "bfloat16"))

        self.config = ModelConfig(
            model_type=str(raw.get("model_type", "qwen3")),
            hidden_size=hidden_size,
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=num_attention_heads,
            num_key_value_heads=int(raw["num_key_value_heads"]),
            head_dim=head_dim,
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 1_000_000.0)),
            vocab_size=int(raw["vocab_size"]),
            max_position_embeddings=int(raw.get("max_position_embeddings", 40960)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", True)),
            dtype=dtype_name,
            bos_token_id=int(raw.get("bos_token_id", 151643)),
            eos_token_id=int(
                raw["eos_token_id"][0]
                if isinstance(raw.get("eos_token_id"), list)
                else raw.get("eos_token_id", 151645)
            ),
            attention_bias=bool(raw.get("attention_bias", False)),
        )

        self.eos_token_ids: tuple[int, ...] = self._load_eos_token_ids(raw)
        self.dtype: torch.dtype = dtype if dtype is not None else _DTYPE_MAP[dtype_name.lower()]
        self.device: torch.device = canonical_device(device)
        self.norm_adapter: NormAdapter = norm_adapter if norm_adapter is not None else NormAdapter()

        self._weights_loaded = False
        self.num_qo_heads = self.config.num_attention_heads
        self.num_kv_heads = self.config.num_key_value_heads
        self.head_dim = self.config.head_dim

        self.embed_tokens: torch.Tensor | None = None
        self.final_norm_weight: torch.Tensor | None = None
        self.lm_head: nn.Module | None = None
        self.layers: list[_Qwen3Layer] = []

        # Pre-allocated scratch buffers grown lazily if needed during warmup.
        self._input_ids_buf: torch.Tensor | None = None
        self._attn_out_buf: torch.Tensor | None = None

    def _load_eos_token_ids(self, raw_cfg: dict[str, Any]) -> tuple[int, ...]:
        gen_cfg_path = self.model_path / "generation_config.json"
        if gen_cfg_path.is_file():
            gen_raw = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
            eos = gen_raw.get("eos_token_id")
            if isinstance(eos, list) and eos:
                return tuple(int(x) for x in eos)
            if isinstance(eos, int):
                return (int(eos),)
        raw_eos = raw_cfg.get("eos_token_id", self.config.eos_token_id)
        if isinstance(raw_eos, list) and raw_eos:
            return tuple(int(x) for x in raw_eos)
        return (int(raw_eos),)

    @property
    def dtype_bytes(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()

    def state_specs(
        self,
        page_size: int,
        num_pages: int,
        parallel: ParallelStrategy | None = None,
    ) -> list[StateSpec]:
        """Returns the single `AppendOnly` paged KV `StateSpec` for Qwen3."""
        tp_size = parallel.mesh.tp_size if parallel is not None else 1
        if self.config.num_key_value_heads % tp_size != 0:
            raise ValueError(
                f"num_key_value_heads={self.config.num_key_value_heads} not divisible by tp={tp_size}"
            )
        local_kv_heads = self.config.num_key_value_heads // tp_size
        bytes_per_page = (
            self.config.num_hidden_layers
            * 2
            * int(page_size)
            * local_kv_heads
            * self.config.head_dim
            * self.dtype_bytes
        )
        return [
            StateSpec(
                id=0,
                name="paged_kv",
                kind=StateKind.APPEND_ONLY,
                storage=PagedStorageSpec(
                    page_size=int(page_size),
                    num_pages=int(num_pages),
                    bytes_per_page=bytes_per_page,
                ),
                rollback=RollbackPolicy.TRUNCATE,
                prefix=PrefixReusePolicy.PAGE_ALIGNED,
            )
        ]

    def estimate_weight_bytes(self, parallel: ParallelStrategy | None = None) -> int:
        """Estimates resident GPU parameter bytes after `ParallelStrategy` sharding."""
        tp = parallel.mesh.tp_size if parallel is not None else 1
        cfg = self.config
        q_out = cfg.num_attention_heads * cfg.head_dim
        kv_out = cfg.num_key_value_heads * cfg.head_dim
        per_layer_sharded = (
            q_out * cfg.hidden_size
            + 2 * kv_out * cfg.hidden_size
            + cfg.hidden_size * q_out
            + 3 * cfg.intermediate_size * cfg.hidden_size
        ) // tp
        per_layer_rep = 2 * cfg.hidden_size + 2 * cfg.head_dim
        embed_elems = cfg.vocab_size * cfg.hidden_size
        lm_head_elems = 0 if cfg.tie_word_embeddings else embed_elems
        total_elems = (
            embed_elems
            + lm_head_elems
            + cfg.hidden_size
            + cfg.num_hidden_layers * (per_layer_sharded + per_layer_rep)
        )
        return total_elems * self.dtype_bytes

    def _discover_safetensor_files(self) -> list[Path]:
        index_path = self.model_path / "model.safetensors.index.json"
        if index_path.is_file():
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
            files = sorted(set(index_data.get("weight_map", {}).values()))
            return [self.model_path / f for f in files]
        single_path = self.model_path / "model.safetensors"
        if single_path.is_file():
            return [single_path]
        shards = sorted(self.model_path.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No .safetensors files found in {self.model_path}")
        return shards

    def load_weights(
        self,
        parallel: ParallelStrategy | None = None,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Loads safetensors weights, applies `ParallelStrategy` sharding, and binds adapters."""
        strat = parallel if parallel is not None else SingleGPU()
        target_device = canonical_device(device if device is not None else self.device)
        target_dtype = dtype if dtype is not None else self.dtype
        self.device = target_device
        self.dtype = target_dtype

        tp = strat.mesh.tp_size
        if self.config.num_attention_heads % tp != 0 or self.config.num_key_value_heads % tp != 0:
            raise ValueError(
                f"Attention heads ({self.config.num_attention_heads}, {self.config.num_key_value_heads}) "
                f"not divisible by tp={tp}"
            )
        self.num_qo_heads = self.config.num_attention_heads // tp
        self.num_kv_heads = self.config.num_key_value_heads // tp

        raw_tensors: dict[str, torch.Tensor] = {}
        for sf_path in self._discover_safetensor_files():
            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                for name in f.keys():
                    if self.config.tie_word_embeddings and name == "lm_head.weight":
                        continue
                    tensor = f.get_tensor(name).to(device=target_device, dtype=target_dtype)
                    raw_tensors[name] = strat.shard_weight(name, tensor)

        self.embed_tokens = raw_tensors.pop("model.embed_tokens.weight")
        self.final_norm_weight = raw_tensors.pop("model.norm.weight")

        if self.config.tie_word_embeddings:
            lm_weight = self.embed_tokens
        else:
            lm_weight = raw_tensors.pop("lm_head.weight")
        self.lm_head = strat.wrap_linear("lm_head", TorchLinearAdapter(lm_weight))

        def _linear(prefix: str, role: str) -> nn.Module:
            w = raw_tensors.pop(f"{prefix}.{role}.weight")
            b = raw_tensors.pop(f"{prefix}.{role}.bias", None)
            return strat.wrap_linear(role, TorchLinearAdapter(w, bias=b))

        layers: list[_Qwen3Layer] = []
        for idx in range(self.config.num_hidden_layers):
            lp = f"model.layers.{idx}"
            layers.append(
                _Qwen3Layer(
                    input_layernorm_weight=raw_tensors.pop(f"{lp}.input_layernorm.weight"),
                    post_attention_layernorm_weight=raw_tensors.pop(
                        f"{lp}.post_attention_layernorm.weight"
                    ),
                    q_norm_weight=raw_tensors.pop(f"{lp}.self_attn.q_norm.weight"),
                    k_norm_weight=raw_tensors.pop(f"{lp}.self_attn.k_norm.weight"),
                    q_proj=_linear(f"{lp}.self_attn", "q_proj"),
                    k_proj=_linear(f"{lp}.self_attn", "k_proj"),
                    v_proj=_linear(f"{lp}.self_attn", "v_proj"),
                    o_proj=_linear(f"{lp}.self_attn", "o_proj"),
                    gate_proj=_linear(f"{lp}.mlp", "gate_proj"),
                    up_proj=_linear(f"{lp}.mlp", "up_proj"),
                    down_proj=_linear(f"{lp}.mlp", "down_proj"),
                )
            )
        self.layers = layers
        self._weights_loaded = True

    def allocate_scratch(self, max_tokens: int) -> None:
        """Pre-allocates static GPU scratch tensors up to `max_tokens`."""
        cap = max(1, int(max_tokens))
        self._input_ids_buf = torch.zeros(cap, dtype=torch.int64, device=self.device)
        self._attn_out_buf = torch.zeros(
            (cap, self.num_qo_heads, self.head_dim), dtype=self.dtype, device=self.device
        )

    def _stage_input_ids(self, plan_view: PlanView, nnz: int) -> torch.Tensor:
        if self._input_ids_buf is None or self._input_ids_buf.numel() < nnz:
            self._input_ids_buf = torch.zeros(nnz, dtype=torch.int64, device=self.device)
        buf = self._input_ids_buf[:nnz]
        buf.copy_(plan_view.token_ids[:nnz], non_blocking=True)
        return buf

    def _get_attn_out_buf(self, nnz: int) -> torch.Tensor:
        if self._attn_out_buf is None or self._attn_out_buf.shape[0] < nnz:
            self._attn_out_buf = torch.zeros(
                (nnz, self.num_qo_heads, self.head_dim), dtype=self.dtype, device=self.device
            )
        return self._attn_out_buf[:nnz]

    @torch.inference_mode()
    def forward_step(
        self,
        plan_view: PlanView,
        kv_pool: KVPool,
        attention_adapter: AttentionAdapter,
        kv_store_adapter: KVStoreAdapterProtocol,
        positions: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        *,
        return_all_logits: bool = False,
    ) -> torch.Tensor:
        """Executes one scheduled Prefill or Decode step and returns `[batch, vocab]` logits."""
        del positions  # KVStoreAdapter derives exact positions from PlanView (seq_lens, q_lens).
        if not self._weights_loaded:
            raise RuntimeError("Qwen3 weights are not loaded; call load_weights() or EngineBuilder.build()")
        assert self.embed_tokens is not None
        assert self.final_norm_weight is not None
        assert self.lm_head is not None

        batch_size = int(plan_view.num_requests)
        nnz = int(plan_view.num_tokens)
        if batch_size == 0 or nnz == 0:
            return torch.empty((0, self.config.vocab_size), dtype=self.dtype, device=self.device)

        if input_ids is None:
            ids_gpu = self._stage_input_ids(plan_view, nnz)
        else:
            ids_gpu = input_ids.to(device=self.device, dtype=torch.int64, non_blocking=True)

        norm = self.norm_adapter
        eps = self.config.rms_norm_eps
        num_layers = len(self.layers)

        residual = F.embedding(ids_gpu, self.embed_tokens)
        hidden = norm.rmsnorm(residual, self.layers[0].input_layernorm_weight, eps)
        attn_out = self._get_attn_out_buf(nnz)

        for layer_idx, layer in enumerate(self.layers):
            q = layer.q_proj(hidden).view(nnz, self.num_qo_heads, self.head_dim)
            k = layer.k_proj(hidden).view(nnz, self.num_kv_heads, self.head_dim)
            v = layer.v_proj(hidden).view(nnz, self.num_kv_heads, self.head_dim)

            norm.rmsnorm(q, layer.q_norm_weight, eps, out=q)
            norm.rmsnorm(k, layer.k_norm_weight, eps, out=k)

            kv_store_adapter.append_kv(q, k, v, plan_view, kv_pool, layer_idx, apply_rope=True)
            attention_adapter.forward(q, k, v, kv_pool, layer_idx, attn_out)

            o = layer.o_proj(attn_out.view(nnz, self.num_qo_heads * self.head_dim))
            norm.fused_add_rmsnorm(o, residual, layer.post_attention_layernorm_weight, eps)

            mlp_out = layer.down_proj(F.silu(layer.gate_proj(o)) * layer.up_proj(o))
            next_norm_w = (
                self.layers[layer_idx + 1].input_layernorm_weight
                if layer_idx + 1 < num_layers
                else self.final_norm_weight
            )
            norm.fused_add_rmsnorm(mlp_out, residual, next_norm_w, eps)
            hidden = mlp_out

        if return_all_logits or (plan_view.is_decode and nnz == batch_size):
            selected = hidden
        elif batch_size == 1:
            selected = hidden[nnz - 1 : nnz]
        else:
            q_lens_gpu = plan_view.q_lens.to(device=self.device, dtype=torch.int64, non_blocking=True)
            last_idx = torch.cumsum(q_lens_gpu, dim=0) - 1
            selected = hidden.index_select(0, last_idx)

        return self.lm_head(selected)
