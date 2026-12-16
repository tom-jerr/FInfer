"""DSpark draft model config and safetensors weight loader for FInfer V2."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from safetensors import safe_open
import torch
import torch.nn as nn

from finfer.specs import canonical_device

_OPTIONAL_WEIGHTS = frozenset({"confidence_head.proj.bias"})


def _required(raw: dict[str, Any], key: str) -> Any:
    if key not in raw or raw[key] is None:
        raise ValueError(f"missing required DSpark config key: {key}")
    return raw[key]


@dataclass(frozen=True)
class DSparkConfig:
    """DSpark draft hyperparameters parsed from checkpoint ``config.json``."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    vocab_size: int
    gamma: int
    mask_token_id: int
    target_layer_ids: tuple[int, ...]
    markov_rank: int
    markov_head_type: str
    enable_confidence_head: bool
    confidence_head_with_markov: bool

    @property
    def verify_width(self) -> int:
        return self.gamma + 1

    @classmethod
    def from_json(cls, path: Path) -> DSparkConfig:
        path = Path(path)
        if path.is_dir():
            path = path / "config.json"
        if not path.is_file():
            raise FileNotFoundError(f"DSpark config.json not found at {path}")
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if "rope_theta" in raw and raw["rope_theta"] is not None:
            rope_theta = float(raw["rope_theta"])
        else:
            rope_params = raw.get("rope_parameters") or {}
            if "rope_theta" not in rope_params:
                raise ValueError("missing required DSpark config key: rope_theta")
            rope_theta = float(rope_params["rope_theta"])
        return cls(
            hidden_size=int(_required(raw, "hidden_size")),
            intermediate_size=int(_required(raw, "intermediate_size")),
            num_hidden_layers=int(_required(raw, "num_hidden_layers")),
            num_attention_heads=int(_required(raw, "num_attention_heads")),
            num_key_value_heads=int(_required(raw, "num_key_value_heads")),
            head_dim=int(_required(raw, "head_dim")),
            rms_norm_eps=float(_required(raw, "rms_norm_eps")),
            rope_theta=rope_theta,
            vocab_size=int(_required(raw, "vocab_size")),
            gamma=int(_required(raw, "block_size")),
            mask_token_id=int(_required(raw, "mask_token_id")),
            target_layer_ids=tuple(int(x) for x in _required(raw, "target_layer_ids")),
            markov_rank=int(_required(raw, "markov_rank")),
            markov_head_type=str(_required(raw, "markov_head_type")),
            enable_confidence_head=bool(_required(raw, "enable_confidence_head")),
            confidence_head_with_markov=bool(_required(raw, "confidence_head_with_markov")),
        )


def _linear(weight: torch.Tensor, bias: torch.Tensor | None = None) -> nn.Linear:
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None, device="meta")
    layer.weight = nn.Parameter(weight, requires_grad=False)
    if bias is not None:
        layer.bias = nn.Parameter(bias, requires_grad=False)
    return layer


class _DSparkNorm(nn.Module):
    """RMSNorm weight holder; norm math lives with the draft forward."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)


class _DSparkSelfAttention(nn.Module):
    def __init__(
        self,
        *,
        q_proj: torch.Tensor,
        k_proj: torch.Tensor,
        v_proj: torch.Tensor,
        o_proj: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
    ) -> None:
        super().__init__()
        self.q_proj = _linear(q_proj)
        self.k_proj = _linear(k_proj)
        self.v_proj = _linear(v_proj)
        self.o_proj = _linear(o_proj)
        self.q_norm = _DSparkNorm(q_norm)
        self.k_norm = _DSparkNorm(k_norm)


class _DSparkMLP(nn.Module):
    def __init__(
        self,
        *,
        gate_proj: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
    ) -> None:
        super().__init__()
        self.gate_proj = _linear(gate_proj)
        self.up_proj = _linear(up_proj)
        self.down_proj = _linear(down_proj)


class _DSparkLayer(nn.Module):
    def __init__(
        self,
        *,
        input_layernorm: torch.Tensor,
        post_attention_layernorm: torch.Tensor,
        q_proj: torch.Tensor,
        k_proj: torch.Tensor,
        v_proj: torch.Tensor,
        o_proj: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        gate_proj: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
    ) -> None:
        super().__init__()
        self.input_layernorm = _DSparkNorm(input_layernorm)
        self.post_attention_layernorm = _DSparkNorm(post_attention_layernorm)
        self.self_attn = _DSparkSelfAttention(
            q_proj=q_proj,
            k_proj=k_proj,
            v_proj=v_proj,
            o_proj=o_proj,
            q_norm=q_norm,
            k_norm=k_norm,
        )
        self.mlp = _DSparkMLP(gate_proj=gate_proj, up_proj=up_proj, down_proj=down_proj)


class _DSparkMarkovHead(nn.Module):
    def __init__(self, markov_w1: torch.Tensor, markov_w2: torch.Tensor) -> None:
        super().__init__()
        self.markov_w1 = _linear(markov_w1)
        self.markov_w2 = _linear(markov_w2)


class _DSparkConfidenceHead(nn.Module):
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None) -> None:
        super().__init__()
        self.proj = _linear(weight, bias)


class DSparkDraftModel:
    """DSpark draft checkpoint: config, draft-owned weights, and shared target modules."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model_path = Path(model_path)
        self.config = DSparkConfig.from_json(self.model_path / "config.json")
        self.device = canonical_device(device)
        self.dtype = dtype
        self._shared_embed_tokens: torch.Tensor | None = None
        self._shared_lm_head: nn.Module | None = None
        self.fc: nn.Linear | None = None
        self.hidden_norm: _DSparkNorm | None = None
        self.norm: _DSparkNorm | None = None
        self.layers: list[_DSparkLayer] = []
        self.markov_head: _DSparkMarkovHead | None = None
        self.confidence_head: _DSparkConfidenceHead | None = None

    @property
    def verify_width(self) -> int:
        return self.config.verify_width

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return self.config.target_layer_ids

    @property
    def mask_token_id(self) -> int:
        return self.config.mask_token_id

    def _dtype_bytes(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()

    def _weight_shapes(self) -> dict[str, tuple[int, ...]]:
        cfg = self.config
        hidden = cfg.hidden_size
        q_out = cfg.num_attention_heads * cfg.head_dim
        kv_out = cfg.num_key_value_heads * cfg.head_dim
        shapes: dict[str, tuple[int, ...]] = {
            "fc.weight": (hidden, len(cfg.target_layer_ids) * hidden),
            "hidden_norm.weight": (hidden,),
            "norm.weight": (hidden,),
        }
        for idx in range(cfg.num_hidden_layers):
            p = f"layers.{idx}"
            shapes |= {
                f"{p}.input_layernorm.weight": (hidden,),
                f"{p}.post_attention_layernorm.weight": (hidden,),
                f"{p}.self_attn.q_norm.weight": (cfg.head_dim,),
                f"{p}.self_attn.k_norm.weight": (cfg.head_dim,),
                f"{p}.self_attn.q_proj.weight": (q_out, hidden),
                f"{p}.self_attn.k_proj.weight": (kv_out, hidden),
                f"{p}.self_attn.v_proj.weight": (kv_out, hidden),
                f"{p}.self_attn.o_proj.weight": (hidden, q_out),
                f"{p}.mlp.gate_proj.weight": (cfg.intermediate_size, hidden),
                f"{p}.mlp.up_proj.weight": (cfg.intermediate_size, hidden),
                f"{p}.mlp.down_proj.weight": (hidden, cfg.intermediate_size),
            }
        shapes |= {
            "markov_head.markov_w1.weight": (cfg.vocab_size, cfg.markov_rank),
            "markov_head.markov_w2.weight": (cfg.vocab_size, cfg.markov_rank),
        }
        if cfg.enable_confidence_head:
            conf_in = hidden + (cfg.markov_rank if cfg.confidence_head_with_markov else 0)
            shapes["confidence_head.proj.weight"] = (1, conf_in)
            shapes["confidence_head.proj.bias"] = (1,)
        return shapes

    def estimate_weight_bytes(self) -> int:
        """Draft-owned parameter bytes from config shapes (excludes shared embed/lm_head)."""
        elements = sum(math.prod(shape) for shape in self._weight_shapes().values())
        return elements * self._dtype_bytes()

    def kv_bytes_per_token(self) -> int:
        cfg = self.config
        return (
            cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * cfg.head_dim * self._dtype_bytes()
        )

    def load_weights(
        self,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        target_device = canonical_device(device if device is not None else self.device)
        target_dtype = dtype if dtype is not None else self.dtype
        sf_path = self.model_path / "model.safetensors"
        if not sf_path.is_file():
            raise FileNotFoundError(f"DSpark weights not found at {sf_path}")

        expected = self._weight_shapes()
        with safe_open(str(sf_path), framework="pt", device="cpu") as handle:
            present = set(handle.keys())
            for name, shape in expected.items():
                if name not in present:
                    if name in _OPTIONAL_WEIGHTS:
                        continue
                    raise ValueError(f"missing required DSpark weight: {name}")
                actual = tuple(handle.get_slice(name).get_shape())
                if actual != shape:
                    raise ValueError(
                        f"shape mismatch for DSpark weight {name}: expected {shape}, got {actual}"
                    )
            tensors = {
                name: handle.get_tensor(name).to(device=target_device, dtype=target_dtype)
                for name in expected
                if name in present
            }

        self.fc = _linear(tensors["fc.weight"])
        self.hidden_norm = _DSparkNorm(tensors["hidden_norm.weight"])
        self.norm = _DSparkNorm(tensors["norm.weight"])
        layers: list[_DSparkLayer] = []
        for idx in range(self.config.num_hidden_layers):
            p = f"layers.{idx}"
            layers.append(
                _DSparkLayer(
                    input_layernorm=tensors[f"{p}.input_layernorm.weight"],
                    post_attention_layernorm=tensors[f"{p}.post_attention_layernorm.weight"],
                    q_proj=tensors[f"{p}.self_attn.q_proj.weight"],
                    k_proj=tensors[f"{p}.self_attn.k_proj.weight"],
                    v_proj=tensors[f"{p}.self_attn.v_proj.weight"],
                    o_proj=tensors[f"{p}.self_attn.o_proj.weight"],
                    q_norm=tensors[f"{p}.self_attn.q_norm.weight"],
                    k_norm=tensors[f"{p}.self_attn.k_norm.weight"],
                    gate_proj=tensors[f"{p}.mlp.gate_proj.weight"],
                    up_proj=tensors[f"{p}.mlp.up_proj.weight"],
                    down_proj=tensors[f"{p}.mlp.down_proj.weight"],
                )
            )
        self.layers = layers
        self.markov_head = _DSparkMarkovHead(
            tensors["markov_head.markov_w1.weight"],
            tensors["markov_head.markov_w2.weight"],
        )
        if self.config.enable_confidence_head:
            self.confidence_head = _DSparkConfidenceHead(
                tensors["confidence_head.proj.weight"],
                tensors.get("confidence_head.proj.bias"),
            )
        else:
            self.confidence_head = None
        self.device = target_device
        self.dtype = target_dtype

    def attach_shared_modules(self, embed_tokens: torch.Tensor, lm_head: nn.Module) -> None:
        self._shared_embed_tokens = embed_tokens
        self._shared_lm_head = lm_head
