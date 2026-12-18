"""DSpark draft model config and safetensors weight loader for FInfer V2."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import flashinfer
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

from finfer.adapters.linear_torch import TorchLinearAdapter
from finfer.adapters.norm import NormAdapter
from finfer.kernels.adallm import (
    dspark_draft_paged_attn,
    dspark_fused_ctx_kv_write,
    dspark_markov_greedy_step,
)
from finfer.models.safetensors_io import (
    discover_named_tensor_tasks,
    discover_safetensor_files,
    load_tasks_to_device,
)
from finfer.specs import canonical_device

if TYPE_CHECKING:
    from finfer.runtime.kv_pool import KVPool

_OPTIONAL_WEIGHTS = frozenset({"confidence_head.proj.bias"})
_DRAFT_RNG_SALT = 0x517CC1B727220A95


def logits_to_probs(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
) -> torch.Tensor:
    """Converts `[N, vocab]` logits to normalized float32 probabilities without host sync."""
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D [N, vocab], got {tuple(logits.shape)}")
    n, vocab = int(logits.shape[0]), int(logits.shape[1])
    if n == 0:
        return torch.empty((0, vocab), dtype=torch.float32, device=logits.device)
    device = logits.device
    temps = temperatures.reshape(-1).to(device=device, dtype=torch.float32)
    tks = top_ks.reshape(-1).to(device=device, dtype=torch.int32)
    tps = top_ps.reshape(-1).to(device=device, dtype=torch.float32)
    greedy_mask = (temps <= 0.0) | (tks == 1)
    safe_temp = torch.where(greedy_mask, torch.ones_like(temps), temps.clamp(min=1e-5))
    if logits.is_cuda:
        probs = flashinfer.sampling.softmax(logits.float(), temperature=safe_temp)
        safe_tk = torch.where(tks <= 0, torch.full_like(tks, vocab), tks.clamp(max=vocab))
        safe_tk = torch.where(greedy_mask, torch.ones_like(safe_tk), safe_tk)
        probs = flashinfer.sampling.top_k_renorm_probs(probs, safe_tk)
        safe_tp = torch.where(greedy_mask, torch.ones_like(tps), tps.clamp(min=1e-6, max=1.0))
        probs = flashinfer.sampling.top_p_renorm_probs(probs, safe_tp)
    else:
        probs = torch.softmax(logits.float() / safe_temp[:, None], dim=-1)
        for i in range(n):
            if bool(greedy_mask[i]):
                continue
            k_i = int(tks[i])
            if 0 < k_i < vocab:
                kth = torch.topk(probs[i], k_i).values[-1]
                probs[i] = torch.where(probs[i] >= kth, probs[i], torch.zeros_like(probs[i]))
                s = probs[i].sum()
                if s > 0:
                    probs[i] = probs[i] / s
            p_i = float(tps[i])
            if p_i < 1.0:
                sorted_p, sorted_idx = torch.sort(probs[i], descending=True)
                cumsum = torch.cumsum(sorted_p, dim=-1)
                keep = (cumsum - sorted_p) < p_i
                keep[0] = True
                masked = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
                masked = masked / masked.sum().clamp(min=1e-12)
                probs[i] = torch.zeros_like(probs[i]).scatter(0, sorted_idx, masked)
    onehot = torch.zeros_like(probs).scatter_(1, logits.argmax(dim=-1, keepdim=True), 1.0)
    return torch.where(greedy_mask[:, None], onehot, probs)


def _rmsnorm_torch_ref(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    # CPU-only reference fallback for tiny unit tests; CUDA uses NormAdapter.
    x32 = x.float()
    return (
        x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
    ).to(x.dtype)


def _apply_neox_rope_torch(
    x: torch.Tensor, positions: torch.Tensor, theta: float
) -> torch.Tensor:
    # CPU-only reference fallback for tiny unit tests; CUDA uses FlashInfer RoPE.
    head_dim = x.shape[-1]
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / head_dim)
    )
    freqs = positions.reshape(-1).to(torch.float32)[..., None] * inv_freq
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos()[..., None, :]
    sin = emb.sin()[..., None, :]
    x32 = x.float()
    rot = torch.cat([-x32[..., head_dim // 2 :], x32[..., : head_dim // 2]], dim=-1)
    return (x32 * cos + rot * sin).to(x.dtype)


def _write_kv_tokens(
    kv_cache: torch.Tensor,
    layer_idx: int,
    k: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    req_slots: torch.Tensor,
    page_table_gpu: torch.Tensor,
    page_size: int,
) -> None:
    pos = positions.reshape(-1).to(torch.long)
    req = req_slots.reshape(-1).to(torch.long)
    phys = page_table_gpu[req, pos // page_size].to(torch.long)
    offset = pos % page_size
    cache = kv_cache[layer_idx]
    cache[phys, 0, offset] = k.to(cache.dtype)
    cache[phys, 1, offset] = v.to(cache.dtype)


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


def _linear(weight: torch.Tensor, bias: torch.Tensor | None = None) -> TorchLinearAdapter:
    return TorchLinearAdapter(weight, bias)


class _DSparkNorm(nn.Module):
    """RMSNorm weight holder; norm math runs through ``NormAdapter``."""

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
        q_out = int(q_proj.shape[0])
        k_out = int(k_proj.shape[0])
        v_out = int(v_proj.shape[0])
        qkv_w = torch.cat([q_proj, k_proj, v_proj], dim=0).contiguous()
        self.qkv_proj = _linear(qkv_w)
        self.q_proj = _linear(qkv_w[:q_out])
        self.k_proj = _linear(qkv_w[q_out : q_out + k_out])
        self.v_proj = _linear(qkv_w[q_out + k_out : q_out + k_out + v_out])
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
        g_out = int(gate_proj.shape[0])
        u_out = int(up_proj.shape[0])
        gu_w = torch.cat([gate_proj, up_proj], dim=0).contiguous()
        self.gate_up_proj = _linear(gu_w)
        self.gate_proj = _linear(gu_w[:g_out])
        self.up_proj = _linear(gu_w[g_out : g_out + u_out])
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
        norm_adapter: NormAdapter | None = None,
        draft_vocab_ids: Sequence[int] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.config = DSparkConfig.from_json(self.model_path / "config.json")
        self.draft_vocab_size = self.config.vocab_size
        self._draft_vocab_ids: torch.Tensor | None = None
        self._prefix_vocab = False
        if draft_vocab_ids is not None:
            if (
                not draft_vocab_ids
                or any(type(i) is not int or not 0 <= i < self.config.vocab_size for i in draft_vocab_ids)
                or len(set(draft_vocab_ids)) != len(draft_vocab_ids)
            ):
                raise ValueError("draft_vocab_ids must contain unique, in-range integer token IDs")
            # Preserve the target argmax tie break (lowest original token ID).
            ids = sorted(draft_vocab_ids)
            self.draft_vocab_size = len(ids)
            self._prefix_vocab = ids[-1] + 1 == len(ids)
            self._draft_vocab_ids = torch.tensor(ids, dtype=torch.long, device="cpu")
        self.device = canonical_device(device)
        self.dtype = dtype
        self.norm_adapter = norm_adapter if norm_adapter is not None else NormAdapter()
        self._shared_embed_tokens: torch.Tensor | None = None
        self._draft_embedding: tuple[torch.Tensor, torch.Tensor] | None = None
        self._shared_lm_head: nn.Module | None = None
        self.fc: TorchLinearAdapter | None = None
        self.hidden_norm: _DSparkNorm | None = None
        self.norm: _DSparkNorm | None = None
        self.layers: list[_DSparkLayer] = []
        self.markov_head: _DSparkMarkovHead | None = None
        self.confidence_head: _DSparkConfidenceHead | None = None
        self._ctx_kv_weight: torch.Tensor | None = None
        self._k_norm_weights: torch.Tensor | None = None
        self._markov_ws: tuple[int, torch.Tensor, torch.Tensor] | None = None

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
        """Reserve space for the compact head, optional input rows and their ID map."""
        elements = sum(math.prod(shape) for shape in self._weight_shapes().values())
        index_bytes = 0
        if self._draft_vocab_ids is not None:
            elements -= (self.config.vocab_size - self.draft_vocab_size) * self.config.markov_rank
            if not self._prefix_vocab:
                elements += self.draft_vocab_size * self.config.hidden_size
            elements += (self.draft_vocab_size + 1) * self.config.hidden_size
            index_bytes = self._draft_vocab_ids.nbytes + self.config.vocab_size * 8
        return elements * self._dtype_bytes() + index_bytes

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
        try:
            files = discover_safetensor_files(self.model_path)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"DSpark weights not found at {self.model_path / 'model.safetensors'}"
            ) from exc
        expected = self._weight_shapes()
        allowed_keys = set(expected) | {"embed_tokens.weight", "lm_head.weight"}
        extra_keys: list[str] = []
        self._draft_embedding = None
        for sf_path in files:
            with safe_open(str(sf_path), framework="pt", device="cpu") as handle:
                extra_keys.extend(
                    key for key in handle.keys() if key not in allowed_keys
                )
                if self._draft_vocab_ids is not None and "embed_tokens.weight" in handle.keys():
                    # Gather from the mmap on CPU. The draft's trained inputs may differ
                    # from the target's even when they use the same tokenizer.
                    ids = self._draft_vocab_ids.cpu()
                    if self.mask_token_id not in ids:
                        ids = torch.cat((ids, ids.new_tensor([self.mask_token_id])))
                    weight = handle.get_tensor("embed_tokens.weight")
                    if weight.shape != (self.config.vocab_size, self.config.hidden_size):
                        raise ValueError("shape mismatch for DSpark embed_tokens.weight")
                    rows = weight.index_select(0, ids)
                    lookup = ids.new_full((self.config.vocab_size,), -1)
                    lookup[ids] = torch.arange(ids.numel(), device="cpu")
                    self._draft_embedding = (
                        rows.to(device=target_device, dtype=target_dtype), lookup.to(target_device)
                    )
        if extra_keys:
            raise ValueError(
                "unexpected extra DSpark weights: "
                + ", ".join(sorted(extra_keys))
            )
        shapes, tasks = discover_named_tensor_tasks(files, list(expected))
        for name, shape in expected.items():
            if name not in shapes:
                if name in _OPTIONAL_WEIGHTS:
                    continue
                raise ValueError(f"missing required DSpark weight: {name}")
            if shapes[name] != shape:
                raise ValueError(
                    f"shape mismatch for DSpark weight {name}: expected {shape}, got {shapes[name]}"
                )
        tensors = load_tasks_to_device(
            files, tasks, target_device=target_device, target_dtype=target_dtype
        )

        fc = _linear(tensors["fc.weight"])
        hidden_norm = _DSparkNorm(tensors["hidden_norm.weight"])
        norm = _DSparkNorm(tensors["norm.weight"])
        layers: list[_DSparkLayer] = []
        for idx in range(self.config.num_hidden_layers):
            p = f"layers.{idx}"
            layers.append(
                _DSparkLayer(
                    input_layernorm=tensors.pop(f"{p}.input_layernorm.weight"),
                    post_attention_layernorm=tensors.pop(f"{p}.post_attention_layernorm.weight"),
                    q_proj=tensors.pop(f"{p}.self_attn.q_proj.weight"),
                    k_proj=tensors.pop(f"{p}.self_attn.k_proj.weight"),
                    v_proj=tensors.pop(f"{p}.self_attn.v_proj.weight"),
                    o_proj=tensors.pop(f"{p}.self_attn.o_proj.weight"),
                    q_norm=tensors.pop(f"{p}.self_attn.q_norm.weight"),
                    k_norm=tensors.pop(f"{p}.self_attn.k_norm.weight"),
                    gate_proj=tensors.pop(f"{p}.mlp.gate_proj.weight"),
                    up_proj=tensors.pop(f"{p}.mlp.up_proj.weight"),
                    down_proj=tensors.pop(f"{p}.mlp.down_proj.weight"),
                )
            )
        # w1 must still accept every possible target anchor, including rejected proposals.
        w2 = tensors.pop("markov_head.markov_w2.weight")
        if self._draft_vocab_ids is not None:
            self._draft_vocab_ids = self._draft_vocab_ids.to(target_device)
            w2 = w2.index_select(0, self._draft_vocab_ids)
        markov_head = _DSparkMarkovHead(tensors["markov_head.markov_w1.weight"], w2)
        confidence_head = None
        if self.config.enable_confidence_head:
            confidence_head = _DSparkConfidenceHead(
                tensors["confidence_head.proj.weight"],
                tensors.get("confidence_head.proj.bias"),
            )
        if layers:
            self._ctx_kv_weight = torch.cat(
                [
                    torch.cat(
                        [layer.self_attn.k_proj.weight, layer.self_attn.v_proj.weight],
                        dim=0,
                    )
                    for layer in layers
                ],
                dim=0,
            ).contiguous()
            self._k_norm_weights = torch.stack(
                [layer.self_attn.k_norm.weight for layer in layers], dim=0
            ).contiguous()
        else:
            self._ctx_kv_weight = None
            self._k_norm_weights = None
        self.fc = fc
        self.hidden_norm = hidden_norm
        self.norm = norm
        self.layers = layers
        self.markov_head = markov_head
        self.confidence_head = confidence_head
        self.device = target_device
        self.dtype = target_dtype

    def attach_shared_modules(self, embed_tokens: torch.Tensor, lm_head: nn.Module) -> None:
        if self._draft_vocab_ids is not None:
            if not isinstance(lm_head, (TorchLinearAdapter, nn.Linear)) or lm_head.bias is not None:
                raise ValueError("draft_vocab_ids requires a dense bias-free target lm_head")
            weight = lm_head.weight
            lm_head = _linear(
                weight[:self.draft_vocab_size] if self._prefix_vocab
                else weight.index_select(0, self._draft_vocab_ids)
            )
        self._shared_embed_tokens = embed_tokens
        self._shared_lm_head = lm_head

    def _embed_block(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self._shared_embed_tokens is not None
        shared = F.embedding(input_ids, self._shared_embed_tokens)
        if self._draft_embedding is None:
            return shared
        rows, lookup = self._draft_embedding
        ids = lookup[input_ids]
        # Any target token, including one outside the shortlist, may be the anchor.
        return torch.where((ids >= 0).unsqueeze(-1), F.embedding(ids.clamp_min(0), rows), shared)

    def _rmsnorm(
        self, x: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> torch.Tensor:
        if x.is_cuda:
            return self.norm_adapter.rmsnorm(x, weight, eps)
        return _rmsnorm_torch_ref(x, weight, eps)

    def _rope_qk(
        self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos = positions.reshape(-1)
        if q.is_cuda:
            flashinfer.rope.apply_rope_pos_ids_inplace(
                q,
                k,
                pos.to(torch.int32),
                interleave=False,
                rope_theta=self.config.rope_theta,
            )
            return q, k
        theta = self.config.rope_theta
        return (
            _apply_neox_rope_torch(q, pos, theta),
            _apply_neox_rope_torch(k, pos, theta),
        )

    def _rope_k(self, k: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        pos = positions.reshape(-1)
        if k.is_cuda:
            flashinfer.rope.apply_rope_pos_ids_inplace(
                k[:, :0, :],
                k,
                pos.to(torch.int32),
                interleave=False,
                rope_theta=self.config.rope_theta,
            )
            return k
        return _apply_neox_rope_torch(k, pos, self.config.rope_theta)

    def _mlp_activation(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.is_cuda:
            return flashinfer.activation.silu_and_mul(torch.cat([gate, up], dim=-1))
        return F.silu(gate) * up

    def _block_attention(
        self,
        q: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        # q [bs, gamma, qo, hd]; k_all/v_all [bs, width, kv, hd]; valid [bs, width].
        bs, gamma, qo_heads, head_dim = q.shape
        if q.is_cuda:
            # ponytail: per-request fixed-capacity dense KV gather + FlashInfer
            # single_prefill custom mask; replace with fused non-causal paged attention
            # if profiling shows the gather/mask overhead matters.
            out = torch.empty(
                (bs, gamma, qo_heads, head_dim), dtype=q.dtype, device=q.device
            )
            for b in range(bs):
                mask = valid[b].view(1, -1).expand(gamma, -1).contiguous()
                out[b].copy_(
                    flashinfer.single_prefill_with_kv_cache(
                        q[b],
                        k_all[b],
                        v_all[b],
                        custom_mask=mask,
                        causal=False,
                        kv_layout="NHD",
                    )
                )
            return out.reshape(bs, gamma, qo_heads * head_dim)
        # CPU-only reference fallback for tiny unit tests.
        repeat = qo_heads // int(k_all.shape[2])
        k_rep = k_all.repeat_interleave(repeat, dim=2)
        v_rep = v_all.repeat_interleave(repeat, dim=2)
        q_t = q.permute(0, 2, 1, 3)
        k_t = k_rep.permute(0, 2, 1, 3)
        v_t = v_rep.permute(0, 2, 1, 3)
        scores = torch.matmul(q_t, k_t.transpose(-1, -2)) * (head_dim**-0.5)
        scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        return (
            torch.matmul(probs, v_t)
            .permute(0, 2, 1, 3)
            .reshape(bs, gamma, qo_heads * head_dim)
        )

    def project_target_hidden(self, packed_aux: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        expected_dim = len(cfg.target_layer_ids) * cfg.hidden_size
        if packed_aux.ndim != 2 or int(packed_aux.shape[-1]) != expected_dim:
            raise ValueError(
                f"packed_aux must have shape [N, {expected_dim}], got {tuple(packed_aux.shape)}"
            )
        if self.fc is None or self.hidden_norm is None:
            raise ValueError("DSpark draft weights are not loaded")
        return self._rmsnorm(self.fc(packed_aux), self.hidden_norm.weight, cfg.rms_norm_eps)

    def write_context_kv(
        self,
        packed_aux: torch.Tensor,
        positions: torch.Tensor,
        req_slots: torch.Tensor,
        page_table_gpu: torch.Tensor,
        draft_kv_pool: KVPool,
    ) -> None:
        pos = positions.reshape(-1)
        req = req_slots.reshape(-1)
        page_capacity = int(page_table_gpu.shape[1]) * int(draft_kv_pool.page_size)
        if pos.numel() > 0:
            max_position = int(pos.max().item())
            if max_position >= page_capacity:
                raise ValueError(
                    f"draft context KV position {max_position} exceeds page-table capacity "
                    f"{page_table_gpu.shape[1]} pages * {draft_kv_pool.page_size} = {page_capacity}"
                )
        phys = page_table_gpu[req.long(), pos.long() // draft_kv_pool.page_size]
        self.write_prefill_kv(packed_aux, pos, phys, draft_kv_pool)

    def write_prefill_kv(
        self, packed_aux: torch.Tensor, positions: torch.Tensor,
        physical_pages: torch.Tensor, draft_kv_pool: KVPool,
    ) -> None:
        """Use the same projection, norm and RoPE for eager and graphed prefills."""
        cfg = self.config
        ctx = self.project_target_hidden(packed_aux)
        phys = physical_pages.long()
        offsets = positions.long() % draft_kv_pool.page_size
        for layer_idx, layer in enumerate(self.layers):
            attn = layer.self_attn
            k = attn.k_proj(ctx).view(-1, cfg.num_key_value_heads, cfg.head_dim)
            k = self._rmsnorm(k, attn.k_norm.weight, cfg.rms_norm_eps)
            k = self._rope_k(k, positions)
            v = attn.v_proj(ctx).view_as(k)
            cache = draft_kv_pool.kv_cache[layer_idx]
            cache[phys, 0, offsets] = k.to(cache.dtype)
            cache[phys, 1, offsets] = v.to(cache.dtype)

    def _forward_block_layers(
        self,
        x: torch.Tensor,
        block_positions: torch.Tensor,
        req: torch.Tensor,
        phys: torch.Tensor,
        offsets: torch.Tensor,
        valid: torch.Tensor,
        page_table_gpu: torch.Tensor,
        draft_kv_pool: KVPool,
    ) -> torch.Tensor:
        cfg = self.config
        assert self.norm is not None
        bs = int(x.shape[0])
        gamma = int(x.shape[1])
        kv_heads = cfg.num_key_value_heads
        qo_heads = cfg.num_attention_heads
        head_dim = cfg.head_dim
        eps = cfg.rms_norm_eps
        for layer_idx, layer in enumerate(self.layers):
            attn = layer.self_attn
            h = self._rmsnorm(x, layer.input_layernorm.weight, eps)
            q = attn.q_proj(h).view(bs * gamma, qo_heads, head_dim)
            k = attn.k_proj(h).view(bs * gamma, kv_heads, head_dim)
            v = attn.v_proj(h).view(bs * gamma, kv_heads, head_dim)
            q = self._rmsnorm(q, attn.q_norm.weight, eps)
            k = self._rmsnorm(k, attn.k_norm.weight, eps)
            q, k = self._rope_qk(q, k, block_positions)
            block_req = req[:, None].expand(bs, gamma)
            _write_kv_tokens(
                draft_kv_pool.kv_cache,
                layer_idx,
                k,
                v,
                block_positions.reshape(-1),
                block_req.reshape(-1),
                page_table_gpu,
                draft_kv_pool.page_size,
            )
            cache = draft_kv_pool.kv_cache[layer_idx]
            k_all = cache[phys, 0, offsets[None, :]]
            v_all = cache[phys, 1, offsets[None, :]]
            attn_out = self._block_attention(
                q.view(bs, gamma, qo_heads, head_dim),
                k_all,
                v_all,
                valid,
            )
            x = x + attn.o_proj(attn_out)
            h2 = self._rmsnorm(x, layer.post_attention_layernorm.weight, eps)
            gate = layer.mlp.gate_proj(h2)
            up = layer.mlp.up_proj(h2)
            x = x + layer.mlp.down_proj(self._mlp_activation(gate, up))
        return self._rmsnorm(x, self.norm.weight, eps)

    def forward_block_hidden(
        self,
        anchor_tokens: torch.Tensor,
        context_lens: torch.Tensor,
        req_slots: torch.Tensor,
        page_table_gpu: torch.Tensor,
        draft_kv_pool: KVPool,
    ) -> torch.Tensor:
        # ponytail: eager dynamic max_len host read; overlap uses the fixed device path.
        cfg = self.config
        if self._shared_embed_tokens is None:
            raise ValueError("shared target embed_tokens are not attached")
        if self.norm is None:
            raise ValueError("DSpark draft weights are not loaded")
        gamma = cfg.gamma
        anchor = anchor_tokens.reshape(-1).to(torch.long)
        bs = int(anchor.shape[0])
        device = anchor.device
        ctx_lens = context_lens.reshape(-1).to(torch.long)
        req = req_slots.reshape(-1).to(torch.long)

        input_ids = torch.full(
            (bs, gamma), self.mask_token_id, dtype=torch.long, device=device
        )
        input_ids[:, 0] = anchor
        x = self._embed_block(input_ids)
        block_positions = ctx_lens[:, None] + torch.arange(gamma, device=device)[None, :]

        # Context positions are already in draft KV; block K/V are written per layer below.
        # ponytail: CPU read of max context length for eager Phase 1; Phase 2 fixed graph width.
        max_len = int(ctx_lens.max().item()) + gamma
        page_capacity = int(page_table_gpu.shape[1]) * int(draft_kv_pool.page_size)
        if max_len > page_capacity:
            raise ValueError(
                f"DSpark block context_len+gamma ({max_len}) exceeds page-table capacity "
                f"{page_table_gpu.shape[1]} pages * {draft_kv_pool.page_size} = {page_capacity}"
            )
        pos_idx = torch.arange(max_len, device=device)
        valid = pos_idx[None, :] < (ctx_lens[:, None] + gamma)
        logical = pos_idx // draft_kv_pool.page_size
        offsets = pos_idx % draft_kv_pool.page_size
        phys = page_table_gpu[req[:, None], logical[None, :].expand(bs, max_len)].to(
            torch.long
        )
        return self._forward_block_layers(
            x, block_positions, req, phys, offsets, valid, page_table_gpu, draft_kv_pool
        )

    def _forward_block_layers_fast(
        self,
        x: torch.Tensor,
        block_positions: torch.Tensor,
        req: torch.Tensor,
        ctx_lens: torch.Tensor,
        page_table_gpu: torch.Tensor,
        draft_kv_pool: KVPool,
        stopped: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cfg = self.config
        assert self.norm is not None
        bs, gamma, hidden_size = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        kv_heads = cfg.num_key_value_heads
        qo_heads = cfg.num_attention_heads
        head_dim = cfg.head_dim
        q_size = qo_heads * head_dim
        kv_size = kv_heads * head_dim
        eps = cfg.rms_norm_eps
        pos_i32 = block_positions.reshape(-1).to(torch.int32)
        pt = (
            page_table_gpu
            if page_table_gpu.dtype == torch.int32
            else page_table_gpu.to(torch.int32)
        )
        residual = x.view(bs * gamma, hidden_size).contiguous()
        h = self.norm_adapter.rmsnorm(
            residual, self.layers[0].input_layernorm.weight, eps
        )
        num_layers = len(self.layers)
        for layer_idx, layer in enumerate(self.layers):
            attn = layer.self_attn
            qkv = attn.qkv_proj(h)
            q_view, k_view, v_view = qkv.split([q_size, kv_size, kv_size], dim=-1)
            q = self.norm_adapter.rmsnorm(
                q_view.view(bs * gamma, qo_heads, head_dim), attn.q_norm.weight, eps
            )
            k = self.norm_adapter.rmsnorm(
                k_view.view(bs * gamma, kv_heads, head_dim), attn.k_norm.weight, eps
            )
            v = v_view.view(bs * gamma, kv_heads, head_dim).contiguous()
            flashinfer.rope.apply_rope_pos_ids_inplace(
                q, k, pos_i32, interleave=False, rope_theta=cfg.rope_theta
            )
            attn_out = dspark_draft_paged_attn(
                q,
                k,
                v,
                draft_kv_pool.kv_cache[layer_idx],
                pt,
                req,
                ctx_lens,
                stopped=stopped,
                scratch_page_id=draft_kv_pool.scratch_page_id,
            ).view(bs * gamma, q_size)
            o = attn.o_proj(attn_out)
            self.norm_adapter.fused_add_rmsnorm(
                o, residual, layer.post_attention_layernorm.weight, eps
            )
            act = flashinfer.activation.silu_and_mul(layer.mlp.gate_up_proj(o))
            mlp_out = layer.mlp.down_proj(act)
            next_norm_w = (
                self.layers[layer_idx + 1].input_layernorm.weight
                if layer_idx + 1 < num_layers
                else self.norm.weight
            )
            self.norm_adapter.fused_add_rmsnorm(mlp_out, residual, next_norm_w, eps)
            h = mlp_out
        return h.view(bs, gamma, hidden_size)

    def forward_block_hidden_device(
        self,
        anchor_tokens: torch.Tensor,
        context_lens: torch.Tensor,
        req_slots: torch.Tensor,
        page_table_gpu: torch.Tensor,
        draft_kv_pool: KVPool,
        *,
        stopped: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fixed-capacity non-causal draft block forward using only device tensor ops."""
        cfg = self.config
        if self._shared_embed_tokens is None:
            raise ValueError("shared target embed_tokens are not attached")
        if self.norm is None:
            raise ValueError("DSpark draft weights are not loaded")
        gamma = cfg.gamma
        anchor = anchor_tokens.reshape(-1).to(torch.long)
        bs = int(anchor.shape[0])
        device = anchor.device
        ctx_lens = context_lens.reshape(-1).to(device=device, dtype=torch.long)
        req = req_slots.reshape(-1).to(device=device, dtype=torch.long)
        if int(ctx_lens.shape[0]) != bs or int(req.shape[0]) != bs:
            raise ValueError(
                f"anchor/context_lens/req_slots batch mismatch: {bs}, "
                f"{int(ctx_lens.shape[0])}, {int(req.shape[0])}"
            )
        page_size = int(draft_kv_pool.page_size)
        capacity = int(page_table_gpu.shape[1]) * page_size
        if capacity < gamma:
            raise ValueError(
                f"DSpark block gamma ({gamma}) exceeds page-table capacity "
                f"{page_table_gpu.shape[1]} pages * {page_size} = {capacity}"
            )
        input_ids = torch.full(
            (bs, gamma), self.mask_token_id, dtype=torch.long, device=device
        )
        input_ids[:, 0] = anchor
        x = self._embed_block(input_ids)
        block_positions = ctx_lens[:, None] + torch.arange(
            gamma, dtype=torch.long, device=device
        )[None, :]
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and cfg.head_dim == 128
            and draft_kv_pool.kv_cache.dtype == torch.bfloat16
            and cfg.num_attention_heads % cfg.num_key_value_heads == 0
            and self.layers
        ):
            return self._forward_block_layers_fast(
                x,
                block_positions,
                req,
                ctx_lens,
                page_table_gpu,
                draft_kv_pool,
                stopped=stopped,
            )
        width = capacity
        pos_idx = torch.arange(width, dtype=torch.long, device=device)
        valid = pos_idx[None, :] < (ctx_lens[:, None] + gamma)
        logical = pos_idx // page_size
        offsets = pos_idx % page_size
        req_grid = req[:, None].expand(bs, width)
        phys = page_table_gpu[req_grid, logical[None, :].expand(bs, width)].to(
            torch.long
        )
        phys = torch.where(valid, phys, torch.zeros_like(phys))
        return self._forward_block_layers(
            x, block_positions, req, phys, offsets, valid, page_table_gpu, draft_kv_pool
        )

    def write_context_kv_device(
        self,
        packed_aux: torch.Tensor,
        context_lens: torch.Tensor,
        counts: torch.Tensor,
        req_slots: torch.Tensor,
        page_table_gpu: torch.Tensor,
        draft_kv_pool: KVPool,
        *,
        last_only: bool = False,
    ) -> None:
        """Writes fixed bs*W context KV grid; invalid rows target the scratch page only."""
        # ponytail: explicit projection + fixed-grid scatter; fuse into a graph/kernel in Phase 4.
        cfg = self.config
        if self.fc is None or self.hidden_norm is None:
            raise ValueError("DSpark draft weights are not loaded")
        req = req_slots.reshape(-1)
        bs = int(req.shape[0])
        if bs == 0:
            return
        ctx_lens = context_lens.reshape(-1)
        cnt = counts.reshape(-1)
        if int(ctx_lens.shape[0]) != bs or int(cnt.shape[0]) != bs:
            raise ValueError(
                f"context_lens/counts/req_slots batch mismatch: "
                f"{int(ctx_lens.shape[0])}, {int(cnt.shape[0])}, {bs}"
            )
        rows = int(packed_aux.shape[0])
        if rows % bs != 0:
            raise ValueError(
                f"packed_aux rows {rows} must be divisible by batch {bs}"
            )
        width = rows // bs
        device = packed_aux.device
        if last_only:
            ctx_l = ctx_lens.to(device=device, dtype=torch.long)
            cnt_l = cnt.to(device=device, dtype=torch.long)
            last_col = (cnt_l - 1).clamp(min=0, max=max(0, width - 1))
            src_idx = (
                torch.arange(bs, dtype=torch.long, device=device) * width + last_col
            )
            self.write_context_kv_device(
                packed_aux.index_select(0, src_idx),
                ctx_l + last_col,
                (cnt_l > 0).to(torch.int32),
                req,
                page_table_gpu,
                draft_kv_pool,
                last_only=False,
            )
            return
        if (
            packed_aux.is_cuda
            and packed_aux.dtype == torch.bfloat16
            and cfg.head_dim == 128
            and self._ctx_kv_weight is not None
            and self._k_norm_weights is not None
            and draft_kv_pool.kv_cache.dtype == torch.bfloat16
        ):
            ctx = self.project_target_hidden(packed_aux)
            kv_all = F.linear(ctx, self._ctx_kv_weight)
            pt = (
                page_table_gpu
                if page_table_gpu.dtype == torch.int32
                else page_table_gpu.to(torch.int32)
            )
            dspark_fused_ctx_kv_write(
                kv_all,
                self._k_norm_weights,
                draft_kv_pool.kv_cache,
                pt,
                req.to(device=device, dtype=torch.long),
                ctx_lens.to(device=device, dtype=torch.long),
                cnt.to(device=device, dtype=torch.int32),
                qo_indptr=None,
                width=width,
                eps=cfg.rms_norm_eps,
                rope_theta=cfg.rope_theta,
                scratch_page_id=draft_kv_pool.scratch_page_id,
            )
            return
        ctx_lens = ctx_lens.to(device=device, dtype=torch.long)
        cnt = cnt.to(device=device, dtype=torch.long)
        req = req.to(device=device, dtype=torch.long)
        col = torch.arange(width, dtype=torch.long, device=device)
        row_grid = (
            torch.arange(bs, dtype=torch.long, device=device)[:, None] * width
            + col[None, :]
        )
        valid = col[None, :] < cnt[:, None]
        src_rows = torch.where(valid, row_grid, torch.zeros_like(row_grid))
        aux_rows = packed_aux.index_select(0, src_rows.reshape(-1))
        positions_grid = ctx_lens[:, None] + col[None, :]
        page_size = int(draft_kv_pool.page_size)
        scratch = int(draft_kv_pool.scratch_page_id)
        logical = torch.where(
            valid, positions_grid // page_size, torch.zeros_like(positions_grid)
        )
        req_grid = req[:, None].expand(bs, width)
        phys_valid = page_table_gpu[req_grid, logical].to(torch.long)
        scratch_grid = torch.full(
            (bs, width), scratch, dtype=torch.long, device=device
        )
        phys = torch.where(valid, phys_valid, scratch_grid)
        offsets = torch.where(
            valid, positions_grid % page_size, torch.zeros_like(positions_grid)
        )
        positions = positions_grid.reshape(-1)
        phys_flat = phys.reshape(-1)
        offsets_flat = offsets.reshape(-1)
        ctx = self.project_target_hidden(aux_rows)
        kv_heads = cfg.num_key_value_heads
        head_dim = cfg.head_dim
        for layer_idx, layer in enumerate(self.layers):
            attn = layer.self_attn
            k = attn.k_proj(ctx).view(-1, kv_heads, head_dim)
            k = self._rmsnorm(k, attn.k_norm.weight, cfg.rms_norm_eps)
            k = self._rope_k(k, positions)
            v = attn.v_proj(ctx).view(-1, kv_heads, head_dim)
            cache = draft_kv_pool.kv_cache[layer_idx]
            cache[phys_flat, 0, offsets_flat] = k.to(cache.dtype)
            cache[phys_flat, 1, offsets_flat] = v.to(cache.dtype)

    def write_context_kv_device_packed(
        self,
        packed_aux: torch.Tensor,
        qo_indptr_gpu: torch.Tensor,
        context_lens: torch.Tensor,
        counts: torch.Tensor,
        req_slots: torch.Tensor,
        page_table_gpu: torch.Tensor,
        draft_kv_pool: KVPool,
        width: int | None = None,
        *,
        last_only: bool = False,
    ) -> None:
        """Writes compact packed context KV rows; invalid grid entries hit scratch only."""
        # ponytail: explicit projection + fixed-grid scatter; fuse into a kernel in Phase 4.
        cfg = self.config
        if self.fc is None or self.hidden_norm is None:
            raise ValueError("DSpark draft weights are not loaded")
        if packed_aux.ndim != 2:
            raise ValueError(
                f"packed_aux must be 2D [total_rows, aux_dim], got {tuple(packed_aux.shape)}"
            )
        total_rows = int(packed_aux.shape[0])
        if width is None:
            width = int(cfg.verify_width)
        width = int(width)
        if width < 1:
            raise ValueError(f"width must be > 0, got {width}")
        req = req_slots.reshape(-1)
        bs = int(req.shape[0])
        if bs == 0:
            return
        if total_rows < 1:
            raise ValueError("packed_aux must have at least one row")
        ctx_lens = context_lens.reshape(-1)
        cnt = counts.reshape(-1)
        if int(ctx_lens.shape[0]) != bs or int(cnt.shape[0]) != bs:
            raise ValueError(
                f"context_lens/counts/req_slots batch mismatch: "
                f"{int(ctx_lens.shape[0])}, {int(cnt.shape[0])}, {bs}"
            )
        qo = qo_indptr_gpu.reshape(-1)
        if int(qo.shape[0]) != bs + 1:
            raise ValueError(
                f"qo_indptr length {int(qo.shape[0])} != batch+1 {bs + 1}"
            )
        device = packed_aux.device
        if last_only:
            qo_l = qo[:bs].to(device=device, dtype=torch.long)
            ctx_l = ctx_lens.to(device=device, dtype=torch.long)
            cnt_l = cnt.to(device=device, dtype=torch.long)
            last_col = (cnt_l - 1).clamp(min=0, max=max(0, width - 1))
            src_idx = (qo_l + last_col).clamp(max=total_rows - 1)
            self.write_context_kv_device(
                packed_aux.index_select(0, src_idx),
                ctx_l + last_col,
                (cnt_l > 0).to(torch.int32),
                req,
                page_table_gpu,
                draft_kv_pool,
                last_only=False,
            )
            return
        if (
            packed_aux.is_cuda
            and packed_aux.dtype == torch.bfloat16
            and cfg.head_dim == 128
            and self._ctx_kv_weight is not None
            and self._k_norm_weights is not None
            and draft_kv_pool.kv_cache.dtype == torch.bfloat16
        ):
            ctx = self.project_target_hidden(packed_aux)
            kv_all = F.linear(ctx, self._ctx_kv_weight)
            pt = (
                page_table_gpu
                if page_table_gpu.dtype == torch.int32
                else page_table_gpu.to(torch.int32)
            )
            dspark_fused_ctx_kv_write(
                kv_all,
                self._k_norm_weights,
                draft_kv_pool.kv_cache,
                pt,
                req.to(device=device, dtype=torch.long),
                ctx_lens.to(device=device, dtype=torch.long),
                cnt.to(device=device, dtype=torch.int32),
                qo_indptr=qo.to(device=device, dtype=torch.int32),
                width=width,
                eps=cfg.rms_norm_eps,
                rope_theta=cfg.rope_theta,
                scratch_page_id=draft_kv_pool.scratch_page_id,
            )
            return
        qo = qo.to(device=device, dtype=torch.long)
        ctx_lens = ctx_lens.to(device=device, dtype=torch.long)
        cnt = cnt.to(device=device, dtype=torch.long)
        req = req.to(device=device, dtype=torch.long)
        col = torch.arange(width, dtype=torch.long, device=device)
        valid = col[None, :] < cnt[:, None]
        grid = qo[:bs, None] + col[None, :]
        src_rows = torch.where(
            valid, grid, torch.zeros_like(grid)
        )
        ctx = self.project_target_hidden(packed_aux)
        ctx_rows = ctx.index_select(0, src_rows.reshape(-1))
        positions_grid = ctx_lens[:, None] + col[None, :]
        page_size = int(draft_kv_pool.page_size)
        scratch = int(draft_kv_pool.scratch_page_id)
        logical = torch.where(
            valid, positions_grid // page_size, torch.zeros_like(positions_grid)
        )
        offsets = torch.where(
            valid, positions_grid % page_size, torch.zeros_like(positions_grid)
        )
        req_grid = req[:, None].expand(bs, width)
        phys_valid = page_table_gpu[req_grid, logical].to(torch.long)
        scratch_grid = torch.full(
            (bs, width), scratch, dtype=torch.long, device=device
        )
        phys = torch.where(valid, phys_valid, scratch_grid)
        positions = positions_grid.reshape(-1)
        phys_flat = phys.reshape(-1)
        offsets_flat = offsets.reshape(-1)
        kv_heads = cfg.num_key_value_heads
        head_dim = cfg.head_dim
        for layer_idx, layer in enumerate(self.layers):
            attn = layer.self_attn
            k = attn.k_proj(ctx_rows).view(-1, kv_heads, head_dim)
            k = self._rmsnorm(k, attn.k_norm.weight, cfg.rms_norm_eps)
            k = self._rope_k(k, positions)
            v = attn.v_proj(ctx_rows).view(-1, kv_heads, head_dim)
            cache = draft_kv_pool.kv_cache[layer_idx]
            cache[phys_flat, 0, offsets_flat] = k.to(cache.dtype)
            cache[phys_flat, 1, offsets_flat] = v.to(cache.dtype)

    def compute_base_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self._shared_lm_head is None:
            raise ValueError("shared target lm_head is not attached")
        return self._shared_lm_head(hidden)

    def compute_confidence(
        self,
        hidden: torch.Tensor,
        anchor_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.config
        if hidden.ndim != 3:
            raise ValueError(
                f"hidden must have shape [bs, gamma, {cfg.hidden_size}], "
                f"got {tuple(hidden.shape)}"
            )
        bs, gamma, hidden_dim = hidden.shape
        if hidden_dim != cfg.hidden_size:
            raise ValueError(
                f"hidden last dim must be {cfg.hidden_size}, got {hidden_dim}"
            )
        anchor = anchor_tokens.reshape(-1).to(device=hidden.device, dtype=torch.long)
        if anchor.shape[0] != bs:
            raise ValueError(
                f"anchor_tokens batch {anchor.shape[0]} does not match hidden batch {bs}"
            )
        drafts = draft_tokens.to(device=hidden.device, dtype=torch.long)
        if drafts.ndim != 2 or tuple(drafts.shape) != (bs, gamma):
            raise ValueError(
                f"draft_tokens must have shape [{bs}, {gamma}], "
                f"got {tuple(draft_tokens.shape)}"
            )
        if self.confidence_head is None:
            return torch.ones((bs, gamma), dtype=torch.float32, device=hidden.device)
        prev_tokens = torch.cat([anchor[:, None], drafts[:, :-1]], dim=1)
        features = hidden
        if cfg.confidence_head_with_markov:
            if self.markov_head is None:
                raise ValueError("DSpark draft weights are not loaded")
            w1 = self.markov_head.markov_w1.weight
            markov_embed = w1.index_select(0, prev_tokens.reshape(-1)).view(
                bs, gamma, cfg.markov_rank
            )
            features = torch.cat([hidden, markov_embed.to(hidden.dtype)], dim=-1)
        proj = self.confidence_head.proj
        raw = proj(features.to(proj.weight.dtype))
        return torch.sigmoid(raw.squeeze(-1).float())

    def sample_markov_greedy(
        self,
        anchor_tokens: torch.Tensor,
        base_logits: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.markov_head is None:
            raise ValueError("DSpark draft weights are not loaded")
        w1 = self.markov_head.markov_w1.weight
        w2 = self.markov_head.markov_w2
        bs = int(base_logits.shape[0])
        gamma = int(base_logits.shape[1])
        rank = int(w1.shape[1])
        device = base_logits.device
        prev = anchor_tokens.reshape(-1).to(device=device, dtype=torch.long)
        if out is None:
            out = torch.empty((bs, gamma), dtype=torch.long, device=device)
        if (
            base_logits.is_cuda
            and base_logits.dtype == torch.bfloat16
            and w1.dtype == torch.bfloat16
            and w2.weight.dtype == torch.bfloat16
            and (rank % 8) == 0
            and rank <= 1024
        ):
            ws = self._markov_ws
            if ws is None or ws[0] < bs or ws[1].device != device:
                pvals = torch.empty((bs, 256), dtype=torch.float32, device=device)
                pidx = torch.empty((bs, 256), dtype=torch.int32, device=device)
                ws = (bs, pvals, pidx)
                self._markov_ws = ws
            pvals, pidx = ws[1][:bs], ws[2][:bs]
            for step in range(gamma):
                # Each column is strided by gamma, including the next step's previous token.
                prev = dspark_markov_greedy_step(
                    base_logits[:, step],
                    w1,
                    w2.weight,
                    prev,
                    out[:, step],
                    pvals,
                    pidx,
                    self._draft_vocab_ids,
                )
            return out
        for step in range(gamma):
            bias = w2(w1[prev])
            prev = (base_logits[:, step] + bias).argmax(dim=-1)
            if self._draft_vocab_ids is not None:
                prev = self._draft_vocab_ids.index_select(0, prev)
            out[:, step] = prev
        return out

    def sample_markov_stochastic(
        self,
        anchor_tokens: torch.Tensor,
        base_logits: torch.Tensor,
        *,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Samples Markov draft block tokens and returns `(draft_tokens, draft_probs)`."""
        if self.markov_head is None:
            raise ValueError("DSpark draft weights are not loaded")
        w1 = self.markov_head.markov_w1.weight
        w2 = self.markov_head.markov_w2
        bs, gamma, vocab = (
            int(base_logits.shape[0]),
            int(base_logits.shape[1]),
            int(base_logits.shape[2]),
        )
        device = base_logits.device
        prev = anchor_tokens.reshape(-1).to(device=device, dtype=torch.long)
        out = torch.empty((bs, gamma), dtype=torch.long, device=device)
        ids = self._draft_vocab_ids
        # Rejection sampling uses p - q over target IDs, with zero mass for omitted IDs.
        if ids is None:
            q_probs = torch.empty((bs, gamma, vocab), dtype=torch.float32, device=device)
        else:
            q_probs = torch.zeros((bs, gamma, self.config.vocab_size), dtype=torch.float32, device=device)
        temps = temperatures.reshape(-1).to(device=device, dtype=torch.float32)
        tks = top_ks.reshape(-1).to(device=device, dtype=torch.int32)
        tps = top_ps.reshape(-1).to(device=device, dtype=torch.float32)
        draft_seeds = seeds.reshape(-1).to(device=device, dtype=torch.int64) ^ _DRAFT_RNG_SALT
        off_i64 = offsets.reshape(-1).to(device=device, dtype=torch.int64)
        for step in range(gamma):
            step_logits = base_logits[:, step] + w2(w1[prev])
            p_step = logits_to_probs(step_logits, temps, tks, tps)
            if ids is None:
                q_probs[:, step].copy_(p_step)
            else:
                q_probs[:, step].index_copy_(1, ids, p_step)
            if base_logits.is_cuda:
                prev = flashinfer.sampling.sampling_from_probs(
                    p_step,
                    deterministic=True,
                    seed=draft_seeds,
                    offset=off_i64 + step,
                ).to(torch.long)
            else:
                sampled = []
                for b in range(bs):
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed(
                        (int(draft_seeds[b].item()) ^ (int(off_i64[b].item()) + step))
                        & 0x7FFFFFFFFFFFFFFF
                    )
                    sampled.append(torch.multinomial(p_step[b], 1, generator=gen)[0])
                prev = torch.stack(sampled).to(device=device, dtype=torch.long)
            if ids is not None:
                prev = ids.index_select(0, prev)
            out[:, step].copy_(prev)
        return out, q_probs
