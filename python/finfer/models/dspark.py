"""DSpark draft model config and safetensors weight loader for FInfer V2."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

from finfer.specs import canonical_device

if TYPE_CHECKING:
    from finfer.runtime.kv_pool import KVPool

_OPTIONAL_WEIGHTS = frozenset({"confidence_head.proj.bias"})


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x32 = x.float()
    return (
        x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
    ).to(x.dtype)


def _apply_neox_rope(
    x: torch.Tensor, positions: torch.Tensor, theta: float
) -> torch.Tensor:
    head_dim = x.shape[-1]
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / head_dim)
    )
    freqs = positions.to(torch.float32)[..., None] * inv_freq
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

    def project_target_hidden(self, packed_aux: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        expected_dim = len(cfg.target_layer_ids) * cfg.hidden_size
        if packed_aux.ndim != 2 or int(packed_aux.shape[-1]) != expected_dim:
            raise ValueError(
                f"packed_aux must have shape [N, {expected_dim}], got {tuple(packed_aux.shape)}"
            )
        if self.fc is None or self.hidden_norm is None:
            raise ValueError("DSpark draft weights are not loaded")
        return _rmsnorm(self.fc(packed_aux), self.hidden_norm.weight, cfg.rms_norm_eps)

    def write_context_kv(
        self,
        packed_aux: torch.Tensor,
        positions: torch.Tensor,
        req_slots: torch.Tensor,
        page_table_gpu: torch.Tensor,
        draft_kv_pool: KVPool,
    ) -> None:
        # ponytail: explicit PyTorch K/V projection and scatter in Phase 1; Phase 2
        # replaces this with a FlashInfer fused context-KV kernel + CUDA Graph.
        cfg = self.config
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
        ctx = self.project_target_hidden(packed_aux)
        kv_heads = cfg.num_key_value_heads
        head_dim = cfg.head_dim
        for layer_idx, layer in enumerate(self.layers):
            attn = layer.self_attn
            k = F.linear(ctx, attn.k_proj.weight).view(-1, kv_heads, head_dim)
            k = _rmsnorm(k, attn.k_norm.weight, cfg.rms_norm_eps)
            k = _apply_neox_rope(k, pos, cfg.rope_theta)
            v = F.linear(ctx, attn.v_proj.weight).view(-1, kv_heads, head_dim)
            _write_kv_tokens(
                draft_kv_pool.kv_cache,
                layer_idx,
                k,
                v,
                pos,
                req,
                page_table_gpu,
                draft_kv_pool.page_size,
            )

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
        head_dim = cfg.head_dim
        repeat = cfg.num_attention_heads // kv_heads
        scale = head_dim**-0.5
        for layer_idx, layer in enumerate(self.layers):
            attn = layer.self_attn
            h = _rmsnorm(x, layer.input_layernorm.weight, cfg.rms_norm_eps)
            q = F.linear(h, attn.q_proj.weight).view(
                bs, gamma, cfg.num_attention_heads, head_dim
            )
            k = F.linear(h, attn.k_proj.weight).view(bs, gamma, kv_heads, head_dim)
            v = F.linear(h, attn.v_proj.weight).view(bs, gamma, kv_heads, head_dim)
            q = _rmsnorm(q, attn.q_norm.weight, cfg.rms_norm_eps)
            k = _rmsnorm(k, attn.k_norm.weight, cfg.rms_norm_eps)
            q = _apply_neox_rope(q, block_positions, cfg.rope_theta)
            k = _apply_neox_rope(k, block_positions, cfg.rope_theta)
            block_req = req[:, None].expand(bs, gamma)
            _write_kv_tokens(
                draft_kv_pool.kv_cache,
                layer_idx,
                k.reshape(-1, kv_heads, head_dim),
                v.reshape(-1, kv_heads, head_dim),
                block_positions.reshape(-1),
                block_req.reshape(-1),
                page_table_gpu,
                draft_kv_pool.page_size,
            )
            cache = draft_kv_pool.kv_cache[layer_idx]
            k_all = cache[phys, 0, offsets[None, :]].repeat_interleave(repeat, dim=2)
            v_all = cache[phys, 1, offsets[None, :]].repeat_interleave(repeat, dim=2)
            q_t = q.transpose(1, 2)
            k_t = k_all.transpose(1, 2)
            v_t = v_all.transpose(1, 2)
            scores = torch.matmul(q_t, k_t.transpose(-1, -2)) * scale
            scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, v_t).transpose(1, 2).reshape(
                bs, gamma, cfg.num_attention_heads * head_dim
            )
            x = x + F.linear(attn_out, attn.o_proj.weight)
            h2 = _rmsnorm(x, layer.post_attention_layernorm.weight, cfg.rms_norm_eps)
            gate = F.linear(h2, layer.mlp.gate_proj.weight)
            up = F.linear(h2, layer.mlp.up_proj.weight)
            x = x + F.linear(F.silu(gate) * up, layer.mlp.down_proj.weight)
        return _rmsnorm(x, self.norm.weight, cfg.rms_norm_eps)

    def forward_block_hidden(
        self,
        anchor_tokens: torch.Tensor,
        context_lens: torch.Tensor,
        req_slots: torch.Tensor,
        page_table_gpu: torch.Tensor,
        draft_kv_pool: KVPool,
    ) -> torch.Tensor:
        # ponytail: explicit PyTorch non-causal attention and KV gather in Phase 1;
        # Phase 2 replaces this with FlashInfer non-causal paged attention + CUDA Graph.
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
        x = F.embedding(input_ids, self._shared_embed_tokens)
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

    def forward_block_hidden_device(
        self,
        anchor_tokens: torch.Tensor,
        context_lens: torch.Tensor,
        req_slots: torch.Tensor,
        page_table_gpu: torch.Tensor,
        draft_kv_pool: KVPool,
    ) -> torch.Tensor:
        """Fixed-capacity non-causal draft block forward using only device tensor ops."""
        # ponytail: eager PyTorch fixed-capacity attention; Phase 3/4 can replace with
        # FlashInfer non-causal paged attention + CUDA Graph once correctness gates pass.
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
        x = F.embedding(input_ids, self._shared_embed_tokens)
        block_positions = ctx_lens[:, None] + torch.arange(
            gamma, dtype=torch.long, device=device
        )[None, :]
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
            k = F.linear(ctx, attn.k_proj.weight).view(-1, kv_heads, head_dim)
            k = _rmsnorm(k, attn.k_norm.weight, cfg.rms_norm_eps)
            k = _apply_neox_rope(k, positions, cfg.rope_theta)
            v = F.linear(ctx, attn.v_proj.weight).view(-1, kv_heads, head_dim)
            cache = draft_kv_pool.kv_cache[layer_idx]
            cache[phys_flat, 0, offsets_flat] = k.to(cache.dtype)
            cache[phys_flat, 1, offsets_flat] = v.to(cache.dtype)

    def compute_base_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self._shared_lm_head is None:
            raise ValueError("shared target lm_head is not attached")
        return self._shared_lm_head(hidden)

    def sample_markov_greedy(
        self, anchor_tokens: torch.Tensor, base_logits: torch.Tensor
    ) -> torch.Tensor:
        # ponytail: sequential greedy loop; Phase 2 may fuse it into the draft graph.
        if self.markov_head is None:
            raise ValueError("DSpark draft weights are not loaded")
        w1 = self.markov_head.markov_w1.weight
        w2 = self.markov_head.markov_w2.weight
        gamma = int(base_logits.shape[1])
        device = base_logits.device
        prev = anchor_tokens.reshape(-1).to(device=device, dtype=torch.long)
        out = torch.empty(
            (int(base_logits.shape[0]), gamma), dtype=torch.long, device=device
        )
        for step in range(gamma):
            bias = F.linear(w1[prev], w2)
            prev = (base_logits[:, step] + bias).argmax(dim=-1)
            out[:, step] = prev
        return out
