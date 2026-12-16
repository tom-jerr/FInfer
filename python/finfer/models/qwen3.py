"""Declarative Qwen3 model assembly and safetensors loader for FInfer V2."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

import flashinfer
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

from finfer.adapters.linear_torch import TorchLinearAdapter
from finfer.adapters.norm import NormAdapter
from finfer.kernels.adallm import AdaLLMNVFP4LinearAdapter
from finfer.logging_utils import (
    clear_activity,
    cuda_memory,
    format_bytes,
    format_vram,
    get_logger,
    set_activity,
)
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
    canonical_device,
)

if TYPE_CHECKING:
    from finfer.adapters.base import AttentionAdapter, KVStoreAdapterProtocol
    from finfer.parallel.base import ParallelStrategy

log = get_logger(__name__)

_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


@dataclass(frozen=True)
class _PrefillGraph:
    input_ids: torch.Tensor
    buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    segments: tuple[torch.cuda.CUDAGraph, ...]
    hidden: torch.Tensor


class _Qwen3Layer(nn.Module):
    """Single Qwen3 transformer block bound to thin adapters and ParallelStrategy."""

    def __init__(
        self,
        *,
        input_layernorm_weight: torch.Tensor,
        post_attention_layernorm_weight: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        qkv_proj: nn.Module,
        o_proj: nn.Module,
        gate_up_proj: nn.Module,
        down_proj: nn.Module,
    ) -> None:
        super().__init__()
        self.register_buffer("input_layernorm_weight", input_layernorm_weight, persistent=False)
        self.register_buffer(
            "post_attention_layernorm_weight", post_attention_layernorm_weight, persistent=False
        )
        self.register_buffer("q_norm_weight", q_norm_weight, persistent=False)
        self.register_buffer("k_norm_weight", k_norm_weight, persistent=False)
        self.qkv_proj = qkv_proj
        self.o_proj = o_proj
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj


def _warm_file_cache(paths: list[Path]) -> float:
    """Ask the kernel to prefetch safetensors shards into the OS page cache."""
    started = time.perf_counter()
    total_bytes = 0
    requested = 0
    for path in paths:
        try:
            size = path.stat().st_size
            total_bytes += size
            fd = os.open(str(path), os.O_RDONLY)
            try:
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED"):
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
                        requested += 1
                    except OSError:
                        pass
            finally:
                os.close(fd)
        except OSError as exc:
            log.warning("page cache warm-up skipped for %s: %s", path, exc)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    log.debug(
        "page cache warm-up: files=%d bytes=%s fadvise_WILLNEED=%d elapsed=%.1f ms",
        len(paths),
        format_bytes(total_bytes),
        requested,
        elapsed_ms,
    )
    return elapsed_ms


def _load_chunk(
    path: str,
    entries: list[tuple[str, str, bool]],
    target_dtype: torch.dtype,
) -> list[tuple[str, str, bool, torch.Tensor]]:
    """Loads a chunk of tensors from one shard on a CPU worker thread."""
    out: list[tuple[str, str, bool, torch.Tensor]] = []
    with safe_open(path, framework="pt", device="cpu") as handle:
        for name, canonical, is_quant in entries:
            tensor = handle.get_tensor(name)
            if not is_quant and tensor.dtype != target_dtype:
                tensor = tensor.to(dtype=target_dtype)
            out.append((name, canonical, is_quant, tensor))
    return out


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
        qcfg = raw.get("quantization_config") or {}
        quant_algo = str(qcfg.get("quant_algo", "")).upper()
        self._nvfp4_modelopt: bool = quant_algo == "W4A16_NVFP4"
        self.is_nvfp4: bool = (
            str(qcfg.get("format", "")).lower() == "nvfp4-pack-quantized"
            or self._nvfp4_modelopt
        )
        self._nvfp4_global_scale_is_reciprocal: bool = not self._nvfp4_modelopt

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
        self._q_buf: torch.Tensor | None = None
        self._k_buf: torch.Tensor | None = None
        self._v_buf: torch.Tensor | None = None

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
        *,
        kv_dtype: torch.dtype | None = None,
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
            * (self.dtype_bytes if kv_dtype is None else torch.empty((), dtype=kv_dtype).element_size())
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
        bf16_elems = (
            embed_elems
            + lm_head_elems
            + cfg.hidden_size
            + cfg.num_hidden_layers * per_layer_rep
        )
        if self.is_nvfp4:
            # NVFP4 stores 0.5 B packed weight + 1/16 B FP8 scale per element (9/16 B/elem).
            quant_bytes = (cfg.num_hidden_layers * per_layer_sharded * 9) // 16
            return bf16_elems * self.dtype_bytes + quant_bytes
        return (bf16_elems + cfg.num_hidden_layers * per_layer_sharded) * self.dtype_bytes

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

        load_started = time.perf_counter()
        files = self._discover_safetensor_files()
        file_bytes = sum(p.stat().st_size for p in files)
        log.debug(
            "weight loader start: model=%s files=%d bytes=%s device=%s dtype=%s tp=%d nvfp4=%s",
            self.model_path,
            len(files),
            format_bytes(file_bytes),
            target_device,
            target_dtype,
            tp,
            self.is_nvfp4,
        )
        if not hasattr(os, "posix_fadvise"):
            log.info("page cache warm-up: posix_fadvise unavailable, skipping")

        # Build the full tensor plan first (no tensor data copied yet), so the
        # page cache can be warmed while metadata is cheap.
        tasks: list[dict[str, Any]] = []
        for sf_path in files:
            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                keys = set(f.keys())
                file_tasks = 0
                for name in f.keys():
                    if self.config.tie_word_embeddings and name == "lm_head.weight":
                        continue
                    canonical = name
                    if self.is_nvfp4 and self._nvfp4_modelopt:
                        if name.endswith(".weight_scale_2"):
                            canonical = name[: -len(".weight_scale_2")] + ".weight_global_scale"
                        elif name.endswith(".weight"):
                            stem = name[: -len(".weight")]
                            if f"{stem}.weight_scale" in keys:
                                canonical = stem + ".weight_packed"
                    if self.is_nvfp4 and canonical.endswith(".input_global_scale"):
                        continue
                    is_quant = self.is_nvfp4 and (
                        canonical.endswith(".weight_packed")
                        or canonical.endswith(".weight_scale")
                        or canonical.endswith(".weight_global_scale")
                    )
                    try:
                        sl = f.get_slice(name)
                        shape = sl.get_shape()
                        dtype_name = sl.get_dtype()
                        nbytes = int(math.prod(shape)) * _SAFETENSORS_DTYPE_BYTES.get(dtype_name, 2)
                    except Exception:
                        nbytes = 4 * 1024 * 1024
                    tasks.append(
                        {
                            "path": str(sf_path),
                            "name": name,
                            "canonical": canonical,
                            "is_quant": is_quant,
                            "nbytes": nbytes,
                        }
                    )
                    file_tasks += 1
                log.debug(
                    "weight loader: shard %s keys=%d planned=%d", sf_path.name, len(keys), file_tasks
                )
        plan_bytes = sum(t["nbytes"] for t in tasks)
        log.debug(
            "weight loader plan: %d tensors (~%s), %d files, %d workers, batch=%s MiB",
            len(tasks),
            format_bytes(plan_bytes),
            len(files),
            max(1, min(8, os.cpu_count() or 4)),
            os.environ.get("FINFER_WEIGHT_LOAD_BATCH_MB", "256"),
        )
        cache_warm_ms = _warm_file_cache(files)

        # Group tensors into size-bounded batches; within each batch, shard keys
        # are loaded by parallel CPU workers, and batches are pipelined so the
        # next batch's CPU/disk reads overlap the current batch's H2D copies.
        try:
            batch_target = int(os.environ.get("FINFER_WEIGHT_LOAD_BATCH_MB", "256")) * 1024 * 1024
        except ValueError:
            batch_target = 256 * 1024 * 1024
        batch_target = max(32 * 1024 * 1024, batch_target)
        batches: list[list[dict[str, Any]]] = []
        current_batch: list[dict[str, Any]] = []
        current_bytes = 0
        for task in tasks:
            if current_batch and current_bytes + task["nbytes"] > batch_target:
                batches.append(current_batch)
                current_batch = []
                current_bytes = 0
            current_batch.append(task)
            current_bytes += task["nbytes"]
        if current_batch:
            batches.append(current_batch)

        workers = max(1, min(8, os.cpu_count() or 4))
        try:
            workers = max(1, min(16, int(os.environ.get("FINFER_WEIGHT_LOAD_WORKERS", workers))))
        except ValueError:
            pass
        raw_tensors: dict[str, torch.Tensor] = {}
        executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="finfer-weight-load")

        def _submit_batch(batch: list[dict[str, Any]]):
            by_file: dict[str, list[tuple[str, str, bool]]] = {}
            for task in batch:
                by_file.setdefault(task["path"], []).append(
                    (task["name"], task["canonical"], task["is_quant"])
                )
            futures = []
            for path, entries in by_file.items():
                chunks = max(1, min(workers, len(entries)))
                chunk_size = (len(entries) + chunks - 1) // chunks
                for offset in range(0, len(entries), chunk_size):
                    futures.append(
                        executor.submit(
                            _load_chunk, path, entries[offset : offset + chunk_size], target_dtype
                        )
                    )
            return futures

        loaded_tensors = 0
        loaded_bytes = 0
        tensor_started = time.perf_counter()
        current_futures = _submit_batch(batches[0]) if batches else []
        try:
            for batch_idx, batch in enumerate(batches):
                results: list[tuple[str, str, bool, torch.Tensor]] = []
                for future in current_futures:
                    results.extend(future.result())
                next_futures = (
                    _submit_batch(batches[batch_idx + 1])
                    if batch_idx + 1 < len(batches)
                    else []
                )
                set_activity(
                    f"weight load H2D batch {batch_idx + 1}/{len(batches)} ({len(batch)} tensors)",
                    watch=True,
                )
                for name, canonical, is_quant, tensor in results:
                    if is_quant:
                        gpu_tensor = tensor.to(device=target_device)
                        if tp > 1 and (
                            canonical.endswith(".weight_packed")
                            or canonical.endswith(".weight_scale")
                        ):
                            gpu_tensor = strat.shard_weight(canonical, gpu_tensor)
                        raw_tensors[canonical] = gpu_tensor
                    else:
                        gpu_tensor = tensor.to(device=target_device, dtype=target_dtype)
                        raw_tensors[canonical] = strat.shard_weight(name, gpu_tensor)
                    loaded_tensors += 1
                batch_bytes = sum(t["nbytes"] for t in batch)
                loaded_bytes += batch_bytes
                elapsed = time.perf_counter() - tensor_started
                log.debug(
                    "weight batch %d/%d: tensors=%d bytes=%s loaded_total=%s elapsed=%.2fs speed=%.2f GiB/s",
                    batch_idx + 1,
                    len(batches),
                    len(batch),
                    format_bytes(batch_bytes),
                    format_bytes(loaded_bytes),
                    elapsed,
                    loaded_bytes / max(elapsed, 1e-9) / (1024 ** 3),
                )
                current_futures = next_futures
        finally:
            executor.shutdown(wait=True)
        clear_activity()
        tensor_elapsed = time.perf_counter() - tensor_started
        log.debug(
            "weight tensors ready: tensors=%d bytes=%s elapsed=%.2fs avg=%.2f GiB/s",
            loaded_tensors,
            format_bytes(loaded_bytes),
            tensor_elapsed,
            loaded_bytes / max(tensor_elapsed, 1e-9) / (1024 ** 3),
        )
        set_activity("binding weight adapters", watch=True)

        self.embed_tokens = raw_tensors.pop("model.embed_tokens.weight")
        self.final_norm_weight = raw_tensors.pop("model.norm.weight")

        if self.config.tie_word_embeddings:
            lm_weight = self.embed_tokens
        else:
            lm_weight = raw_tensors.pop("lm_head.weight")
        self.lm_head = strat.wrap_linear("lm_head", TorchLinearAdapter(lm_weight))

        def _global_scale_mul(raw: torch.Tensor) -> torch.Tensor:
            f = raw.float().reshape(())
            # compressed-tensors stores reciprocal global scale; ModelOpt stores it directly.
            return (1.0 / f) if self._nvfp4_global_scale_is_reciprocal else f

        def _linear(prefix: str, role: str) -> nn.Module:
            if self.is_nvfp4:
                wp = raw_tensors.pop(f"{prefix}.{role}.weight_packed")
                ws = raw_tensors.pop(f"{prefix}.{role}.weight_scale")
                wgs_mul = _global_scale_mul(raw_tensors.pop(f"{prefix}.{role}.weight_global_scale"))
                b = raw_tensors.pop(f"{prefix}.{role}.bias", None)
                return strat.wrap_linear(
                    role, AdaLLMNVFP4LinearAdapter.from_packed(wp, ws, wgs_mul, bias=b)
                )
            w = raw_tensors.pop(f"{prefix}.{role}.weight")
            b = raw_tensors.pop(f"{prefix}.{role}.bias", None)
            return strat.wrap_linear(role, TorchLinearAdapter(w, bias=b))

        def _fused_linear(prefix: str, roles: tuple[str, ...], fused_role: str) -> nn.Module:
            if self.is_nvfp4:
                wps = [raw_tensors.pop(f"{prefix}.{r}.weight_packed") for r in roles]
                wss = [raw_tensors.pop(f"{prefix}.{r}.weight_scale") for r in roles]
                wgss = [raw_tensors.pop(f"{prefix}.{r}.weight_global_scale") for r in roles]
                bs = [raw_tensors.pop(f"{prefix}.{r}.bias", None) for r in roles]
                fused_b = (
                    torch.cat([b for b in bs if b is not None], dim=0).contiguous()
                    if all(b is not None for b in bs)
                    else None
                )
                wgs_muls = [_global_scale_mul(g) for g in wgss]
                if all(torch.equal(wgss[0], g) for g in wgss[1:]):
                    fused_wp = torch.cat(wps, dim=0).contiguous()
                    fused_ws = torch.cat(wss, dim=0).contiguous()
                    return strat.wrap_linear(
                        fused_role,
                        AdaLLMNVFP4LinearAdapter.from_packed(
                            fused_wp, fused_ws, wgs_muls[0], bias=fused_b
                        ),
                    )
                sub_adapters = nn.ModuleList(
                    [
                        AdaLLMNVFP4LinearAdapter.from_packed(wp, ws, gs, bias=b)
                        for wp, ws, gs, b in zip(wps, wss, wgs_muls, bs)
                    ]
                )

                class _SplitNVFP4Linear(nn.Module):
                    def __init__(self, parts: nn.ModuleList) -> None:
                        super().__init__()
                        self.parts = parts

                    def forward(self, x: torch.Tensor) -> torch.Tensor:
                        return torch.cat([p(x) for p in self.parts], dim=-1)

                return strat.wrap_linear(fused_role, _SplitNVFP4Linear(sub_adapters))

            ws = [raw_tensors.pop(f"{prefix}.{r}.weight") for r in roles]
            bs = [raw_tensors.pop(f"{prefix}.{r}.bias", None) for r in roles]
            fused_w = torch.cat(ws, dim=0).contiguous()
            fused_b = (
                torch.cat([b for b in bs if b is not None], dim=0).contiguous()
                if all(b is not None for b in bs)
                else None
            )
            return strat.wrap_linear(fused_role, TorchLinearAdapter(fused_w, bias=fused_b))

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
                    qkv_proj=_fused_linear(
                        f"{lp}.self_attn", ("q_proj", "k_proj", "v_proj"), "qkv_proj"
                    ),
                    o_proj=_linear(f"{lp}.self_attn", "o_proj"),
                    gate_up_proj=_fused_linear(
                        f"{lp}.mlp", ("gate_proj", "up_proj"), "gate_up_proj"
                    ),
                    down_proj=_linear(f"{lp}.mlp", "down_proj"),
                )
            )
        self.layers = layers
        self._weights_loaded = True
        clear_activity()
        total_elapsed = time.perf_counter() - load_started
        log.info(
            "Weights: %s / %d tensors in %.2fs (%.2f GiB/s; cache warm %.1fms) | VRAM %s",
            format_bytes(file_bytes),
            loaded_tensors,
            total_elapsed,
            file_bytes / max(total_elapsed, 1e-9) / (1024 ** 3),
            cache_warm_ms,
            format_vram(cuda_memory(target_device)),
        )

    def allocate_scratch(self, max_tokens: int) -> None:
        """Pre-allocates static GPU scratch tensors up to `max_tokens`."""
        cap = max(1, int(max_tokens))
        self._input_ids_buf = torch.zeros(cap, dtype=torch.int64, device=self.device)
        self._attn_out_buf = torch.zeros(
            (cap, self.num_qo_heads, self.head_dim), dtype=self.dtype, device=self.device
        )
        self._q_buf = torch.zeros(
            (cap, self.num_qo_heads, self.head_dim), dtype=self.dtype, device=self.device
        )
        self._k_buf = torch.zeros(
            (cap, self.num_kv_heads, self.head_dim), dtype=self.dtype, device=self.device
        )
        self._v_buf = torch.zeros(
            (cap, self.num_kv_heads, self.head_dim), dtype=self.dtype, device=self.device
        )

    def _stage_input_ids(self, plan_view: PlanView, nnz: int) -> torch.Tensor:
        if self._input_ids_buf is None or self._input_ids_buf.numel() < nnz:
            self._input_ids_buf = torch.zeros(nnz, dtype=torch.int64, device=self.device)
        buf = self._input_ids_buf[:nnz]
        buf.copy_(plan_view.token_ids[:nnz], non_blocking=True)
        return buf

    def _get_qkv_attn_bufs(
        self, nnz: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._attn_out_buf is None or self._attn_out_buf.shape[0] < nnz:
            self.allocate_scratch(nnz)
        assert (
            self._q_buf is not None
            and self._k_buf is not None
            and self._v_buf is not None
            and self._attn_out_buf is not None
        )
        return (
            self._q_buf[:nnz],
            self._k_buf[:nnz],
            self._v_buf[:nnz],
            self._attn_out_buf[:nnz],
        )

    def _transformer_segments(
        self,
        ids_gpu: torch.Tensor,
        q_buf: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        attn_out: torch.Tensor,
        *,
        aux_targets: dict[int, list[torch.Tensor]] | None = None,
    ) -> Iterator[torch.Tensor | None]:
        """Yields at each attention boundary, then yields the normalized hidden rows."""
        assert self.embed_tokens is not None
        assert self.final_norm_weight is not None

        nnz = ids_gpu.numel()
        norm = self.norm_adapter
        eps = self.config.rms_norm_eps
        num_layers = len(self.layers)
        q_size = self.num_qo_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim

        residual = F.embedding(ids_gpu, self.embed_tokens)
        hidden = norm.rmsnorm(residual, self.layers[0].input_layernorm_weight, eps)

        for layer_idx, layer in enumerate(self.layers):
            qkv = layer.qkv_proj(hidden)
            q_view, k_view, v_view = qkv.split([q_size, kv_size, kv_size], dim=-1)

            norm.rmsnorm(
                q_view.view(nnz, self.num_qo_heads, self.head_dim),
                layer.q_norm_weight,
                eps,
                out=q_buf,
            )
            norm.rmsnorm(
                k_view.view(nnz, self.num_kv_heads, self.head_dim),
                layer.k_norm_weight,
                eps,
                out=k_buf,
            )
            v_buf.copy_(v_view.view(nnz, self.num_kv_heads, self.head_dim))

            yield None

            o = layer.o_proj(attn_out.view(nnz, q_size))
            norm.fused_add_rmsnorm(o, residual, layer.post_attention_layernorm_weight, eps)

            act = flashinfer.activation.silu_and_mul(layer.gate_up_proj(o))
            mlp_out = layer.down_proj(act)
            next_norm_w = (
                self.layers[layer_idx + 1].input_layernorm_weight
                if layer_idx + 1 < num_layers
                else self.final_norm_weight
            )
            norm.fused_add_rmsnorm(mlp_out, residual, next_norm_w, eps)
            if aux_targets is not None:
                # residual holds the raw layer output (HF hidden_states[layer_idx + 1]).
                for target in aux_targets.get(layer_idx, ()):
                    target.copy_(residual)
            hidden = mlp_out

        yield hidden

    def _forward_transformer_layers(
        self,
        ids_gpu: torch.Tensor,
        nnz: int,
        kv_pool: KVPool,
        attention_adapter: AttentionAdapter,
        kv_store_adapter: KVStoreAdapterProtocol,
        plan_view: PlanView | None,
        *,
        graph_batch: int | None = None,
        aux_targets: dict[int, list[torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        q, k, v, out = self._get_qkv_attn_bufs(nnz)
        segments = self._transformer_segments(ids_gpu, q, k, v, out, aux_targets=aux_targets)
        num_layers = len(self.layers)
        for layer_idx in range(num_layers):
            if graph_batch is None:
                set_activity(f"model forward layer {layer_idx + 1}/{num_layers} ({nnz} tokens)", watch=True)
            next(segments)
            if graph_batch is None:
                kv_store_adapter.append_kv(q, k, v, plan_view, kv_pool, layer_idx, apply_rope=True)
            else:
                kv_store_adapter.append_kv(
                    q, k, v, None, kv_pool, layer_idx, apply_rope=True, graph_batch=graph_batch
                )
            if graph_batch is None:
                set_activity(
                    f"attention forward layer {layer_idx + 1}/{num_layers} ({nnz} tokens)", watch=True
                )
            attention_adapter.forward(q, k, v, kv_pool, layer_idx, out)
        hidden = next(segments)
        assert hidden is not None
        return hidden

    @torch.no_grad()
    def capture_prefill_graphs(self, buckets: tuple[int, ...]) -> tuple[_PrefillGraph, ...]:
        """Captures fixed token buckets, with KV append and attention between segments."""
        graphs = []
        with torch.cuda.device(self.device):
            current = torch.cuda.current_stream(self.device)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for bucket in buckets:
                    input_ids = torch.zeros(bucket, dtype=torch.int64, device=self.device)
                    buffers = self._get_qkv_attn_bufs(bucket)
                    buffers[-1].zero_()
                    for _ in self._transformer_segments(input_ids, *buffers):
                        pass
                    stream.synchronize()

                    # ponytail: share memory in capture order within each bucket.
                    pool = torch.cuda.graph_pool_handle()
                    stages = self._transformer_segments(input_ids, *buffers)
                    segments = []
                    for _ in range(len(self.layers) + 1):
                        graph = torch.cuda.CUDAGraph()
                        graph.capture_begin(pool=pool)
                        try:
                            hidden = next(stages)
                        finally:
                            graph.capture_end()
                        segments.append(graph)
                    assert hidden is not None
                    graphs.append(_PrefillGraph(input_ids, buffers, tuple(segments), hidden))
            current.wait_stream(stream)
        return tuple(graphs)

    @torch.no_grad()
    def forward_step_prefill_graph(
        self,
        graph: _PrefillGraph,
        plan_view: PlanView,
        kv_pool: KVPool,
        attention_adapter: AttentionAdapter,
        kv_store_adapter: KVStoreAdapterProtocol,
    ) -> torch.Tensor:
        nnz = plan_view.num_tokens
        graph.input_ids[:nnz].copy_(plan_view.token_ids, non_blocking=True)
        # Padded rows flow through token-wise layers only. They never access KV or produce logits.
        q, k, v, out = (buf[:nnz] for buf in graph.buffers)
        for layer_idx in range(len(self.layers)):
            graph.segments[layer_idx].replay()
            kv_store_adapter.append_kv(q, k, v, plan_view, kv_pool, layer_idx, apply_rope=True)
            attention_adapter.forward(q, k, v, kv_pool, layer_idx, out)
        graph.segments[-1].replay()
        return self._step_logits(graph.hidden[:nnz], plan_view)

    @torch.no_grad()
    def forward_step_decode_graph(
        self,
        bucket_batch: int,
        input_ids_buf: torch.Tensor,
        logits_out_buf: torch.Tensor,
        kv_pool: KVPool,
        attention_adapter: AttentionAdapter,
        kv_store_adapter: KVStoreAdapterProtocol,
    ) -> None:
        """Executes a fixed-shape decode pass over pre-allocated buffers for CUDA Graph capture."""
        assert self.lm_head is not None
        hidden = self._forward_transformer_layers(
            input_ids_buf,
            bucket_batch,
            kv_pool,
            attention_adapter,
            kv_store_adapter,
            None,
            graph_batch=bucket_batch,
        )
        logits_out_buf.copy_(self.lm_head(hidden))

    @torch.no_grad()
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

        hidden = self._forward_transformer_layers(
            ids_gpu,
            nnz,
            kv_pool,
            attention_adapter,
            kv_store_adapter,
            plan_view,
            graph_batch=None,
        )

        return self._step_logits(hidden, plan_view, return_all_logits=return_all_logits)

    @torch.no_grad()
    def forward_step_with_hidden(
        self,
        plan_view: PlanView,
        kv_pool: KVPool,
        attention_adapter: AttentionAdapter,
        kv_store_adapter: KVStoreAdapterProtocol,
        aux_layer_ids: tuple[int, ...],
        *,
        input_ids: torch.Tensor | None = None,
        return_all_logits: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Like `forward_step`, also returning raw residual states after `aux_layer_ids` layers."""
        num_layers = len(self.layers)
        for layer_id in aux_layer_ids:
            if layer_id < 0 or layer_id >= num_layers:
                raise ValueError(
                    f"aux layer id {layer_id} out of range for {num_layers} layers"
                )
        if not self._weights_loaded:
            raise RuntimeError("Qwen3 weights are not loaded; call load_weights() or EngineBuilder.build()")
        assert self.embed_tokens is not None
        assert self.final_norm_weight is not None
        assert self.lm_head is not None

        hidden_size = self.config.hidden_size
        batch_size = int(plan_view.num_requests)
        nnz = int(plan_view.num_tokens)
        if batch_size == 0 or nnz == 0:
            return (
                torch.empty((0, self.config.vocab_size), dtype=self.dtype, device=self.device),
                torch.empty((0, len(aux_layer_ids) * hidden_size), dtype=self.dtype, device=self.device),
            )

        if input_ids is None:
            ids_gpu = self._stage_input_ids(plan_view, nnz)
        else:
            ids_gpu = input_ids.to(device=self.device, dtype=torch.int64, non_blocking=True)

        aux_out = torch.empty(
            (nnz, len(aux_layer_ids) * hidden_size), dtype=self.dtype, device=self.device
        )
        aux_targets: dict[int, list[torch.Tensor]] = {}
        for i, layer_id in enumerate(aux_layer_ids):
            aux_targets.setdefault(layer_id, []).append(
                aux_out[:, i * hidden_size : (i + 1) * hidden_size]
            )

        hidden = self._forward_transformer_layers(
            ids_gpu,
            nnz,
            kv_pool,
            attention_adapter,
            kv_store_adapter,
            plan_view,
            graph_batch=None,
            aux_targets=aux_targets,
        )
        return self._step_logits(hidden, plan_view, return_all_logits=return_all_logits), aux_out

    def _step_logits(
        self, hidden: torch.Tensor, plan_view: PlanView, *, return_all_logits: bool = False
    ) -> torch.Tensor:
        assert self.lm_head is not None
        batch_size, nnz = plan_view.num_requests, plan_view.num_tokens
        if return_all_logits or nnz == batch_size:
            selected = hidden
        elif batch_size == 1:
            selected = hidden[nnz - 1 : nnz]
        else:
            q_lens_gpu = plan_view.q_lens.to(device=self.device, dtype=torch.int64, non_blocking=True)
            last_idx = torch.cumsum(q_lens_gpu, dim=0) - 1
            selected = hidden.index_select(0, last_idx)

        return self.lm_head(selected)
