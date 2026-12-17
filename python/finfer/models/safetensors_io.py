"""Shared safetensors discovery, dtype maps, and parallel chunk loading helpers."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import time
from typing import Any

from safetensors import safe_open
import torch

from finfer.logging_utils import format_bytes, get_logger

log = get_logger(__name__)

SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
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

DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def discover_safetensor_files(model_path: Path) -> list[Path]:
    model_path = Path(model_path)
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        files = sorted(set(index_data.get("weight_map", {}).values()))
        return [model_path / f for f in files]
    single_path = model_path / "model.safetensors"
    if single_path.is_file():
        return [single_path]
    shards = sorted(model_path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {model_path}")
    return shards


def warm_file_cache(paths: list[Path]) -> float:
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


def load_chunk(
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


def tensor_nbytes(handle: Any, name: str) -> int:
    try:
        sl = handle.get_slice(name)
        shape = sl.get_shape()
        dtype_name = sl.get_dtype()
        return int(math.prod(shape)) * SAFETENSORS_DTYPE_BYTES.get(dtype_name, 2)
    except Exception:
        return 4 * 1024 * 1024


def load_batch_target_bytes() -> int:
    try:
        batch_target = int(os.environ.get("FINFER_WEIGHT_LOAD_BATCH_MB", "256")) * 1024 * 1024
    except ValueError:
        batch_target = 256 * 1024 * 1024
    return max(32 * 1024 * 1024, batch_target)


def load_worker_count() -> int:
    workers = max(1, min(8, os.cpu_count() or 4))
    try:
        workers = max(1, min(16, int(os.environ.get("FINFER_WEIGHT_LOAD_WORKERS", workers))))
    except ValueError:
        pass
    return workers


def plan_load_batches(
    tasks: list[dict[str, Any]], batch_target: int
) -> list[list[dict[str, Any]]]:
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
    return batches


def load_task_batches(
    tasks: list[dict[str, Any]],
    target_dtype: torch.dtype,
    batch_target: int,
    workers: int,
) -> Iterator[tuple[list[dict[str, Any]], list[tuple[str, str, bool, torch.Tensor]]]]:
    """Yields loaded CPU tensor chunks per batch with overlapped shard reads."""
    batches = plan_load_batches(tasks, batch_target)
    if not batches:
        return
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
                    executor.submit(load_chunk, path, entries[offset : offset + chunk_size], target_dtype)
                )
        return futures

    try:
        current_futures = _submit_batch(batches[0])
        for batch_idx, batch in enumerate(batches):
            results: list[tuple[str, str, bool, torch.Tensor]] = []
            for future in current_futures:
                results.extend(future.result())
            next_futures = (
                _submit_batch(batches[batch_idx + 1]) if batch_idx + 1 < len(batches) else []
            )
            yield batch, results
            current_futures = next_futures
    finally:
        executor.shutdown(wait=True)


def discover_named_tensor_tasks(
    files: list[Path], names: list[str]
) -> tuple[dict[str, tuple[int, ...]], list[dict[str, Any]]]:
    """Scans shard metadata for ``names`` without copying tensor data."""
    shapes: dict[str, tuple[int, ...]] = {}
    tasks: list[dict[str, Any]] = []
    remaining = set(names)
    for sf_path in files:
        with safe_open(str(sf_path), framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            for name in names:
                if name not in keys or name not in remaining:
                    continue
                remaining.discard(name)
                sl = handle.get_slice(name)
                shape = tuple(int(d) for d in sl.get_shape())
                shapes[name] = shape
                tasks.append(
                    {
                        "path": str(sf_path),
                        "name": name,
                        "canonical": name,
                        "is_quant": False,
                        "nbytes": int(math.prod(shape))
                        * SAFETENSORS_DTYPE_BYTES.get(sl.get_dtype(), 2),
                    }
                )
    return shapes, tasks


def load_tasks_to_device(
    files: list[Path],
    tasks: list[dict[str, Any]],
    *,
    target_device: torch.device,
    target_dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Loads planned tensor tasks through the shared parallel pipeline onto ``target_device``."""
    if not tasks:
        return {}
    warm_file_cache(files)
    out: dict[str, torch.Tensor] = {}
    batch_iter = load_task_batches(
        tasks, target_dtype, load_batch_target_bytes(), load_worker_count()
    )
    try:
        for _batch, results in batch_iter:
            for _name, canonical, _is_quant, tensor in results:
                out[canonical] = tensor.to(device=target_device, dtype=target_dtype)
    finally:
        batch_iter.close()
    return out
