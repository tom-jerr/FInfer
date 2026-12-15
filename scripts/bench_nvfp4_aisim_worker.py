#!/usr/bin/env python3
"""Run the V2 HTTP benchmark with optional AdaLLM FP8 KV and record its real plans."""

from __future__ import annotations

import json
import os
from functools import partial
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch


def run_worker() -> None:
    import flashinfer
    import torch

    import finfer.builder as builder
    import finfer.adapters.kv_store as kv_store
    import finfer.kernels.adallm.ops as adallm_ops
    from finfer.adapters.base import PagedMetadataWorkspace
    from finfer.kernels.adallm import (
        FP8KVAttentionWorkspace,
        cutedsl_fp8_kv_append,
        fp8_paged_decode_attention,
        fp8_paged_prefill_attention,
    )
    from finfer.server import miniinfer_ipc_worker as worker

    class FP8Pool(builder.KVPool):
        def __init__(self, **kwargs):
            super().__init__(**(kwargs | {"dtype": torch.float8_e4m3fn}))

    class FP8Attention:
        """Benchmark adapter using fixed scale 1 and static metadata/output storage."""

        supported_page_sizes = (16,)
        supports_cuda_graph = True
        workspace_bytes = 4 * 1024**2

        def configure(self, *, max_batch, max_pages, num_qo_heads, num_kv_heads,
                      head_dim, max_total_num_rows, device, **_kwargs):
            self.meta = PagedMetadataWorkspace(
                max_batch, max_pages, max_total_num_rows, device, allow_grow=False,
            )
            self.workspace = FP8KVAttentionWorkspace(
                max_batch, num_qo_heads, num_kv_heads, head_dim, device=device,
            )

        def prepare_graph_capture(self, kv_pool, bucket_batch):
            b = bucket_batch
            self.batch = b
            self.max_q_len = 0
            self.meta.kv_indptr_gpu[:b + 1].copy_(
                torch.arange(b + 1, dtype=torch.int32, device=kv_pool.device)
            )
            self.meta.kv_last_page_len_gpu[:b].fill_(1)
            self.meta.kv_indices_gpu[:b].fill_(kv_pool.scratch_page_id)

        def prepare(self, plan, kv_pool, *, pad_to_batch=None, shared_meta=None):
            self.batch = pad_to_batch or plan.num_requests
            self.max_q_len = int(plan.q_lens.max()) if plan.is_prefill else 0
            if shared_meta is None:
                self.meta.prepare_kv_metadata(
                    plan, kv_pool, pad_to_batch=pad_to_batch, include_qo=plan.is_prefill,
                    copy_kv_meta_to_gpu=True,
                    scratch_page_id=kv_pool.scratch_page_id if pad_to_batch else None,
                )
            else:
                source, pages, _ = shared_meta
                b = self.batch
                self.meta.kv_indptr_gpu[:b + 1].copy_(source.kv_indptr_gpu[:b + 1])
                self.meta.kv_last_page_len_gpu[:b].copy_(source.kv_last_page_len_gpu[:b])
                self.meta.kv_indices_gpu[:pages].copy_(source.kv_indices_gpu[:pages])

        def forward(self, q, _k, _v, kv_pool, layer_idx, out):
            b = self.batch
            meta = self.meta
            kv = kv_pool.layer_kv(layer_idx)
            indptr = meta.kv_indptr_gpu[:b + 1]
            last = meta.kv_last_page_len_gpu[:b]
            if self.max_q_len:
                return fp8_paged_prefill_attention(
                    q, kv, meta.qo_indptr_gpu[:b + 1], indptr, meta.kv_indices_gpu, last,
                    max_q_len=self.max_q_len, out=out,
                )
            return fp8_paged_decode_attention(
                q, kv, indptr, meta.kv_indices_gpu, last, workspace=self.workspace, out=out,
            )

    append_paged_kv = flashinfer.page.append_paged_kv_cache
    append_native = kv_store.fp8_paged_kv_append
    append_host_ns = 0

    def record_native_append(*args, **kwargs):
        nonlocal append_host_ns
        start = perf_counter_ns()
        append_native(*args, **kwargs)
        append_host_ns += perf_counter_ns() - start

    def append_fp8(k, v, batch_indices, positions, cache, indices, indptr, last, *, kv_layout):
        nonlocal append_host_ns
        start = perf_counter_ns()
        if fp8 == "cute":
            cutedsl_fp8_kv_append(k, v, cache, batch_indices, positions, indices, indptr)
        else:
            k = k.clamp(-448, 448).to(cache.dtype)
            v = v.clamp(-448, 448).to(cache.dtype)
            append_paged_kv(k, v, batch_indices, positions, cache, indices, indptr, last,
                            kv_layout=kv_layout)
        append_host_ns += perf_counter_ns() - start

    warmup = worker._warmup_engine
    report = {"requests": [], "steps": []}

    def record_after_warmup(engine, *args):
        warmup(engine, *args)
        ex = engine.executor
        report.update(
            kv_bytes_per_element=ex.kv_pool.kv_cache.element_size(),
            attention_backend=type(ex.attention).__name__,
            num_pages=ex.kv_pool.num_pages,
            weight_bytes=ex.model.estimate_weight_bytes(builder.SingleGPU()),
            decode_buckets=list(ex._decode_graphs),
            prefill_buckets=[g.input_ids.numel() for g in ex._prefill_graphs],
            overlap=ex.enable_overlap,
            mixed=ex.enable_mixed_batch,
        )
        submit, view = engine.submit, ex.plan_ring.view
        finish_tokens = ex._finish_synced_tokens
        outputs = {}
        report["generated"] = outputs

        def record_submit(tokens, **kwargs):
            result = submit(tokens, **kwargs)
            report["requests"].append({
                "at_ns": perf_counter_ns(), "id": result[0], "prompt_tokens": tokens,
                "max_new_tokens": kwargs["max_new_tokens"],
            })
            return result

        def record_view(*args):
            plan = view(*args)
            b = plan.num_requests
            decode_bucket = ex._pick_decode_bucket(b, plan)
            prefill_bucket = next((n for n in report["prefill_buckets"]
                                   if n >= plan.num_tokens and plan.is_prefill), None)
            report["steps"].append({
                "at_ns": perf_counter_ns(), "step_id": plan.step_id, "step_mode": plan.step_mode,
                "append_host_ns": append_host_ns,
                "q": plan.q_lens.tolist(), "kv": plan.seq_lens.tolist(),
                "weight_rows": decode_bucket or prefill_bucket or plan.num_tokens,
                "logits_rows": decode_bucket or b,
            })
            return plan

        def record_finish(*args, **kwargs):
            result = finish_tokens(*args, **kwargs)
            for req_id, token, _ in result:
                outputs.setdefault(req_id, []).append(token)
            return result

        engine.submit = record_submit
        ex.plan_ring.view = record_view
        ex._finish_synced_tokens = record_finish

    fp8 = os.environ.get("FINFER_BENCH_KV", "default")
    if fp8 not in ("default", "bf16", "cast", "cute"):
        raise ValueError("FINFER_BENCH_KV must be default, bf16, cast, or cute")
    quantize = (adallm_ops.quantize_fp8_e4m3_per_tensor
                if os.environ.get("FINFER_BENCH_REFERENCE_QUANT") == "1"
                else adallm_ops.quantize_fp8_e4m3_native)
    try:
        with (patch.object(worker, "_warmup_engine", record_after_warmup),
              patch.object(adallm_ops, "quantize_fp8_e4m3_native", quantize)):
            if fp8 in ("cast", "cute"):
                with (patch.object(builder, "KVPool", FP8Pool),
                      patch.object(worker, "EngineBuilder", partial(builder.EngineBuilder, attention=FP8Attention())),
                      patch.object(flashinfer.page, "append_paged_kv_cache", append_fp8)):
                    worker.main()
            else:
                attention = builder.FlashInferAttentionAdapter() if fp8 == "bf16" else None
                with (patch.object(worker, "EngineBuilder", partial(builder.EngineBuilder, attention=attention)),
                      patch.object(kv_store, "fp8_paged_kv_append", record_native_append)):
                    worker.main()
    finally:
        Path(os.environ["FINFER_BENCH_TRACE"]).write_text(json.dumps(report))


def launch() -> None:
    import serve_v2

    popen = serve_v2.subprocess.Popen

    def launch_worker(command, *args, **kwargs):
        if command[1:3] == ["-m", "finfer.server.miniinfer_ipc_worker"]:
            command = [command[0], str(Path(__file__).resolve()), "--worker", *command[3:]]
        return popen(command, *args, **kwargs)

    with patch.object(serve_v2.subprocess, "Popen", launch_worker):
        serve_v2.main()


def run_client(benchmark: Path, trace: Path) -> None:
    from contextvars import ContextVar
    import runpy

    module = runpy.run_path(str(benchmark))
    original = module["run_session"]
    bindings = original.__globals__
    one_turn = bindings["_one_turn"]
    current = ContextVar("session")
    sessions = {}
    tokenizer = None

    async def session(client, url, model, data, **kwargs):
        nonlocal tokenizer
        tokenizer = kwargs["tokenizer"]
        key = data["session_id"]
        handle = current.set(key)
        sessions[key] = []
        try:
            return await original(client, url, model, data, **kwargs)
        finally:
            current.reset(handle)

    async def capture_turn(client, url, model, prompt, max_new):
        sessions[current.get()].append(prompt)
        return await one_turn(client, url, model, prompt, max_new)

    bindings.update(run_session=session, _one_turn=capture_turn)
    bindings["main"]()
    if tokenizer is not None:
        trace.write_text(json.dumps({
            key: tokenizer(prompts, add_special_tokens=False)["input_ids"]
            for key, prompts in sessions.items()
        }))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        del sys.argv[1]
        run_worker()
    elif sys.argv[1:2] == ["--client"]:
        _, _, source, destination, *args = sys.argv
        sys.argv = [source, *args]
        run_client(Path(source), Path(destination))
    else:
        if not os.environ.get("FINFER_BENCH_TRACE"):
            sys.exit("Set FINFER_BENCH_TRACE to the output plan trace path")
        launch()
