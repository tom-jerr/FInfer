#!/usr/bin/env python3
"""Profile finfer-v2 Qwen3-0.6B per-step latency and stage breakdown against L1/L2 ceilings."""

from __future__ import annotations

import statistics
import time
import sys
from pathlib import Path

_PYTHON_ROOT = str(Path(__file__).resolve().parents[1] / "python")
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

import torch

from finfer import EngineBuilder, FlashInferAttention, Qwen3, SingleGPU

MODEL_DIR = "/home/lzy/models/Qwen3-0.6B"


def _time_prefill(engine, prompt_len: int, reps: int = 5) -> float:
    ex = engine.executor
    # Warmup (max_new_tokens=2 so request enters Decoding cleanly before cancel)
    for w in range(2):
        prompt = [100 + w * 4096 + i for i in range(prompt_len)]
        _, slot, gen = ex.submit(prompt, max_new_tokens=2, priority=0)
        ex.step()
        if (slot, gen) in ex._active_by_slot:
            ex.cancel(slot, gen)
    torch.cuda.synchronize()

    times = []
    for r in range(reps):
        prompt = [20000 + r * 4096 + i for i in range(prompt_len)]
        _, slot, gen = ex.submit(prompt, max_new_tokens=2, priority=0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ex.step()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        if (slot, gen) in ex._active_by_slot:
            ex.cancel(slot, gen)
        times.append((t1 - t0) * 1000.0)
    return statistics.median(times)


def _time_decode(engine, batch_size: int, ctx_len: int = 512, steps: int = 20) -> dict[str, float]:
    ex = engine.executor
    handles = []
    for b in range(batch_size):
        # Distinct prompts to ensure all `batch_size` stay in decode without cache eviction overlap.
        prompt = [2000 + b * 2048 + i for i in range(ctx_len)]
        _, slot, gen = ex.submit(prompt, max_new_tokens=steps + 8, ignore_eos=True)
        handles.append((slot, gen))
    # Run prefill for all requests
    while any(len(r.token_ids) == 0 for r in [ex._requests[ex._active_by_slot[h]] for h in handles]):
        ex.step()
    # Warmup 3 decode steps
    for _ in range(3):
        ex.step()
    torch.cuda.synchronize()

    t_sched: list[float] = []
    t_delta: list[float] = []
    t_kvprep: list[float] = []
    t_attnprep: list[float] = []
    t_fwd: list[float] = []
    t_samp: list[float] = []
    t_comp: list[float] = []
    t_total: list[float] = []

    for _ in range(steps):
        torch.cuda.synchronize()
        s0 = time.perf_counter()
        hdr = ex.core.schedule_step(0)
        s1 = time.perf_counter()
        assert hdr is not None
        ring_slot, step_id, *_ = hdr
        pv = ex.plan_ring.view(ring_slot, hdr)

        ex.kv_store.apply_page_deltas(pv, ex.kv_pool)
        s2 = time.perf_counter()

        bucket = ex._pick_decode_bucket(int(pv.num_requests), pv)
        shared_meta = None
        if hasattr(ex.kv_store, "prepare"):
            ex.kv_store.prepare(pv, ex.kv_pool, pad_to_batch=bucket)
            if bucket is not None and hasattr(ex.kv_store, "_meta"):
                shared_meta = (
                    ex.kv_store._meta,
                    ex.kv_store._prepared_total_pages,
                    ex.kv_store._prepared_pin_slot,
                )
        s3 = time.perf_counter()

        if bucket is not None:
            ex.attention.prepare(pv, ex.kv_pool, pad_to_batch=bucket, shared_meta=shared_meta)
            s4 = time.perf_counter()
            n_req = int(pv.num_requests)
            ex._graph_input_ids[bucket][:n_req].copy_(pv.token_ids[:n_req], non_blocking=True)
            ex._decode_graphs[bucket].replay()
            logits = ex._graph_logits[bucket][:n_req]
        else:
            ex.attention.prepare(pv, ex.kv_pool)
            s4 = time.perf_counter()
            logits = ex.model.forward_step(pv, ex.kv_pool, ex.attention, ex.kv_store)
        s5 = time.perf_counter()

        req_slots = pv.req_slots.tolist()
        req_gens = pv.req_generations.tolist()
        seq_lens_list = pv.seq_lens.tolist()
        recs = [ex._requests[ex._active_by_slot[(int(s), int(g))]] for s, g in zip(req_slots, req_gens)]
        sampled = ex._sample_batch(logits, recs, pv.seq_lens)
        s6 = time.perf_counter()

        emitted = ex.core.complete_step(step_id, sampled, 0)
        for req_id, tok_id, fin_flag in emitted:
            rec = ex._requests[int(req_id)]
            rec.token_ids.append(int(tok_id))
            if fin_flag:
                rec.finished = True
                ex._active_by_slot.pop((rec.slot, rec.gen), None)
        torch.cuda.synchronize()
        s7 = time.perf_counter()

        t_sched.append((s1 - s0) * 1000.0)
        t_delta.append((s2 - s1) * 1000.0)
        t_kvprep.append((s3 - s2) * 1000.0)
        t_attnprep.append((s4 - s3) * 1000.0)
        t_fwd.append((s5 - s4) * 1000.0)
        t_samp.append((s6 - s5) * 1000.0)
        t_comp.append((s7 - s6) * 1000.0)
        t_total.append((s7 - s0) * 1000.0)

    for slot, gen in handles:
        if (slot, gen) in ex._active_by_slot:
            ex.cancel(slot, gen)

    med = statistics.median(t_total)
    return {
        "total_ms": med,
        "tok_s": batch_size * 1000.0 / med,
        "sched_ms": statistics.median(t_sched),
        "delta_ms": statistics.median(t_delta),
        "kvprep_ms": statistics.median(t_kvprep),
        "attnprep_ms": statistics.median(t_attnprep),
        "fwd_ms": statistics.median(t_fwd),
        "samp_ms": statistics.median(t_samp),
        "complete_ms": statistics.median(t_comp),
    }


def main() -> None:
    engine = EngineBuilder(
        model=Qwen3(MODEL_DIR, dtype=torch.bfloat16, device="cuda"),
        parallel=SingleGPU(),
        attention=FlashInferAttention(),
        max_batch=8,
        max_seq_len=8192,
        max_prefill_tokens=2048,
    ).build()

    print("=== Prefill (ctx=0) ===")
    for t in (512, 1024, 2048):
        ms = _time_prefill(engine, t)
        print(f"T={t:4d}: {ms:7.3f} ms ({t * 1000.0 / ms:8.1f} tok/s)")

    print("\n=== Decode (ctx=512) ===")
    for b in (1, 4, 8):
        res = _time_decode(engine, b, ctx_len=512, steps=16)
        print(
            f"B={b}: total={res['total_ms']:6.3f} ms ({res['tok_s']:6.1f} tok/s) | "
            f"sched={res['sched_ms']:.3f} delta={res['delta_ms']:.3f} kvp={res['kvprep_ms']:.3f} "
            f"aprep={res['attnprep_ms']:.3f} fwd={res['fwd_ms']:.3f} samp={res['samp_ms']:.3f} "
            f"comp={res['complete_ms']:.3f}"
        )


if __name__ == "__main__":
    main()
