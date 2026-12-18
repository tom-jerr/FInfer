"""DSpark V2 theoretical roofline analysis, CUDA Graph step timing, and multi-prompt benchmark."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
import time

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
_PYTHON_ROOT = str(Path(__file__).resolve().parents[1] / "python")
sys.path[:] = [p for p in sys.path if p != _SCRIPT_DIR]
if _PYTHON_ROOT in sys.path:
    sys.path.remove(_PYTHON_ROOT)
sys.path.insert(0, _PYTHON_ROOT)

import torch
from transformers import AutoTokenizer

from finfer import DSparkDraftModel, EngineBuilder, Qwen3
from finfer.speculative import DSparkBudgetPlanner, SpsCostTable

_TARGET_DIR = "/home/lzy/models/Qwen3-4B-NVFP4"
_DRAFT_DIR = "/home/lzy/models/Qwen3-4B-DSpark-block7"
_DEFAULT_SPS = Path(__file__).resolve().parents[1] / "profiles" / "dspark_qwen3_4b_rtx4060_sps.json"
_NOMINAL_BW_GBPS = 256.0
_SUSTAINED_BW_GBPS = 207.2  # Calibrated in reports/qwen3_4b_nvfp4_sol.md
_PRIOR_EAGER_STEP_MS = 34.80

_PROMPTS: list[tuple[str, str]] = [
    ("json_months", "Return a JSON array of objects for all 12 months with fields id (1-12), name, and days."),
    ("bash_loop", "Write a bash script that loops from 1 to 100 and prints Fizz, Buzz, or FizzBuzz."),
    ("py_fib", "Write a clean Python function to generate the first n Fibonacci numbers iteratively."),
    ("cpp_bst", "Write a C++ function `Node* insert(Node* root, int key)` to insert a key into a Binary Search Tree."),
    ("sql_window", "Write a PostgreSQL query using a window function to rank employees by salary within each department."),
    ("yaml_k8s", "Write a concise Kubernetes Deployment and ClusterIP Service YAML for an nginx container on port 80."),
    ("math_deriv", "Find the derivative of f(x) = x^3 * sin(2x) + ln(x^2 + 1) step by step."),
    ("rust_trait", "Show a concise Rust example defining an Iterator over a Fibonacci sequence with a struct and Iterator impl."),
]


def _print_roofline() -> dict[str, float]:
    # Exact tensor weights for Qwen3-4B-NVFP4 + Qwen3-4B-DSpark-block7 (W=8, gamma=7):
    # Target 36L NVFP4 (~2,043.74 MB) + Target BF16 lm_head (151936*2560*2 = 777.91 MB)
    # Draft 5L BF16 (~1,009.25 MB) + Draft BF16 lm_head (777.91 MB)
    # Markov 7*w2 BF16 (7*151936*256*2 = 544.54 MB) + ctx_kv (fc+5*kv = 117.96 MB) + KV/attn@256 (~25 MB)
    target_36l_mb = 2043.74
    lm_head_mb = 151936 * 2560 * 2 / 1e6  # 777.91 MB (read once by target, once by draft)
    draft_5l_mb = 1009.25
    markov_7xw2_mb = 7 * (151936 * 256 * 2) / 1e6
    ctx_kv_mb = 117.96
    kv_attn_mb = 25.0
    total_mb = (
        target_36l_mb
        + lm_head_mb
        + draft_5l_mb
        + lm_head_mb
        + markov_7xw2_mb
        + ctx_kv_mb
        + kv_attn_mb
    )
    nom_ms = total_mb / _NOMINAL_BW_GBPS
    sust_ms = total_mb / _SUSTAINED_BW_GBPS
    print("=== Theoretical Roofline (RTX 4060 Laptop SM89, block=7, accepted=6) ===")
    print(
        f"Traffic/step (L=256, W=8): target_36L={target_36l_mb:.1f} MB + target_lm={lm_head_mb:.1f} MB "
        f"+ draft_5L={draft_5l_mb:.1f} MB + draft_lm={lm_head_mb:.1f} MB + markov_7xw2={markov_7xw2_mb:.1f} MB "
        f"+ ctx_kv={ctx_kv_mb:.1f} MB + kv_attn~{kv_attn_mb:.1f} MB = {total_mb:.1f} MB"
    )
    print(
        f"Nominal 256.0 GB/s ceiling : {nom_ms:.2f} ms/step ({1000/nom_ms:.2f} steps/s) -> "
        f"{7*1000/nom_ms:.1f} tok/s (7 emitted: 6+1) | {6*1000/nom_ms:.1f} tok/s (6 emitted)"
    )
    print(
        f"Sustained 207.2 GB/s ceiling: {sust_ms:.2f} ms/step ({1000/sust_ms:.2f} steps/s) -> "
        f"{7*1000/sust_ms:.1f} tok/s (7 emitted: 6+1) | {6*1000/sust_ms:.1f} tok/s (6 emitted)"
    )
    return {
        "total_mb": total_mb,
        "nom_ms": nom_ms,
        "sust_ms": sust_ms,
    }


def _profile_steady_step(*, enable_cuda_graph: bool, prompt_len: int = 128, warmup: int = 5, iters: int = 20) -> dict[str, float]:
    gc.collect()
    torch.cuda.empty_cache()
    eng = EngineBuilder(
        model=Qwen3(_TARGET_DIR, device="cuda"),
        draft_model=DSparkDraftModel(_DRAFT_DIR),
        max_batch=1,
        max_seq_len=prompt_len + 256,
        max_prefill_tokens=max(64, prompt_len),
        vram_budget_gb=5.5,
        enable_cuda_graph=enable_cuda_graph,
        cuda_graph_buckets=(1,) if enable_cuda_graph else None,
        enable_overlap=True,
        spec_burst_steps=8 if enable_cuda_graph else 1,
    ).build()
    try:
        ex = eng.executor
        runner = ex.spec_runner
        assert runner is not None
        prompt = ([785, 6722, 315, 9625, 374] * (prompt_len // 5 + 1))[:prompt_len]
        eng.submit(prompt, max_new_tokens=16, temperature=0.0, top_k=1, ignore_eos=True)
        assert eng.step_with_outputs() is not None
        hdr = ex.core.schedule_step(0, allow_mixed=False)
        assert hdr is not None
        plan_view = ex.plan_ring.view(hdr[0], hdr)
        ex.kv_store.apply_page_deltas(plan_view, ex.kv_pool)
        runner.configure_slot_limits([0], [prompt_len + 1000], [True], reset_stopped=True)
        runner.configure_slot_sampling([0], [0.0], [1], [1.0], [0])

        full_times: list[float] = []
        sub_times: dict[str, list[float]] = {k: [] for k in ("draft_bb", "draft_tail", "verify_fwd", "verify_epi")}
        for i in range(warmup + iters):
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            if i >= warmup:
                ev_s.record()
            runner.launch_decode_device(plan_view, initial_state=True, buf_idx=i & 1, defer_injection=False)
            if i >= warmup:
                ev_e.record()
                ev_e.synchronize()
                full_times.append(ev_s.elapsed_time(ev_e))

        if enable_cuda_graph and 1 in runner._draft_backbone_graphs:
            vkey = (1, 8, runner.verify_mode)
            for i in range(warmup + iters):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e2 = torch.cuda.Event(enable_timing=True)
                e3 = torch.cuda.Event(enable_timing=True)
                e4 = torch.cuda.Event(enable_timing=True)
                runner.launch_decode_device(plan_view, initial_state=True, buf_idx=0, defer_injection=True)
                torch.cuda.synchronize()
                if i >= warmup:
                    e0.record()
                runner._draft_backbone_graphs[1].replay()
                if i >= warmup:
                    e1.record()
                runner._draft_greedy_tail_graphs[1].replay()
                if i >= warmup:
                    e2.record()
                runner._verify_forward_graphs[vkey].replay()
                if i >= warmup:
                    e3.record()
                runner._verify_greedy_epilogue_graphs[vkey].replay()
                if i >= warmup:
                    e4.record()
                    e4.synchronize()
                    sub_times["draft_bb"].append(e0.elapsed_time(e1))
                    sub_times["draft_tail"].append(e1.elapsed_time(e2))
                    sub_times["verify_fwd"].append(e2.elapsed_time(e3))
                    sub_times["verify_epi"].append(e3.elapsed_time(e4))

        ex._abort_spec_steps([int(plan_view.step_id)])
        while_ms: dict[str, float] = {}
        if enable_cuda_graph and 1 in runner._persistent_graphs:
            eng.submit(prompt, max_new_tokens=200, temperature=0.0, top_k=1, ignore_eos=True)
            assert eng.step_with_outputs() is not None
            b_res = ex.core.schedule_decode_burst(0, 8)
            assert b_res is not None
            hdr_b, rlens_b = b_res
            pv_b = ex.plan_ring.view(hdr_b[0], hdr_b)
            ex.kv_store.apply_page_deltas(pv_b, ex.kv_pool)
            runner.configure_slot_limits([0], [prompt_len + 1000], [True], reset_stopped=True)
            runner.configure_slot_sampling([0], [0.0], [1], [1.0], [0])
            for m_steps in (1, 4, 8):
                per_step: list[float] = []
                for idx_m in range(2 + 5):
                    e_s = torch.cuda.Event(enable_timing=True)
                    e_e = torch.cuda.Event(enable_timing=True)
                    if idx_m >= 2:
                        e_s.record()
                    _, _, infos_m = runner.launch_persistent_burst(
                        pv_b, rlens_b, max_steps=m_steps
                    )
                    if idx_m >= 2:
                        e_e.record()
                        e_e.synchronize()
                        assert len(infos_m) == m_steps
                        per_step.append(e_s.elapsed_time(e_e) / len(infos_m))
                while_ms[f"while_m{m_steps}_ms"] = statistics.median(per_step)
            ex._abort_spec_steps([int(pv_b.step_id)])
        out = {
            "median_ms": statistics.median(full_times),
            "mean_ms": statistics.fmean(full_times),
            "vram_alloc_gib": torch.cuda.max_memory_allocated() / (1024**3),
            "vram_res_gib": torch.cuda.max_memory_reserved() / (1024**3),
        }
        out.update(while_ms)
        for k, vals in sub_times.items():
            if vals:
                out[k] = statistics.median(vals)
        return out
    finally:
        eng.close()
        del eng
        gc.collect()
        torch.cuda.empty_cache()


def _run_prompts(
    prompt_ids_list: list[tuple[str, list[int]]],
    *,
    draft: bool,
    enable_cuda_graph: bool,
    overlap: bool,
    planner=None,
    verify_mode: str = "compact",
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_k: int = 1,
    top_p: float = 1.0,
    seed: int = 0,
    ignore_eos: bool = True,
    persistent_burst_steps: int | None = None,
) -> list[dict]:
    gc.collect()
    torch.cuda.empty_cache()
    max_p = max(len(p) for _, p in prompt_ids_list)
    kwargs = dict(
        model=Qwen3(_TARGET_DIR, device="cuda"),
        max_batch=1,
        max_seq_len=max_p + max_new_tokens + 16,
        max_prefill_tokens=max(64, max_p),
        vram_budget_gb=5.5,
        enable_cuda_graph=enable_cuda_graph,
        cuda_graph_buckets=(1,) if enable_cuda_graph else None,
        enable_overlap=overlap,
        enable_mixed_batch=False,
        spec_burst_steps=1 if persistent_burst_steps is None else int(persistent_burst_steps),
    )
    if draft:
        kwargs.update(
            draft_model=DSparkDraftModel(_DRAFT_DIR),
            draft_budget_planner=planner,
            draft_verify_mode=verify_mode,
        )
    eng = EngineBuilder(**kwargs).build()
    rows: list[dict] = []
    try:
        ex = eng.executor
        runner = ex.spec_runner
        for idx, (name, pids) in enumerate(prompt_ids_list):
            if idx == 0:
                # One tiny warmup so lazy FlashInfer JIT caches don't skew prompt 0 timing.
                w_rid, _, _ = eng.submit(pids[:8], max_new_tokens=4, temperature=0.0, top_k=1, ignore_eos=True)
                eng.run_until_done(
                    overlap=overlap,
                    persistent_burst_steps=persistent_burst_steps,
                )
                _ = eng.outputs(w_rid)
            if runner is not None:
                runner.last_counts = []
                runner.last_verify_lens = []
            last_margins = runner.last_verify_margins if runner is not None else None
            counts_trace: list[int] = []
            vlens_trace: list[int] = []
            margins_min_trace: list[float] = []
            burst_launches = 0

            def _on_burst_step(_step_idx: int, info: dict) -> None:
                if not info["eff_counts"][0]:
                    return
                # Compare proposal quality before the output length/EOS cap, as in overlap.
                counts_trace.append(int(info["raw_counts"][0]))
                vlens_trace.append(int(info["verify_lens"][0]))
                margins_min_trace.append(float(info["min_margin"]))

            rid, _, _ = eng.submit(
                pids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed + idx,
                ignore_eos=ignore_eos,
            )
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            while eng.live_requests() > 0 or ex._pending_spec_decode is not None or ex._pending_decode is not None:
                if persistent_burst_steps is not None:
                    before_n = len(counts_trace)
                    res = eng.step_persistent_with_outputs(
                        burst_steps=persistent_burst_steps,
                        on_step_tokens=_on_burst_step,
                    )
                    assert res is not None
                    if len(counts_trace) > before_n:
                        burst_launches += 1
                else:
                    res = eng.step_overlap_with_outputs() if overlap else eng.step_with_outputs()
                    assert res is not None
                    if runner is not None and runner.last_verify_margins is not last_margins:
                        last_margins = runner.last_verify_margins
                        if runner.last_counts:
                            counts_trace.append(int(runner.last_counts[0]))
                        if runner.last_verify_lens:
                            vlens_trace.append(int(runner.last_verify_lens[0]))
                        if runner.last_verify_margin_min is not None:
                            margins_min_trace.append(float(runner.last_verify_margin_min))
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            out_toks = list(eng.outputs(rid).token_ids)
            assert eng.active_pages() == 0
            assert ex.core.leaked_pages() == 0

            acc_list = [max(0, c - 1) for c in counts_trace]
            vlen_eff = vlens_trace if vlens_trace else [8] * len(counts_trace)
            # Include the first rejection. An anchor-only step compares no proposals.
            denom_list = [min(a + 1, v - 1) for a, v in zip(acc_list, vlen_eff, strict=True)]
            alpha = (sum(acc_list) / sum(denom_list)) if sum(denom_list) > 0 else 0.0
            mean_acc = (sum(acc_list) / len(acc_list)) if acc_list else 0.0
            mean_emit = (sum(counts_trace) / len(counts_trace)) if counts_trace else 1.0
            if persistent_burst_steps is not None:
                graph_launches = burst_launches
            elif enable_cuda_graph and draft:
                graph_launches = 4 * len(counts_trace)
            else:
                graph_launches = len(out_toks) if enable_cuda_graph else 0
            rows.append(
                {
                    "name": name,
                    "prompt_len": len(pids),
                    "tokens": out_toks,
                    "n_gen": len(out_toks),
                    "elapsed_s": elapsed,
                    "tok_per_s": len(out_toks) / elapsed if elapsed > 0 else 0.0,
                    "decode_steps": len(counts_trace),
                    "graph_launches": graph_launches,
                    "step_ms": (elapsed * 1000.0 / len(counts_trace)) if counts_trace else 0.0,
                    "sum_acc": sum(acc_list),
                    "sum_denom": sum(denom_list),
                    "alpha": alpha,
                    "mean_acc": mean_acc,
                    "mean_emit": mean_emit,
                    "mean_vl": statistics.fmean(vlens_trace) if vlens_trace else 8.0,
                    "min_margin": min(margins_min_trace) if margins_min_trace else None,
                    "counts_trace": counts_trace,
                    "margins_by_step": margins_min_trace,
                }
            )
    finally:
        vram_res = torch.cuda.max_memory_reserved() / (1024**3)
        eng.close()
        del eng
        gc.collect()
        torch.cuda.empty_cache()
        for r in rows:
            r["max_vram_res_gib"] = vram_res
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--sps-json", type=Path, default=_DEFAULT_SPS)
    args = parser.parse_args()

    roof = _print_roofline()

    print("\n=== Steady-State Decode Step Benchmark (bs=1, W=8, L=128) ===")
    eager_prof = _profile_steady_step(enable_cuda_graph=False)
    graph_prof = _profile_steady_step(enable_cuda_graph=True)
    sust_pct = 100.0 * roof["sust_ms"] / graph_prof["median_ms"]
    nom_pct = 100.0 * roof["nom_ms"] / graph_prof["median_ms"]
    proj7 = 7.0 * 1000.0 / graph_prof["median_ms"]
    proj6 = 6.0 * 1000.0 / graph_prof["median_ms"]
    print(f"Prior eager baseline       : {_PRIOR_EAGER_STEP_MS:.2f} ms/step ({1000/_PRIOR_EAGER_STEP_MS:.2f} steps/s)")
    print(f"Fused kernels eager        : {eager_prof['median_ms']:.2f} ms/step ({1000/eager_prof['median_ms']:.2f} steps/s)")
    print(
        f"Fused kernels + CUDA Graph : {graph_prof['median_ms']:.2f} ms/step ({1000/graph_prof['median_ms']:.2f} steps/s) "
        f"| speedup={_PRIOR_EAGER_STEP_MS / graph_prof['median_ms']:.2f}x"
    )
    print(
        f"Sub-phases (median)        : draft_bb={graph_prof.get('draft_bb', 0):.2f}ms "
        f"draft_tail={graph_prof.get('draft_tail', 0):.2f}ms "
        f"verify_fwd={graph_prof.get('verify_fwd', 0):.2f}ms "
        f"verify_epi={graph_prof.get('verify_epi', 0):.2f}ms"
    )
    print(
        f"Ceiling efficiency         : {sust_pct:.1f}% of sustained (207.2 GB/s), "
        f"{nom_pct:.1f}% of nominal (256.0 GB/s)"
    )
    print(
        f"Projected @ block=7,acc=6  : {proj7:.1f} tok/s (7 emitted) | {proj6:.1f} tok/s (6 emitted)"
    )
    print(
        f"Peak VRAM allocated/res    : {graph_prof['vram_alloc_gib']:.2f} / {graph_prof['vram_res_gib']:.2f} GiB (budget 5.50 GiB)"
    )
    for m_steps in (1, 4, 8):
        key = f"while_m{m_steps}_ms"
        if key in graph_prof:
            wm = graph_prof[key]
            print(
                f"Persistent WHILE (M={m_steps})     : {wm:.2f} ms/step ({1000/wm:.2f} steps/s, "
                f"{100.0 * roof['sust_ms'] / wm:.1f}% of sustained roofline)"
            )

    tok = AutoTokenizer.from_pretrained(_TARGET_DIR, trust_remote_code=False)
    prompts_tok: list[tuple[str, list[int]]] = []
    for name, text in _PROMPTS:
        enc = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
        )
        ids = enc["input_ids"] if hasattr(enc, "keys") else enc
        prompts_tok.append((name, [int(t) for t in ids]))

    print(f"\n=== Multi-Prompt Suite ({len(prompts_tok)} prompts, max_new_tokens={args.max_new_tokens}, bs=1) ===")
    base_rows = _run_prompts(
        prompts_tok, draft=False, enable_cuda_graph=True, overlap=True, max_new_tokens=args.max_new_tokens
    )
    eager_rows = _run_prompts(
        prompts_tok, draft=True, enable_cuda_graph=False, overlap=False, max_new_tokens=args.max_new_tokens
    )
    graph_sync_rows = _run_prompts(
        prompts_tok, draft=True, enable_cuda_graph=True, overlap=False, max_new_tokens=args.max_new_tokens
    )
    graph_ov_rows = _run_prompts(
        prompts_tok, draft=True, enable_cuda_graph=True, overlap=True, max_new_tokens=args.max_new_tokens
    )
    while_m1_rows = _run_prompts(
        prompts_tok,
        draft=True,
        enable_cuda_graph=True,
        overlap=True,
        max_new_tokens=args.max_new_tokens,
        persistent_burst_steps=1,
    )
    while_m4_rows = _run_prompts(
        prompts_tok,
        draft=True,
        enable_cuda_graph=True,
        overlap=True,
        max_new_tokens=args.max_new_tokens,
        persistent_burst_steps=4,
    )
    while_m8_rows = _run_prompts(
        prompts_tok,
        draft=True,
        enable_cuda_graph=True,
        overlap=True,
        max_new_tokens=args.max_new_tokens,
        persistent_burst_steps=8,
    )

    sps_rows = None
    while_m1_switch_rows = None
    while_m8_switch_rows = None
    if args.sps_json.is_file():
        sps_tbl = SpsCostTable.from_json(args.sps_json)
        planner = DSparkBudgetPlanner(gamma=7, width=8, sps_table=sps_tbl, tiers=(1, 2, 4, 6, 8))
        sps_rows = _run_prompts(
            prompts_tok,
            draft=True,
            enable_cuda_graph=True,
            overlap=True,
            planner=planner,
            verify_mode="compact",
            max_new_tokens=args.max_new_tokens,
        )
        while_m1_switch_rows = _run_prompts(
            prompts_tok,
            draft=True,
            enable_cuda_graph=True,
            overlap=True,
            planner=planner,
            verify_mode="compact",
            max_new_tokens=args.max_new_tokens,
            persistent_burst_steps=1,
        )
        while_m8_switch_rows = _run_prompts(
            prompts_tok,
            draft=True,
            enable_cuda_graph=True,
            overlap=True,
            planner=planner,
            verify_mode="compact",
            max_new_tokens=args.max_new_tokens,
            persistent_burst_steps=8,
        )

    st_sync = _run_prompts(
        prompts_tok[:4],
        draft=True,
        enable_cuda_graph=True,
        overlap=False,
        max_new_tokens=64,
        temperature=0.8,
        top_k=20,
        top_p=0.95,
        seed=1234,
    )
    st_ov = _run_prompts(
        prompts_tok[:4],
        draft=True,
        enable_cuda_graph=True,
        overlap=True,
        max_new_tokens=64,
        temperature=0.8,
        top_k=20,
        top_p=0.95,
        seed=1234,
    )

    print("\n--- Per-Prompt Consistency & Speculation Telemetry ---")
    tot_acc = 0
    tot_denom = 0
    tot_steps = 0
    tot_gen = 0
    tot_t = 0.0
    base_gen = 0
    base_t = 0.0
    exact_vs_base = 0
    sw_exact_vs_ov = 0
    for i, (b, e, gs, go, wm1, wm4, wm8) in enumerate(
        zip(base_rows, eager_rows, graph_sync_rows, graph_ov_rows, while_m1_rows, while_m4_rows, while_m8_rows)
    ):
        assert e["tokens"] == gs["tokens"], f"{go['name']}: eager != graph_sync"
        assert gs["tokens"] == go["tokens"], f"{go['name']}: graph_sync != graph_overlap"
        assert wm1["tokens"] == go["tokens"], f"{go['name']}: while_m1 != graph_overlap"
        assert wm4["tokens"] == go["tokens"], f"{go['name']}: while_m4 != graph_overlap"
        assert wm8["tokens"] == go["tokens"], f"{go['name']}: while_m8 != graph_overlap"
        if while_m1_switch_rows is not None and while_m8_switch_rows is not None:
            assert while_m8_switch_rows[i]["tokens"] == while_m1_switch_rows[i]["tokens"], (
                f"{go['name']}: while_m8_switch != while_m1_switch"
            )
        assert st_sync[i]["tokens"] == st_ov[i]["tokens"] if i < 4 else True
        diff_idx = next((j for j, (x, y) in enumerate(zip(go["tokens"], b["tokens"])) if x != y), None)
        if diff_idx is None:
            exact_vs_base += 1
            div_str = "exact==base"
        else:
            pos = 1  # token 0 comes from prefill
            step_m = go["min_margin"]
            for c, sm in zip(go["counts_trace"], go["margins_by_step"]):
                if pos <= diff_idx < pos + c:
                    step_m = sm
                    break
                pos += c
            div_str = f"div@{diff_idx}(stepMinM={step_m:.3f})"
        tot_acc += go["sum_acc"]
        tot_denom += go["sum_denom"]
        tot_steps += go["decode_steps"]
        tot_gen += go["n_gen"]
        tot_t += go["elapsed_s"]
        base_gen += b["n_gen"]
        base_t += b["elapsed_s"]
        sps_str = ""
        if sps_rows is not None:
            sr = sps_rows[i]
            sps_eq = "==" if sr["tokens"] == go["tokens"] else "!="
            sps_str = f" | sps={sr['tok_per_s']:6.1f}tok/s(vl={sr['mean_vl']:.1f},{sps_eq})"
        if while_m8_switch_rows is not None:
            swr = while_m8_switch_rows[i]
            sw_diff = next((j for j, (x, y) in enumerate(zip(swr["tokens"], go["tokens"])) if x != y), None)
            if sw_diff is None:
                sw_exact_vs_ov += 1
                sw_tag = "=="
            else:
                sw_pos = 1
                sw_m = swr["min_margin"]
                for sc, sm in zip(swr["counts_trace"], swr["margins_by_step"]):
                    if sw_pos <= sw_diff < sw_pos + sc:
                        sw_m = sm
                        break
                    sw_pos += sc
                sw_tag = f"div@{sw_diff}(m={sw_m:.3f})"
            sps_str += f" | sw8={swr['tok_per_s']:6.1f}tok/s(vl={swr['mean_vl']:.1f},{sw_tag})"
        print(
            f"{go['name']:12s}: alpha={go['alpha']:.3f} acc={go['mean_acc']:.2f}/7 emit={go['mean_emit']:.2f} "
            f"step={go['step_ms']:5.2f}ms dspark={go['tok_per_s']:6.1f}tok/s base={b['tok_per_s']:5.1f}tok/s "
            f"[{div_str}]{sps_str}"
        )

    overall_alpha = tot_acc / tot_denom if tot_denom > 0 else 0.0
    overall_acc = tot_acc / tot_steps if tot_steps > 0 else 0.0
    overall_dspark_tps = tot_gen / tot_t if tot_t > 0 else 0.0
    overall_base_tps = base_gen / base_t if base_t > 0 else 0.0
    stoch_ok = all(a["tokens"] == b["tokens"] for a, b in zip(st_sync, st_ov))
    print("\n--- Summary ---")
    print(f"DSpark verify-all greedy parity (eager==sync==ov==while1==4==8): PASS ({len(prompts_tok)}/{len(prompts_tok)})")
    if while_m8_switch_rows is not None:
        print(f"DSpark GPU SWITCH burst parity (while1_switch==while8_switch)  : PASS ({len(prompts_tok)}/{len(prompts_tok)}) | vs W=8 exact={sw_exact_vs_ov}/{len(prompts_tok)}")
    print(f"DSpark stochastic fixed-seed parity (sync==ov, n=4)          : {'PASS' if stoch_ok else 'FAIL'}")
    print(f"DSpark greedy vs non-speculative baseline exact matches       : {exact_vs_base}/{len(prompts_tok)}")
    print(f"Overall token acceptance alpha = {overall_alpha:.3f} | mean_acc = {overall_acc:.2f}/7")
    print(
        f"Aggregate end-to-end throughput: DSpark={overall_dspark_tps:.1f} tok/s vs Baseline={overall_base_tps:.1f} tok/s "
        f"({overall_dspark_tps / overall_base_tps:.2f}x)"
    )
    print("\n--- Persistent WHILE + SWITCH vs 4-Graph Overlap (8 prompts aggregate) ---")
    compare_modes: list[tuple[str, list[dict]]] = [
        ("4-graph overlap", graph_ov_rows),
        ("WHILE (M=1, verify-all)", while_m1_rows),
        ("WHILE (M=4, verify-all)", while_m4_rows),
        ("WHILE (M=8, verify-all)", while_m8_rows),
    ]
    if sps_rows is not None:
        compare_modes.append(("4-graph overlap + SPS", sps_rows))
    if while_m1_switch_rows is not None:
        compare_modes.append(("WHILE (M=1) + GPU SWITCH", while_m1_switch_rows))
    if while_m8_switch_rows is not None:
        compare_modes.append(("WHILE (M=8) + GPU SWITCH", while_m8_switch_rows))
    for label, mrows in compare_modes:
        m_gen = sum(r["n_gen"] for r in mrows)
        m_t = sum(r["elapsed_s"] for r in mrows)
        m_steps = sum(r["decode_steps"] for r in mrows)
        m_launches = sum(r["graph_launches"] for r in mrows)
        m_acc = sum(r["sum_acc"] for r in mrows)
        m_den = sum(r["sum_denom"] for r in mrows)
        m_vl = statistics.fmean(r["mean_vl"] for r in mrows)
        m_vram = max(r["max_vram_res_gib"] for r in mrows)
        m_step_ms = (m_t * 1000.0 / m_steps) if m_steps > 0 else 0.0
        m_tps = (m_gen / m_t) if m_t > 0 else 0.0
        m_alpha = (m_acc / m_den) if m_den > 0 else 0.0
        m_roof_pct = (100.0 * roof["sust_ms"] / m_step_ms) if m_step_ms > 0 else 0.0
        print(
            f"{label:26s}: {m_tps:6.1f} tok/s ({m_tps / overall_base_tps:.2f}x) | "
            f"{m_step_ms:5.2f} ms/step ({m_roof_pct:5.1f}%sust) | "
            f"launches={m_launches:4d} (steps={m_steps:3d}) | vl={m_vl:.2f} alpha={m_alpha:.3f} | vram={m_vram:.2f}GiB"
        )


if __name__ == "__main__":
    main()
