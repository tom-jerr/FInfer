"""Time DSpark greedy graphs with fixed inputs and estimate one-pass DRAM traffic."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import torch

from finfer import DSparkDraftModel, EngineBuilder, Qwen3
from finfer.speculative import DSparkBudgetPlanner
from sim_qwen3_4b_nvfp4 import Model


def traffic_estimate(args, draft, pool, context):
    """One weight sweep and one KV read per request. Excludes activation traffic."""
    target = Model.load(Path(args.model) / "config.json")
    d = Model.load(Path(args.draft_model) / "config.json")
    backbone = d.layers * sum(n * k for n, k in d.shapes().values())
    heads = draft.draft_vocab_size * (d.hidden + draft.config.markov_rank)
    inject = d.hidden * (len(draft.target_layer_ids) * d.hidden + 2 * d.layers * d.kv_dim)
    weights = target.projection_weights + target.head_weight + 2 * (backbone + heads + inject)
    kv = sum(context) * (target.kv_bytes(pool.kv_cache.element_size()) + draft.kv_bytes_per_token())
    return dict(weight_bytes=weights, kv_bytes=kv, bandwidth_gbs=args.bandwidth_gbs,
                one_pass_ms=(weights + kv) / (args.bandwidth_gbs * 1e6))


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/home/lzy/models/Qwen3-4B-NVFP4")
    parser.add_argument("--draft-model", default="/home/lzy/models/Qwen3-4B-DSpark-block7")
    parser.add_argument("--draft-vocab-json", type=Path)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--prompt-len", type=int, default=1363)
    parser.add_argument("--rows", type=int, nargs="+")
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--profile-range", action="store_true")
    parser.add_argument("--compare-single", action="store_true", help="also capture and interleave a single graph")
    parser.add_argument("--bandwidth-gbs", type=float, help="measured GB/s for the NVFP4 + BF16 draft estimate")
    args = parser.parse_args()
    bs, length = args.batch, args.prompt_len
    ids = json.loads(args.draft_vocab_json.read_text()) if args.draft_vocab_json else None
    draft = DSparkDraftModel(args.draft_model, draft_vocab_ids=ids)
    rows = args.rows or [bs * draft.verify_width]
    if args.warmup < 0 or min(bs, length, args.iters) < 1 or not all(
        bs <= n <= bs * draft.verify_width for n in rows
    ):
        parser.error("positive batch, length, iterations and batch <= rows <= batch * width required")
    target = Qwen3(args.model, device="cuda")
    if args.bandwidth_gbs is not None and (args.bandwidth_gbs <= 0 or not target.is_nvfp4):
        parser.error("--bandwidth-gbs requires a positive rate and an NVFP4 target")
    engine = EngineBuilder(
        model=target, draft_model=draft,
        max_batch=bs, max_seq_len=length + 32, max_prefill_tokens=length + bs,
        vram_budget_gb=5.5, cuda_graph_buckets=(bs,),
        draft_graph_mode="single" if args.compare_single else "split",
        draft_budget_planner=DSparkBudgetPlanner(gamma=draft.config.gamma, tiers=rows),
    ).build()
    try:
        ex = engine.executor
        runner = ex.spec_runner
        # Stagger arrivals to keep prefill scratch bounded and exercise mixed rows.
        for b in range(bs):
            prompt = ([785 + b, 6722, 315, 9625, 374] * (length // 5 + 1))[:length]
            engine.submit(prompt, max_new_tokens=32, temperature=0.0, ignore_eos=True)
            engine.step_with_outputs()
        hdr = ex.core.schedule_step(0, allow_mixed=False)
        plan = ex.plan_ring.view(hdr[0], hdr)
        assert plan.num_requests == bs and not plan.is_prefill
        ex.kv_store.apply_page_deltas(plan, ex.kv_pool)
        state = runner.device_state
        state.req_slots_buf.copy_(plan.req_slots)
        slots = state.req_slots_buf
        ctx = (plan.seq_lens.long() - draft.verify_width).cuda()
        anchors = plan.token_ids.long().view(bs, -1)[:, 0].contiguous().cuda()
        assert torch.equal(slots, torch.arange(bs, device="cuda"))
        context = ctx.tolist()
        if args.bandwidth_gbs:
            print(json.dumps(traffic_estimate(args, draft, ex.kv_pool, context)), flush=True)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        for n in rows:
            key = (bs, n, "compact")
            split = (runner._draft_backbone_graphs[bs], runner._draft_greedy_tail_graphs[bs],
                     runner._verify_forward_graphs[key], runner._verify_greedy_epilogue_graphs[key])
            modes = [("split", split)]
            if args.compare_single:
                modes.append(("single", (runner._greedy_graphs[key],)))
            samples = {label: [] for label, _ in modes}
            phases = [[] for _ in split]
            for i in range(args.warmup + args.iters):
                if i == args.warmup and args.profile_range:
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStart()
                for label, graphs in (reversed(modes) if i % 2 else modes):
                    state.context_len.copy_(ctx)
                    state.anchor.copy_(anchors)
                    with torch.cuda.nvtx.range(label):
                        events[0].record()
                        for graph in graphs:
                            graph.replay()
                        events[-1].record()
                        events[-1].synchronize()
                    if i >= args.warmup:
                        samples[label].append(events[0].elapsed_time(events[-1]))
            if args.profile_range:
                torch.cuda.cudart().cudaProfilerStop()
            # Keep intermediate events out of the paired measurement.
            for _ in range(min(10, args.iters)):
                state.context_len.copy_(ctx)
                state.anchor.copy_(anchors)
                events[0].record()
                for j, graph in enumerate(split, 1):
                    graph.replay()
                    events[j].record()
                events[-1].synchronize()
                for j, phase in enumerate(phases):
                    phase.append(events[j].elapsed_time(events[j + 1]))
            result = dict(
                batch=bs, rows=n, draft_vocab=draft.draft_vocab_size, context=context,
                split_ms=median(samples["split"]),
                split_phase_ms=dict(zip(("backbone", "markov", "target", "accept_kv"), map(median, phases))),
            )
            if args.compare_single:
                result["single_ms"] = median(samples["single"])
                result["paired_delta_ms"] = median(a - b for a, b in zip(samples["single"], samples["split"]))
            print(json.dumps(result), flush=True)
        ex._abort_spec_steps([plan.step_id])
        assert ex.core.leaked_pages() == 0
    finally:
        engine.close()


if __name__ == "__main__":
    main()
