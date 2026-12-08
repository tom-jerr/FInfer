# Qwen4-35B-A3B-FP8 on 2x RTX 4090: optimized serving A/B

Date: 2026-12-08
Model: `/root/public-storage/model/Qwen/Qwen4-35B-A3B-FP8` (35B total / 3B active + 19.07 GiB n-gram table)
Hardware: 2x RTX 4090 24 GiB, PCIe 4.0 x16, no P2P, 918 GB/s measured HBM
Engine: vLLM `0.1.dev26393+gf247de72b` (Qwen4 build, extracted rootfs at `/root/damodel-tmp/vllm_qwen4_rootfs`)

## Scope

FInfer currently has a **simulation graph** for Qwen4 (`models/qwen4_35b_a3b_fp8.cpp`) but no
Qwen4 runtime/kernels. This document therefore evaluates the simulator-recommended serving
changes as **new vLLM server profiles**, including a token-for-token equivalence check against
the full-feature vLLM baseline. It is the fastest way to validate which simulated optimizations
survive contact with the real engine; a native FInfer Qwen4 engine remains a separate kernel
project.

The launch profiles are codified in `scripts/qwen4_serve_2x4090.sh`; the token/performance
client is `scripts/qwen4_compare.py`.

## Server profiles

All profiles: TP=2, EP=2, `--language-model-only`, prefix caching, chunked prefill, async
scheduling, `--max-num-seqs 64`, `--gpu-memory-utilization 0.94`.

| Profile | max_model_len | HC-SP | CUDA graph | DBO |
|---|---:|---|---|---|
| `baseline` | 32768 | off | breakable (vLLM default) | off |
| `safe` | 4096 | off | breakable (vLLM default) | off |
| `optimized` | 4096 | on | full (`VLLM_USE_BREAKABLE_CUDAGRAPH=0`) | off¹ |

¹ vLLM rejects DBO for this model:
`NotImplementedError: Qwen4Exp PLE/QSA does not support dual-batch overlap or microbatching`.

```bash
# reference
PROFILE=baseline PORT=8100 bash scripts/qwen4_serve_2x4090.sh
# token-identical 4K profile
PROFILE=safe PORT=8100 bash scripts/qwen4_serve_2x4090.sh
# aggressive 4K + HC-SP + full graph (output changes)
PROFILE=optimized PORT=8100 bash scripts/qwen4_serve_2x4090.sh
```

## Token-for-token equivalence

Method: 16 fixed random token-ID prompts (128 tokens), `temperature=0`, `ignore_eos=true`,
64 generated tokens, `return_token_ids=true`, served one request at a time. Baseline and
variant outputs are compared token by token. Raw data:
`profiles/qwen4_2x4090_ab/compare_*.json`.

| Variant | Exact prompts | Token-prefix match |
|---|---:|---:|
| `baseline` (reference) | 16/16 | 100% |
| `safe` (4K, no HC-SP, breakable graph) | **16/16** | **100%** |
| `optimized` (4K, HC-SP, full graph) | 2/16 | 19.9% |
| 4K, no HC-SP, full graph | 3/16 | 26.0% |

Conclusions:

- Shrinking `max_model_len` from 32K to 4K is **numerically invisible** for these prompts
  (100% token equality).
- Full graph capture on this vLLM build is **not token-equivalent**. The log shows
  `Cudagraph mode FULL_AND_PIECEWISE ... Overriding to FULL_DECODE_ONLY`, and the first
  divergence occurs at token 0–7, i.e. the prefill/logit path changed as well.
- HC-SP + full graph is the least equivalent (19.9%); it is also slower at B1 (7.99 vs 6.77 ms
  ITL) and collapses at B8. HC-SP was not isolated with the breakable graph path enabled;
  it should stay off until a separate parity run exists.

## Performance

Streaming decode, 512-token prompts, 64 generated tokens, concurrent requests, server warm.
`output_tok_s` is aggregate completion tokens / wall; `ITL` is the median inter-token latency
of the steady window. Raw data: `profiles/qwen4_2x4090_ab/*_bench.json`.

| Batch | baseline tok/s | safe tok/s | 4K+full graph tok/s | 4K+HC-SP+full graph tok/s |
|---:|---:|---:|---:|---:|
| 1 | 111.6 | 112.5 | 107.7 | 95.4 |
| 8 | 431.0 | 429.3 | 416.7 | 159.9 |
| 16 | 408.3 | 456.2 | **602.2** | 478.2 |
| 32 | 403.0 | 443.8 | **585.0** | 462.8 |
| 48 | 439.6 | 452.4 | **606.0** | 485.9 |

Single-request ITL (ms) / TTFT (ms):

| Variant | B1 ITL | B1 TTFT | B48 TTFT |
|---|---:|---:|---:|
| baseline | 6.77 | 146.8 | 2850.5 |
| safe | 6.79 | 138.3 | 2827.7 |
| 4K + full graph | 7.19 | 141.2 | 2236.9 |
| 4K + HC-SP + full graph | 7.99 | 166.4 | 2852.3 |

Interpretation:

- `safe` is **token-identical** and gives +10–12% aggregate throughput at B16+ (B16 456 vs
  408; B48 452 vs 440); B1/B8 are unchanged. This is the only profile that can be recommended
  without a quality caveat.
- Full graph (no HC-SP) gives **+38–48%** at B16–B48 (B16 602 vs 408; B48 606 vs 440), but
  changes tokens (26% prefix match). It is a throughput-only option.
- HC-SP adds nothing on top: B1 is 18% slower and B8 collapses to 160 tok/s.

## Why the simulated upper bound is not reached

| Simulator prediction | Measured on vLLM | Cause |
|---|---|---|
| 4K context → batch 48, ~1682 tok/s | batch cap ~5, 452 tok/s | The limiter is not KV tokens (25,298-token KV at 4K allows 49×512), but the hybrid GDN state pool / scheduler admission. |
| DBO B8 −23.5% | Cannot start | `Qwen4Exp PLE/QSA does not support dual-batch overlap` in this build. |
| Full graph B1 −36.6% | B1 +6% (7.19 ms) | `FULL_DECODE_ONLY` fallback; the collectives are not captured the way the NCCL microbenchmark captured them. |
| PLE host prefetch hidden >82% | Already default, no regression | `EngramConfig(cpu_offload=True)` + pinned host table; lookup is small vs step time. |
| PP2 32K → 915 tok/s | Not tested with PP2 | Needs `--pipeline-parallel-size` world realignment and a separate parity run. |

The largest simulated gain that survives is the **safe 4K profile**; the largest throughput
gain (full graph) is numerically unsafe in this engine build.

## Recommended deployment

1. **Exact-output serving**: `PROFILE=safe`. 100% token parity with the 32K baseline, +10–12%
   at B16+; no quality risk. Keep `max_model_len` at the workload limit (4K here) and verify
   that 32K requests are rejected/queued as intended.
2. **Throughput-only / A-B testing**: full graph (4K, no HC-SP, `VLLM_USE_BREAKABLE_CUDAGRAPH=0`)
   for +40% at high batch, but treat outputs as a different numerical variant and validate
   task quality.
3. **Do not enable** `--enable-hc-sp` or `--enable-dbo` on this model/build: one is divergent
   and slower, the other raises `NotImplementedError`.
4. To realize the simulator's full upper bound (graph-captured NCCL, DBO for PLE/QSA, 48-way
   state concurrency), the next step is the native FInfer Qwen4 runtime, not more vLLM flags.

## Reproduction

```bash
# terminal 1 (one profile at a time)
cd /root/workspace/FInfer
PROFILE=safe PORT=8100 bash scripts/qwen4_serve_2x4090.sh

# terminal 2 (use the vLLM rootfs interpreter: aiohttp is installed there)
bash scripts/vllm_py.sh scripts/qwen4_compare.py capture --base-url http://127.0.0.1:8100 \
  --label safe --max-tokens 64 --out /tmp/safe_tokens.json
bash scripts/vllm_py.sh scripts/qwen4_compare.py bench --base-url http://127.0.0.1:8100 \
  --label safe --batches 1,8,16,32,48 --ctx 512 --max-tokens 64 --out /tmp/safe_bench.json
bash scripts/vllm_py.sh scripts/qwen4_compare.py compare \
  --baseline profiles/qwen4_2x4090_ab/qwen4_baseline_tokens.json \
  --optimized /tmp/safe_tokens.json
```

Stop the server with `o2ctl services stop <name>` (or `pkill -9 -f vllm_qwen4_rootfs`);
orphan `VLLM::EngineCore` processes retain GPU memory until killed.

## Limitations

- This is a **vLLM configuration A/B**, not a native FInfer Qwen4 engine. The simulator's L1/L2
  numbers remain the only native-runtime model.
- Prompts are random token IDs, which are out-of-distribution; they are useful for strict
  token-divergence detection, not for quality evaluation.
- The token divergence root cause is not yet isolated to a specific kernel. The evidence points
  to the full-graph `FULL_DECODE_ONLY` fallback / compilation path; HC-SP was not tested
  separately with breakable graphs on.
- The concurrency cap (~5 for 512-token requests at both 32K and 4K) is inferred from throughput
  and TTFT; the exact allocator (GDN state slots vs KV blocks) needs instrumentation.
- PP2, FP8 KV cache, and prefix-cache-heavy agentic workloads are not covered by this A/B.
- `--gpu-memory-utilization 0.94` was required for the 32K baseline to admit one sequence on
  this run; 0.92 failed with a 0.41 vs 0.49 GiB KV shortfall. This is sensitive to transient
  memory and should be pinned explicitly for reproducibility.

## Artifacts

`profiles/qwen4_2x4090_ab/`:

- `qwen4_baseline_{tokens,bench}.json` — 32K reference
- `qwen4_safe4k_{tokens,bench}.json` — 4K, no HC-SP, breakable graph
- `qwen4_graph4k_{tokens,bench}.json` — 4K, no HC-SP, full graph
- `qwen4_optimized_{tokens,bench}.json` — 4K, HC-SP, full graph
- `compare_safe.json`, `compare_graph.json`, `compare_hcsp.json`
