# RTX 4060 Laptop (SM89 / WSL2) NCU Adaptation Guide

Companion note for `third_party/ncu-report-skill/SKILL.md` and `third_party/KernelWiki/` (which default to Blackwell SM100/103 & Hopper SM90).

## 1. Local Hardware & Toolchain Baseline

| Property | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (Ada Lovelace, `sm_89`) |
| SMs / Max SM Clock | 24 SMs, up to 3105 MHz (laptop TDP-throttled in sustained runs) |
| VRAM | 8188 MiB physical (~6.93 GiB usable under WSL2) |
| Memory Bus / Peak BW | 128-bit GDDR6, ~256 GB/s theoretical (~210–225 GB/s sustained) |
| Tensor Core Rates | **INT8 IMMA (`m16n8k32`)**: 2x FP16, **4x BF16**; FP16: full rate; BF16: **half-rate** on GeForce Ada (`OPT-01`) |
| Nsight Compute | `ncu` 2026.1.0.0 (`/usr/bin/ncu`) |
| CUDA Compiler | `nvcc -O3 -arch=sm_89 -lineinfo` |

## 2. SM89 vs Blackwell/Hopper Differences (`KernelWiki` & `ncu-report-skill`)

1. **No TMA / WGMMA / Cluster DSMEM**: Ignore `cp.async.bulk.tensor` (TMA), `wgmma` (SM90), and `tcgen05` (SM100) patterns from `KernelWiki`. On SM89 use:
   - `cp.async.cg.shared.global` (16B async copy) or `uint4`/`int4` vectorized loads.
   - `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` for **INT8 IMMA** (4x BF16 rate on this GPU).
   - `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` for FP16 TC.
   - `__dp4a` for low-batch (`M <= 8`) memory-bound INT8 GEMV.
2. **Shared Memory Budget**: SM89 allows up to 99 KiB dynamic SMEM per block (opt-in via `cudaFuncSetAttribute`), 100 KiB per SM. Keeping per-block SMEM `<= 32 KiB` lets 3+ blocks reside per SM for latency hiding.
3. **Register Pressure**: 65536 32-bit registers/SM. At 128 threads/block (4 warps), `<= 128` regs/thread sustains 4 blocks/SM (33%–50% occupancy); inspect `launch__registers_per_thread` in NCU.

## 3. Verified `ncu` Commands on WSL2

Always compile profiling harnesses with `-lineinfo` and write each run to a fresh `$PROFILE_RUN_DIR`:

```bash
# Quick roofline + speed-of-light + stalls (~10-20s)
ncu --set detailed --import-source yes \
    -k "regex:<KERNEL_REGEX>" --launch-skip 1 --launch-count 1 \
    -o "$PROFILE_RUN_DIR/detailed.ncu-rep" <binary> [args]

# Full report (adds PmSampling timeline + WarpStateStats + hierarchical rooflines)
ncu --set full --import-source yes \
    -k "regex:<KERNEL_REGEX>" --launch-skip 1 --launch-count 1 \
    -o "$PROFILE_RUN_DIR/full.ncu-rep" <binary> [args]
```

> **WSL2 Clock Control Note**: `--clock-control boost` or `base` may emit a warning or be ignored under WSL2 WDDM virtualization. If `ncu` errors on clock control, omit `--clock-control` (default `none`) and rely on interleaved A/B CUDA-Event timing in `bench/` for wall-time comparisons.

## 4. Key SM89 Metrics to Cite in KDA Evidence

Use `third_party/ncu-report-skill/helpers/analyze_reports.py` and `extract_stall_hotspots.py`, or query directly via `ncu --import <file>.ncu-rep --page details`. Every KDA iteration must cite at least:
- `gpu__time_duration.sum` (kernel duration)
- `sm__throughput.avg.pct_of_peak_sustained_elapsed` (Compute / SM SOL %)
- `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed` (DRAM BW SOL %)
- `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed` (Tensor Core active %)
- `sm__warps_active.avg.pct_of_peak_sustained_active` (Achieved occupancy %)
- Top warp stall reasons (`smsp__pcsamp_warps_issue_stalled_*`, e.g., `long_scoreboard`, `short_scoreboard`, `barrier`, `mio_throttle`)
