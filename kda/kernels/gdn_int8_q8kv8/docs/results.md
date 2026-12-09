# Results: `gdn_int8_q8kv8` (INT8 Q8/KV8 Linear Attention on RTX 4060 SM89)

## Environment & Symmetry
- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, 24 SMs, 8188 MiB, WSL2; laptop dynamic boost without `--clock-control` lock)
- **Compiler**: `/usr/local/cuda/bin/nvcc -O3 -std=c++20 -arch=sm_89 -lineinfo -Xcompiler -Wall,-Wextra` (strictly symmetric between `baseline/` and `solution/`, zero warnings)
- **Baseline**: Frozen `src/models/qwen35_08b_cuda.cu @ dc6c8a0` (BF16 Chunkwise WY GDN + SMEM Split-V fallback). A/A harness symmetry verified at **0.998x**.
- **Command**: `make -C kda/kernels/gdn_int8_q8kv8 run`

## Correctness & Regression Gate (Candidate 2r — 14/14 PASS)
All **14/14** cases in `bench/bench_gdn.cu` (6 production shapes `T=64..2048` + 8 canonical regression cases) passed symmetrically for both baseline and solution with **0 NaN/Inf** (`safe_quant_scale` hoists `inv_scale = 127.0f / mx` for `mx >= 1e-35f` and zeroes subnormal/near-zero rows `< 1e-35f` to prevent `127.0f / mx -> Inf` and `0 * Inf -> NaN` without inner-loop division overhead):
- Production shapes (`T=64..2048, H=16`): `O cos_sim = 0.99979–0.99981` (`relL2 = 0.0194–0.0203`), `S cos_sim = 0.99977–0.99979` (`relL2 = 0.0204–0.0216`).
- Regression cases (`T=65, 131, 300_zero_row, H=1`): `O cos_sim = 0.99980–0.99985` (`relL2 = 0.0172–0.0198`).
- Short sequences (`T < 64`, including `T=1, 7, 17, 63`): exact FP32 SMEM recurrent path (`cos_sim = 1.00000`, `relL2 <= 0.0017`).

## Interleaved A/B Performance (H=16, D=128, 30 iters, median ms)

Latest symmetric post-fix run (laptop thermal state; boost-clock reference run achieved **1.740x** geomean, `1.59x–2.03x`):

| Shape (`T`) | Baseline BF16 (ms) | Cand 2r INT8 (ms) | Speedup (latest) | Speedup (boost ref) |
|---|---:|---:|---:|---:|
| `T=64` | 0.2222 | **0.1751** | **1.27x** | 1.64x |
| `T=128` | 0.3185 | **0.2314** | **1.38x** | 1.59x |
| `T=256` | 0.5365 | **0.3820** | **1.40x** | 1.86x |
| `T=512` | 0.8940 | **0.6625** | **1.35x** | 1.65x |
| `T=1024` | 1.8002 | **1.1919** | **1.51x** | 1.71x |
| `T=2048` | 2.6263 | **1.3988** | **1.88x** | 2.03x |
| **Geomean (6 shapes)** | — | — | **1.452x** | **1.740x** |

## Nsight Compute (`ncu`) Evidence (`T=512, H=16`)

1. **Baseline (`profile/run01_baseline/base_T512.ncu-rep`, 35 launches)**:
   - BF16 cuBLAS GEMMs (`56.6%`): DRAM SOL `59.6%–83.2%`, SM SOL `36.7%–61.4%`.
   - `k_base_gdn_solve_tril_64` (`15.5%`, `113.3 us`): Occ `8.2%`, SM `35.7%`, DRAM `7.8%`.
   - `k_base_gdn_snap_and_decay_S` + inter-chunk loop (`30.1%`, 24 launches): repeated full FP32 `S` DRAM round-trips.
2. **Candidate 1 (`profile/run02_cand1/cand1_T512.ncu-rep`, 4 launches, `538.0 us`)**:
   - NCU flagged `L1 Wavefronts Shared Excessive` on `k_gdn_i8_inter_chunk` (`259.4 us`, `Est. Speedup: 80.15%`, 8.21M excessive wavefronts) and `k_gdn_i8_wy_prep` (`180.6 us`, `Est. Speedup: 56.69%`, 3.12M excessive wavefronts) caused by stride-32 SMEM bank conflicts and scalar byte-wise transpose.
3. **Candidate 2 (`profile/run03_cand2/summary_parsed.md`, 4 launches, total `407.3 us`, detailed set)** & **Candidate 2r warp-stall collection (`profile/run04_cand2_stalls/stalls_parsed.md`, 4 launches, total `390.4 us`, WarpStateStats + SpeedOfLight)**:
   - `k_gdn_i8_prep`: `57.7 us` (run03: SM `29.2%`, DRAM `72.1%`, Occ `30.7%`, Regs `56`) / `50.4 us` (run04: SM `34.1%`, DRAM `56.4%`; top stalls inst/issue: `long_scoreboard=6.11`, `wait=1.54`, `short_scoreboard=0.61`).
   - `k_gdn_i8_wy_prep`: `132.7 us` (run03: SM `41.1%`, DRAM `23.1%`, TC `2.9%`, Occ `15.0%`, Regs `96`) / `129.1 us` (run04: SM `41.5%`, DRAM `11.5%`; top stalls: `wait=2.04`, `short_scoreboard=1.77`, `mio_throttle=0.99`, `barrier=0.61`).
   - `k_gdn_i8_inter_chunk`: `153.1 us` (run03: SM `36.4%`, DRAM `28.2%`, TC `3.8%`, Occ `23.1%`, Regs `48`) / `147.9 us` (run04: SM `37.5%`, DRAM `16.2%`; top stalls: `short_scoreboard=3.93`, `mio_throttle=2.54`, `wait=1.90`, `long_scoreboard=1.15`).
   - `k_gdn_i8_output`: `63.8 us` (run03: SM `25.4%`, DRAM `47.0%`, TC `8.2%`, Occ `25.7%`, Regs `62`) / `63.1 us` (run04: SM `26.9%`, DRAM `50.7%`; top stalls: `mio_throttle=7.12`, `long_scoreboard=5.67`, `short_scoreboard=4.23`, `barrier=3.85`).

## Conclusion
Candidate 2r (`gdn_int8_q8kv8`) passes all **14/14** correctness & regression tests (`cos_sim >= 0.99977`, zero NaN/Inf, subnormal-safe quantization scales), cuts kernel launches from `35–107` down to **4**, and delivers **1.452x–1.740x geomean speedup** (up to **2.03x** at `T=2048`) across all 6 production shapes with **0 regressions**.
