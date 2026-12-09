# Task Contract: `gdn_int8_q8kv8` (INT8 Q8/KV8 Linear Attention — Gated DeltaNet)

- **Task ID**: `gdn_int8_q8kv8`
- **Target Hardware**: NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, WSL2, 24 SMs, 8 GiB VRAM)
- **Baseline Source**: `src/models/qwen35_08b_cuda.cu` @ commit `dc6c8a0` (BF16 Chunkwise WY GDN + SMEM Split-V recurrent fallback)
- **Objective**: Optimize FInfer's Gated DeltaNet (GDN) linear attention using **INT8 Q8 / KV8** quantization and SM89 INT8 Tensor Core (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`) / fused SMEM execution while preserving high numerical fidelity against the FP32 recurrent oracle.

## Symmetry & Constraints
- `baseline/` and `solution/` implement the exact same ABI (`bench/gdn_abi.hpp`), run on the same `cudaStream_t`, use preallocated workspace/outputs, and compile with identical `nvcc` flags (`-O3 -std=c++20 -arch=sm_89 -lineinfo`, NO asymmetric `--use_fast_math`).
- `bench/`, `baseline/`, `Makefile`, `contract.json` are immutable.
- Must support arbitrary `T >= 1`, arbitrary `H >= 1`, `D == 128`, non-zero initial state `S_state`, and zero-vector inputs without NaN/Inf.

## Correctness & Promotion Gates
1. **Production Shapes** (`H=16, D=128`, `T ∈ {64, 128, 256, 512, 1024, 2048}`):
   - Zero NaN/Inf in `O_out` and `S_state`.
   - `cos_sim(O, O_ref) >= 0.995`, `rel_l2(O, O_ref) <= 0.08`.
   - `cos_sim(S, S_ref) >= 0.995`, `rel_l2(S, S_ref) <= 0.08`.
2. **Canonical Regression Grid** (explicit cases in `bench/bench_gdn.cu`):
   - `reg_T1_decode` (`T=1, H=16`), `reg_T7_odd` (`T=7, H=3`), `reg_T17_odd` (`T=17, H=5`), `reg_T63_subchunk` (`T=63, H=7`), `reg_T65_unaligned` (`T=65, H=16`), `reg_T131_prime` (`T=131, H=7`), `reg_T300_zero_row` (`T=300, H=16`, all-zero `qkv` row), `reg_H1_T128` (`T=128, H=1`), with non-zero initial state `S_in`.
3. **NCU Evidence**:
   - Baseline and candidate profiled via `ncu` (`third_party/ncu-report-skill` + `docs/ncu_sm89_wsl2.md`).
4. **Judge Gate**:
   - `./kda/judge/run_judge.sh kda/kernels/gdn_int8_q8kv8 kernel` must return `VERDICT: PASS`.
