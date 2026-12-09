# Executable Plan: `gdn_int8_q8kv8`

## Step 1: Implement Candidate 1 (`solution/gdn_solution.cu`)
- Implement SM89 `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` helper for INT8xINT8->INT32 matrix multiply.
- Implement the 4 fused kernels:
  1. `k_gdn_i8_prep`: 1 block per `(h, c)` (64 threads), computes `gc`, `beta`, `gclast`, L2-norms `q, k`, and writes symmetric per-row INT8 `Q8`, `K8`, `V8` + FP32 scales `q_sc, k_sc, v_sc`.
  2. `k_gdn_i8_wy_prep`: 1 block per `(h, c)` (128 threads / 4 warps), computes `K8 @ K8^T` via INT8 IMMA, applies `beta[i] * k_sc[i] * k_sc[j] * exp(gc[i] - gc[j])` for `j < i`, solves `(I+M)^{-1}` in SMEM, quantizes `A` per-row to INT8, computes `W = A @ K_beta_g` (quantized to `W8 + w_sc`) and `U = A @ V_beta` (BF16/FP32) via INT8 IMMA.
  3. `k_gdn_i8_inter_chunk`: `H * 4` blocks (128 threads / 4 warps), each block owns 32 columns of `S[128, 32]` in SMEM/regs across `c = 0..Nc-1`. Quantizes `S_slice` per-col (32 cols) to `H_snap_i8` + `h_sc`, computes `v_new = U - W8 @ H_snap_i8` via INT8 IMMA, writes `Vnew8` + `vn_sc` (and `H_snap_i8` + `h_sc` for output kernel), decays `S_slice *= exp(gclast[c])`, and accumulates `S_slice += K8_decay^T @ Vnew8` via INT8 IMMA into FP32 `S_slice`.
  4. `k_gdn_i8_output`: `H * Nc` blocks (128 threads / 4 warps), computes `P = Q8 @ K8^T` via INT8 IMMA, applies causal `exp(gc[i] - gc[j])`, quantizes `P` per-row to `P8 + p_sc`, accumulates `O = Q8_g @ H_snap_i8 + P8 @ Vnew8` via INT8 IMMA, and writes directly to `O_out[t, h, d]`.
- For `T < 64`: retain clean SMEM Split-V recurrent path.

## Step 2: Verify Correctness & Benchmark
- Run `make -C kda/kernels/gdn_int8_q8kv8 run`.
- Verify all 12 production + regression cases pass (`cos_sim >= 0.995`, `rel_l2 <= 0.08`, zero NaN/Inf).
- Record per-shape timings and geomean speedup in `docs/results.md` and `docs/candidates.jsonl`.

## Step 3: Profile Candidate with NCU & Iterate (Candidate 2)
- Collect `ncu --set detailed` on `--profile-solution 512` into `profile/run02_cand1/`.
- Analyze top stall reasons & SOL% via `ncu` / `third_party/ncu-report-skill/helpers/`.
- Apply targeted SMEM/register/tile optimization if bottleneck remains.

## Step 4: Independent Codex Judge Review
- Run `./kda/judge/run_judge.sh kda/kernels/gdn_int8_q8kv8 kernel`.
- Resolve any `BLOCKER` or `MAJOR` findings and re-run until `VERDICT: PASS`.
