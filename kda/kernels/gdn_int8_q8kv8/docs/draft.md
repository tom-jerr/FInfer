# Plan Draft: `gdn_int8_q8kv8` (INT8 Q8/KV8 Linear Attention for SM89)

## 1. Baseline & NCU Diagnosis (`T=512, H=16, D=128`, RTX 4060 Laptop SM89)

Baseline (`baseline/gdn_baseline.cu`, frozen from `src/models/qwen35_08b_cuda.cu @ dc6c8a0`) passes 12/12 correctness/regression cases (`cos=0.99999`, `relL2=0.0045`) with A/A harness symmetry `0.998x`.

Measured NCU breakdown (`profile/run01_baseline/base_T512.ncu-rep`, 35 kernel launches per call):
- **BF16 cuBLAS GEMMs (`56.6%` total GPU time)**: DRAM SOL `59.6%–83.2%`, SM SOL `36.7%–61.4%`. Bottlenecked by 2-byte BF16 DRAM traffic + half-rate BF16 Tensor Core on GeForce Ada SM89.
- **`k_base_gdn_solve_tril_64` (`15.5%`, `113.3 us`)**: SM SOL `35.7%`, DRAM `7.8%`, **Occupancy `8.2%`** (2 warps + 33.3 KiB SMEM + 64-step serial sync).
- **`k_base_gdn_snap_and_decay_S` + inter-chunk loop (`30.1%`, `3*Nc=24` launches)**: Re-reads and writes full FP32 `S[H,128,128]` every chunk.
- **`k_base_gdn_chunk_norm_pack` (`7.2%`, DRAM `90.6%`)**: Writes 7 separate BF16 tensors (`14 B/elem`).
- **`k_base_gdn_mask_decay_64` + `transpose_htd_to_thd` (`11.3%`)**: Extra DRAM round-trips for `[64,64]` `P` and `[H,Tp,128]` `O`.

## 2. Candidate Directions (Ranked by Expected Value)

1. **Candidate 1 (High Value, Core Design): 4-Kernel Fused INT8 (Q8/KV8) SM89 IMMA Pipeline**
   - `k_gdn_i8_prep`: Fuse `cumsum` + `L2-norm` + per-row symmetric INT8 quantization of `Q8, K8, V8` (cuts prep writes from 7 BF16 tensors to 3 INT8 tensors + scales).
   - `k_gdn_i8_wy_prep`: Fuse `K8 @ K8^T` (SM89 `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`) + lower-triangular decay + fast 4-warp `(I+M)^{-1}` solve + `W8 = A @ K_beta_g` and `U = A @ V_beta` in SMEM.
   - `k_gdn_i8_inter_chunk`: Persistent single-launch loop over `c=0..Nc-1`, 4 blocks/head (`S_tile[128,32]` resident in registers/SMEM), INT8 IMMA for `W8 @ H_snap_i8` and `K8_decay^T @ Vnew8`, writing FP32 `S` only once.
   - `k_gdn_i8_output`: Fuse `Q8 @ K8^T` (INT8 IMMA) + causal decay + `Q8_g @ H_snap_i8 + P8 @ Vnew8` (INT8 IMMA) + direct `[T, H, D]` output store (zero transpose kernel).
2. **Candidate 2 (Refinement)**: Optimize SMEM padding / bank-conflict elimination and warp tile balance based on post-C1 NCU stall hotspots.

## 3. Risks & Unknowns
- Quantization error accumulation across multiple chunks (`T=1024, 2048`): keep inter-chunk state `S` in FP32 and use per-row/per-col dynamic INT8 scales with safe zero-row guard (`scale = max(max_abs / 127.0f, 1e-12f)`).
- Non-aligned `T` (`T=65, 131, 300`): zero-pad tail tokens in `k_gdn_i8_prep` so `K8/V8` pad rows contribute zero to `S` and `O`.
- `T < 64`: keep exact FP32 SMEM recurrent path for `T < 64` (zero regression on decode/short prompts).

## 4. Validation & Promotion Criteria
- Command: `make -C kda/kernels/gdn_int8_q8kv8 run` (12/12 PASS, `cos_sim >= 0.995`, `rel_l2 <= 0.08`, 0 NaN/Inf).
- Profile: `ncu --set detailed` on `solution` at `T=512` confirming reduced launch count, lower DRAM bytes, and higher Tensor Core utilization.
- Judge: `./kda/judge/run_judge.sh kda/kernels/gdn_int8_q8kv8 kernel` returns `VERDICT: PASS`.
