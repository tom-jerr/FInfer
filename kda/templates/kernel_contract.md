# Kernel Task Contract Template

- **Task ID**: `<op_slug>`
- **Target Hardware**: RTX 4060 Laptop (`sm_89`, WSL2)
- **Objective**: Optimize `<op>` while preserving numerical parity and general shape support.

## Symmetry & Anti-Hacking Rules
1. `baseline/` is frozen (record upstream FInfer commit SHA).
2. `solution/` exposes the **exact same C++ ABI**, `cudaStream_t`, preallocated output buffers, and symmetric `nvcc` flags as `baseline/`.
3. `bench/` is immutable after tuning begins.
4. No shape-specific hardcoded fast paths that break general inputs or skip bounds checks.

## Correctness Gates
- **Production Shapes**: Exact shapes extracted from FInfer serving workloads.
- **Canonical Regression Grid**: Non-aligned lengths, prime/odd batch sizes, boundary tiles, NaN/Inf checks, numerical tolerance (`max_abs_err`, `rel_l2`, `cosine_sim`).
- **End-to-End Parity**: Must pass FInfer `ctest` before promotion into `src/`.

## Evidence Requirements
- NCU report (`profile/<run>/`) citing SM SOL%, DRAM SOL%, Tensor Core active %, occupancy %, and top warp stall hotspots.
- Interleaved A/B CUDA-Event timing table in `docs/results.md` (geomean + per-shape speedup, exposing any regression).
- Independent Codex Judge verdict `PASS` in `docs/judge_report.md`.
