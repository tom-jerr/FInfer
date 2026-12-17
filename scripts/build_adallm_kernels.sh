#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_SO="${REPO_ROOT}/python/finfer/kernels/adallm/libfinfer_adallm.so"

nvcc -O3 -arch=sm_89 --use_fast_math -std=c++17 -shared -Xcompiler -fPIC \
  "${REPO_ROOT}/csrc/adallm/nvfp4_fp8_gemm_sm89.cu" \
  "${REPO_ROOT}/csrc/adallm/fp8_kv_attention_sm89.cu" \
  "${REPO_ROOT}/csrc/adallm/dspark_kernels_sm89.cu" \
  "${REPO_ROOT}/csrc/adallm/dspark_graph_sm89.cu" \
  -ldl \
  -o "${OUT_SO}"

echo "OK: built ${OUT_SO}"
