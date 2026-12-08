#!/usr/bin/env bash
# Qwen4-35B-A3B-FP8 serving profile for 2x RTX 4090 (24 GiB each).
#
# Two profiles:
#   baseline  : the full-feature vLLM recipe used for the OPT-08 calibration run
#               (TP2 + EP2, 32K context, breakable CUDA graph, no DBO/HC-SP).
#   optimized : the simulator-recommended profile
#               (TP2 + EP2, 4K context for 6x more KV concurrency, DBO, HC-SP,
#                full CUDA graph capture of collectives).
#
# The vLLM Qwen4 build is an extracted rootfs; point VROOT at it.
set -euo pipefail

VROOT=${VROOT:-/root/damodel-tmp/vllm_qwen4_rootfs}
MODEL=${MODEL:-/root/public-storage/model/Qwen/Qwen4-35B-A3B-FP8}
PROFILE=${PROFILE:-optimized}
PORT=${PORT:-8100}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-}
EXTRA_ARGS=${EXTRA_ARGS:-}

export PYTHONHOME=$VROOT/usr
export PYTHONPATH=$VROOT/usr/local/lib/python3.14/dist-packages:$VROOT/usr/lib/python3/dist-packages
export LD_LIBRARY_PATH=/lib/x86_64-linux-gnu:$VROOT/usr/local/cuda/lib64:$VROOT/usr/lib/x86_64-linux-gnu:$VROOT/usr/local/lib/python3.14/dist-packages/nvidia/nccl/lib:$VROOT/usr/local/lib/python3.14/dist-packages/torch/lib
export CPATH=$VROOT/usr/include:$VROOT/usr/include/x86_64-linux-gnu
export C_INCLUDE_PATH=$VROOT/usr/include:$VROOT/usr/include/x86_64-linux-gnu
export CPLUS_INCLUDE_PATH=$VROOT/usr/include:$VROOT/usr/include/x86_64-linux-gnu
export LIBRARY_PATH=$VROOT/usr/lib/x86_64-linux-gnu:$VROOT/usr/local/cuda/lib64
export CUDA_HOME=$VROOT/usr/local/cuda
export PATH=$VROOT/usr/local/bin:$VROOT/usr/local/cuda/bin:$PATH

COMMON=(
  -m vllm.entrypoints.cli.main serve "$MODEL"
  --served-model-name qwen4-35b-a3b-fp8
  --host 127.0.0.1 --port "$PORT"
  --trust-remote-code
  --language-model-only
  --tensor-parallel-size 2
  --enable-expert-parallel
  --max-num-seqs 64
  --gpu-memory-utilization "${GPU_MEM_UTIL:-0.94}"
  --enable-prefix-caching
  --enable-chunked-prefill
  --async-scheduling
  --disable-log-requests
)

case "$PROFILE" in
  baseline)
    # OPT-08 reference run: 32K max context, vLLM auto-enables the breakable CUDA graph,
    # so the per-layer TP all-reduces stay eager (~41 us each).
    COMMON+=(--max-model-len "${MAX_MODEL_LEN:-32768}")
    export VLLM_USE_BREAKABLE_CUDAGRAPH=${VLLM_USE_BREAKABLE_CUDAGRAPH:-1}
    ;;
  safe)
    # Token-identical to the 32K baseline (16/16 prompts, 100% token prefix):
    # only shrink max_model_len to 4K; keep the breakable graph path and no HC-SP.
    COMMON+=(--max-model-len "${MAX_MODEL_LEN:-4096}")
    export VLLM_USE_BREAKABLE_CUDAGRAPH=${VLLM_USE_BREAKABLE_CUDAGRAPH:-1}
    ;;
  optimized)
    # Simulator upper-bound, aggressive: 4K context, HC-SP, full CUDA graph.
    # WARNING: on vLLM 0.1.dev26393 this changes output tokens (see docs).
    COMMON+=(--max-model-len "${MAX_MODEL_LEN:-4096}")
    if [[ "${ENABLE_HC_SP:-1}" == "1" ]]; then
      COMMON+=(--enable-hc-sp)
    fi
    # vLLM 0.1.dev26393 rejects DBO for Qwen4Exp ("PLE/QSA does not support dual-batch
    # overlap or microbatching"); keep it opt-in for forward compatibility.
    if [[ "${ENABLE_DBO:-0}" == "1" ]]; then
      COMMON+=(--enable-dbo)
    fi
    export VLLM_USE_BREAKABLE_CUDAGRAPH=${VLLM_USE_BREAKABLE_CUDAGRAPH:-0}
    ;;
  *)
    echo "unknown PROFILE=$PROFILE (baseline|optimized)" >&2
    exit 2
    ;;
esac

# shellcheck disable=SC2086
exec "$VROOT/usr/bin/python3.14" "${COMMON[@]}" $EXTRA_ARGS
