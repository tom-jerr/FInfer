#!/usr/bin/env bash
# Run a Python entrypoint with the extracted vLLM Qwen4 rootfs (no host vLLM install).
# Usage: bash scripts/vllm_py.sh scripts/qwen4_compare.py ...
set -euo pipefail
VROOT=${VROOT:-/root/damodel-tmp/vllm_qwen4_rootfs}
export PYTHONHOME=$VROOT/usr
export PYTHONPATH=$VROOT/usr/local/lib/python3.14/dist-packages:$VROOT/usr/lib/python3/dist-packages
export LD_LIBRARY_PATH=/lib/x86_64-linux-gnu:$VROOT/usr/local/cuda/lib64:$VROOT/usr/lib/x86_64-linux-gnu:$VROOT/usr/local/lib/python3.14/dist-packages/nvidia/nccl/lib:$VROOT/usr/local/lib/python3.14/dist-packages/torch/lib
export CPATH=$VROOT/usr/include:$VROOT/usr/include/x86_64-linux-gnu
export C_INCLUDE_PATH=$VROOT/usr/include:$VROOT/usr/include/x86_64-linux-gnu
export CPLUS_INCLUDE_PATH=$VROOT/usr/include:$VROOT/usr/include/x86_64-linux-gnu
export LIBRARY_PATH=$VROOT/usr/lib/x86_64-linux-gnu:$VROOT/usr/local/cuda/lib64
export CUDA_HOME=$VROOT/usr/local/cuda
export PATH=$VROOT/usr/local/bin:$VROOT/usr/local/cuda/bin:$PATH
exec "$VROOT/usr/bin/python3.14" "$@"
