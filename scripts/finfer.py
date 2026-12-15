#!/usr/bin/env python3
"""Concise FInfer launch CLI: `finfer serve` (SGLang-style defaults for Qwen3-4B-NVFP4)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = os.environ.get("FINFER_MODEL", "/home/lzy/models/Qwen3-4B-NVFP4")


def build_serve_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="finfer serve",
        description="Serve a model with FInfer's OpenAI-compatible HTTP/SSE API.",
    )
    p.add_argument("--model", "--model-path", dest="model", default=DEFAULT_MODEL,
                   help=f"model directory (default: {DEFAULT_MODEL})")
    p.add_argument("--served-model-name", default=None,
                   help="model id returned by /v1/models (default: model directory name lowercased)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--context-length", "--max-context-len", dest="max_context_len",
                   type=int, default=8192, help="max context length (default: 8192)")
    p.add_argument("--max-num-seqs", type=int, default=4)
    p.add_argument("--max-prefill-tokens", type=int, default=2048)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    p.add_argument("--page-size", type=int, default=16)
    p.add_argument("--dtype", default="bfloat16", choices=["auto", "bfloat16", "float16"])
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument("--no-overlap", action="store_true")
    p.add_argument("--prefill-graph-buckets", nargs="+", type=int, default=())
    p.add_argument("--transport", choices=["unix", "tcp"], default="unix")
    p.add_argument("--api-key", default=os.environ.get("FINFER_API_KEY", ""),
                   help="require this API key for /v1/* (or set FINFER_API_KEY)")
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: finfer serve [--model PATH] [--host HOST] [--port PORT] [--context-length N] ...")
        print("       finfer serve --help")
        return 0
    if argv[0] != "serve":
        print(f"finfer: unknown command '{argv[0]}' (supported: serve)", file=sys.stderr)
        return 2
    ns = build_serve_parser().parse_args(argv[1:])
    served_name = ns.served_model_name or Path(ns.model).name.lower().replace("_", "-")
    venv_python = REPO_ROOT / ".venv" / "bin" / "python"
    if not venv_python.is_file():
        print(f"finfer: missing Python venv at {venv_python}", file=sys.stderr)
        return 1
    cmd = [
        str(venv_python), str(REPO_ROOT / "scripts" / "serve_v2.py"),
        "--model", ns.model,
        "--served-model-name", served_name,
        "--host", ns.host,
        "--port", str(ns.port),
        "--transport", ns.transport,
        "--max-num-seqs", str(ns.max_num_seqs),
        "--max-context-len", str(ns.max_context_len),
        "--max-prefill-tokens", str(ns.max_prefill_tokens),
        "--gpu-memory-utilization", str(ns.gpu_memory_utilization),
        "--page-size", str(ns.page_size),
        "--dtype", ns.dtype,
    ]
    if ns.no_cuda_graph:
        cmd.append("--no-cuda-graph")
    if ns.no_overlap:
        cmd.append("--no-overlap")
    if ns.prefill_graph_buckets:
        cmd.extend(["--prefill-graph-buckets", *map(str, ns.prefill_graph_buckets)])
    if ns.api_key:
        cmd.extend(["--api-key", ns.api_key])
    os.execv(str(venv_python), cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
