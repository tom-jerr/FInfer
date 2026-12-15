#!/usr/bin/env python3
"""FInfer V2 3-process OpenAI HTTP/SSE server:
  1. `finfer-tokenizer-server` (pure Rust, HuggingFace `tokenizers`)
  2. `finfer.server.miniinfer_ipc_worker` (Python GPU continuous-batching worker)
  3. `finfer-frontend` (pure Rust, `axum` HTTP/SSE + streaming UTF-8 detokenizer)

All three run as isolated OS processes communicating over Unix Domain Sockets or local TCP.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
import time


def _find_rust_bin(repo_root: Path, name: str) -> Path:
    for profile in ("release", "debug"):
        cand = repo_root / "target" / profile / name
        if cand.is_file():
            return cand
    raise SystemExit(
        f"missing Rust binary `{name}`; build with: "
        f"cargo build --release --manifest-path {repo_root / 'Cargo.toml'} --bin {name}"
    )


def _alloc_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _probe_endpoint(addr: str) -> bool:
    if addr.startswith("tcp://"):
        host_port = addr[len("tcp://") :]
        host, port_s = host_port.rsplit(":", 1)
        try:
            with socket.create_connection((host, int(port_s)), timeout=0.2):
                return True
        except OSError:
            return False
    unix_path = addr[len("unix://") :] if addr.startswith("unix://") else addr
    return Path(unix_path).exists()


def _wait_ready(addrs: list[str], procs: list[subprocess.Popen], timeout_s: float = 300.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if all(_probe_endpoint(a) for a in addrs):
            return
        for p in procs:
            if p.poll() is not None:
                raise RuntimeError(f"process pid={p.pid} exited during startup (code {p.returncode})")
        time.sleep(0.1)
    raise TimeoutError(f"IPC endpoints not ready after {timeout_s:.0f}s: {addrs}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="FInfer V2 3-process server (Rust tokenizer + Python GPU worker + Rust HTTP/SSE frontend)"
    )
    ap.add_argument("--model", default="/home/lzy/models/Qwen3-0.6B")
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--transport", choices=["unix", "tcp"], default="unix")
    ap.add_argument("--tokenizer-port", type=int, default=0)
    ap.add_argument("--engine-port", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--max-context-len", type=int, default=8192)
    ap.add_argument("--max-prefill-tokens", type=int, default=2048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    ap.add_argument("--dtype", default="bfloat16", choices=["auto", "bfloat16", "float16"])
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--no-cuda-graph", action="store_true")
    ap.add_argument("--prefill-graph-buckets", nargs="+", type=int, default=(),
                    help="Capture breakable prefill graphs at the listed token counts")
    ap.add_argument("--no-overlap", action="store_true")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    tok_bin = _find_rust_bin(repo_root, "finfer-tokenizer-server")
    fe_bin = _find_rust_bin(repo_root, "finfer-frontend")
    worker_python = repo_root / ".venv" / "bin" / "python"
    if not worker_python.is_file():
        raise SystemExit(f"missing Python venv: {worker_python}")

    model_dir = Path(args.model)
    model_name = args.served_model_name or model_dir.name

    env_worker = os.environ.copy()
    env_worker["PYTHONPATH"] = str(repo_root / "python")

    stop = False

    def _on_sig(_sig, _frame) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    tmpdir = tempfile.mkdtemp(prefix="finfer-v2-serve-")
    tok_proc: subprocess.Popen | None = None
    eng_proc: subprocess.Popen | None = None
    fe_proc: subprocess.Popen | None = None

    try:
        if args.transport == "tcp":
            t_port = args.tokenizer_port or _alloc_local_port()
            e_port = args.engine_port or _alloc_local_port()
            tok_addr = f"tcp://127.0.0.1:{t_port}"
            eng_addr = f"tcp://127.0.0.1:{e_port}"
        else:
            tok_addr = str(Path(tmpdir) / "tokenizer.sock")
            eng_addr = str(Path(tmpdir) / "engine_0.sock")

        tok_proc = subprocess.Popen(
            [
                str(tok_bin),
                "--listen",
                tok_addr,
                "--model-dir",
                str(model_dir),
            ]
        )

        worker_cmd = [
            str(worker_python),
            "-m",
            "finfer.server.miniinfer_ipc_worker",
            "--model",
            str(model_dir),
            "--socket",
            eng_addr,
            "--gpu",
            str(args.gpu),
            "--max-num-seqs",
            str(args.max_num_seqs),
            "--max-context-len",
            str(args.max_context_len),
            "--max-prefill-tokens",
            str(args.max_prefill_tokens),
            "--page-size",
            str(args.page_size),
            "--dtype",
            str(args.dtype),
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
        ]
        if args.no_cuda_graph:
            worker_cmd.append("--no-cuda-graph")
        if args.prefill_graph_buckets:
            worker_cmd.extend(["--prefill-graph-buckets", *map(str, args.prefill_graph_buckets)])
        if args.no_overlap:
            worker_cmd.append("--no-overlap")
        eng_proc = subprocess.Popen(worker_cmd, env=env_worker)

        _wait_ready([tok_addr, eng_addr], [tok_proc, eng_proc])

        fe_proc = subprocess.Popen(
            [
                str(fe_bin),
                "--host",
                str(args.host),
                "--port",
                str(args.port),
                "--served-model-name",
                model_name,
                "--tokenizer-addr",
                tok_addr,
                "--engine-addr",
                eng_addr,
            ]
        )

        while not stop:
            for name, p in (("tokenizer", tok_proc), ("engine", eng_proc), ("frontend", fe_proc)):
                if p.poll() is not None:
                    raise RuntimeError(f"{name} exited unexpectedly with code {p.returncode}")
            time.sleep(0.2)
    finally:
        for p in (fe_proc, eng_proc, tok_proc):
            if p is not None and p.poll() is None:
                p.terminate()
        for p in (fe_proc, eng_proc, tok_proc):
            if p is not None:
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
