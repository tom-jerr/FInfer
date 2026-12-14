#!/usr/bin/env python3
"""FInfer V2 OpenAI HTTP/SSE server reusing MiniInfer's Rust tokenizer + C++20 FrontendServer."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

_MINIINFER_ROOT = Path("/home/lzy/MiniInfer")
_MINIINFER_PYTHON = _MINIINFER_ROOT / ".venv" / "bin" / "python"
_MINIINFER_TOKENIZER_BIN = _MINIINFER_ROOT / "build" / "cpp" / "miniinfer_tokenizer_server"


def _tokenizer_meta(model_dir: Path) -> tuple[int, list[int], dict]:
    tokenizer_json = model_dir / "tokenizer.json"
    if not tokenizer_json.is_file():
        raise SystemExit(f"missing {tokenizer_json}")
    data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    if "added_tokens" not in data:
        raise SystemExit(f"no added_tokens in {tokenizer_json}")

    config_path = model_dir / "tokenizer_config.json"
    tokenizer_config = (
        json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    )
    by_id = {int(t["id"]): t for t in data["added_tokens"]}
    for key, tok in tokenizer_config.get("added_tokens_decoder", {}).items():
        if int(key) not in by_id:
            by_id[int(key)] = {**tok, "id": int(key)}
    data["added_tokens"] = [by_id[i] for i in sorted(by_id)]
    special_ids = [int(t["id"]) for t in data["added_tokens"] if t.get("special")]
    content_to_id = {t["content"]: int(t["id"]) for t in data["added_tokens"]}

    eos = None
    for name in ("tokenizer_config.json", "generation_config.json"):
        path = model_dir / name
        if not path.is_file():
            continue
        config = json.loads(path.read_text(encoding="utf-8"))
        eos = config.get("eos_token_id")
        if isinstance(eos, list):
            eos = eos[0] if eos else None
        if eos is None:
            token = config.get("eos_token")
            if isinstance(token, list):
                token = next((t for t in token if t in content_to_id), None)
            if isinstance(token, str):
                eos = content_to_id.get(token)
        if eos is not None:
            break
    if eos is None:
        raise SystemExit(f"no eos_token_id/eos_token in {model_dir}")
    return int(eos), special_ids, data


def _wait_for_sockets(paths: list[str], procs: list[subprocess.Popen], timeout_s: float = 300.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if all(Path(p).exists() for p in paths):
            return
        for p in procs:
            if p.poll() is not None:
                raise RuntimeError(f"process pid={p.pid} exited during startup (code {p.returncode})")
        time.sleep(0.1)
    raise TimeoutError(f"sockets not ready after {timeout_s:.0f}s: {paths}")


def _run_frontend_bridge(args: argparse.Namespace) -> None:
    """Subprocess entrypoint under MiniInfer's Python 3.10 venv hosting `FrontendServer`."""
    sys.path.insert(0, str(_MINIINFER_ROOT))
    from miniinfer.server.cpp_frontend import create_frontend_server, load_native_frontend

    native = load_native_frontend()
    router = native.RouterEngineClient()
    client = native.UnixIpcEngineClient()
    client.connect(args.engine_socket)
    router.add_client(client)

    frontend = create_frontend_server(
        router,
        None,
        model_name=args.served_model_name,
        tokenizer_socket=args.tokenizer_socket,
        eos_token_id=int(args.eos_token_id),
    )

    stop = False

    def _on_sig(_sig, _frame) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    port = frontend.start(args.host, int(args.port), int(args.workers))
    print(
        f"[finfer-serve-v2] ready on http://{args.host}:{port} model={args.served_model_name}",
        flush=True,
    )
    try:
        while not stop:
            time.sleep(0.2)
    finally:
        frontend.stop()
        client.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="FInfer V2 server using MiniInfer frontend + tokenizer")
    ap.add_argument("--model", default="/home/lzy/models/Qwen3-0.6B")
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--max-context-len", type=int, default=8192)
    ap.add_argument("--max-prefill-tokens", type=int, default=2048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    ap.add_argument("--dtype", default="bfloat16", choices=["auto", "bfloat16", "float16"])
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--no-cuda-graph", action="store_true")
    ap.add_argument("--no-overlap", action="store_true")

    # Internal flags when invoked as MiniInfer frontend bridge subprocess
    ap.add_argument("--_frontend-only", action="store_true")
    ap.add_argument("--engine-socket", default="")
    ap.add_argument("--tokenizer-socket", default="")
    ap.add_argument("--eos-token-id", type=int, default=151645)
    args = ap.parse_args()

    if args._frontend_only:
        _run_frontend_bridge(args)
        return

    if not _MINIINFER_TOKENIZER_BIN.is_file():
        raise SystemExit(f"missing tokenizer binary: {_MINIINFER_TOKENIZER_BIN}")
    if not _MINIINFER_PYTHON.is_file():
        raise SystemExit(f"missing MiniInfer python venv: {_MINIINFER_PYTHON}")

    model_dir = Path(args.model)
    model_name = args.served_model_name or model_dir.name
    eos_token_id, special_ids, merged_tokenizer = _tokenizer_meta(model_dir)

    repo_root = Path(__file__).resolve().parents[1]
    worker_python = repo_root / ".venv" / "bin" / "python"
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
        tok_sock = str(Path(tmpdir) / "tokenizer.sock")
        eng_sock = str(Path(tmpdir) / "engine_0.sock")
        tok_json = str(Path(tmpdir) / "tokenizer.json")
        Path(tok_json).write_text(json.dumps(merged_tokenizer), encoding="utf-8")

        tok_proc = subprocess.Popen(
            [
                str(_MINIINFER_TOKENIZER_BIN),
                "--socket",
                tok_sock,
                "--tokenizer-json",
                tok_json,
                "--eos-token-id",
                str(eos_token_id),
                "--special-token-ids",
                ",".join(str(i) for i in special_ids),
            ]
        )

        worker_cmd = [
            str(worker_python),
            "-m",
            "finfer.server.miniinfer_ipc_worker",
            "--model",
            str(args.model),
            "--socket",
            eng_sock,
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
        if args.no_overlap:
            worker_cmd.append("--no-overlap")
        eng_proc = subprocess.Popen(worker_cmd, env=env_worker)

        _wait_for_sockets([tok_sock, eng_sock], [tok_proc, eng_proc])

        fe_proc = subprocess.Popen(
            [
                str(_MINIINFER_PYTHON),
                str(Path(__file__).resolve()),
                "--_frontend-only",
                "--served-model-name",
                model_name,
                "--host",
                str(args.host),
                "--port",
                str(args.port),
                "--workers",
                str(args.workers),
                "--engine-socket",
                eng_sock,
                "--tokenizer-socket",
                tok_sock,
                "--eos-token-id",
                str(eos_token_id),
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
