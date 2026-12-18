#!/usr/bin/env python3
"""FInfer V2 3-process OpenAI HTTP/SSE server:
  1. `finfer-tokenizer-server` (pure Rust, HuggingFace `tokenizers`)
  2. `finfer.server.miniinfer_ipc_worker` (Python GPU continuous-batching worker)
  3. `finfer-frontend` (pure Rust, `axum` HTTP/SSE + streaming UTF-8 detokenizer)

All three run as isolated OS processes communicating over Unix Domain Sockets or local TCP.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))

from finfer.logging_utils import get_logger, phase, setup_logging  # noqa: E402

log = get_logger(__name__)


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
    started = time.monotonic()
    deadline = started + timeout_s
    last_log = started
    while time.monotonic() < deadline:
        ready = [_probe_endpoint(a) for a in addrs]
        if all(ready):
            log.info(
                "IPC endpoints ready in %.1fs: %s",
                time.monotonic() - started,
                ", ".join(f"{a}={'OK' if r else 'WAIT'}" for a, r in zip(addrs, ready)),
            )
            return
        for p in procs:
            if p.poll() is not None:
                raise RuntimeError(f"process pid={p.pid} exited during startup (code {p.returncode})")
        now = time.monotonic()
        if now - last_log >= 5.0:
            log.info(
                "waiting for IPC endpoints (%.1fs/%.0fs): %s",
                now - started,
                timeout_s,
                ", ".join(f"{a}={'OK' if r else 'WAIT'}" for a, r in zip(addrs, ready)),
            )
            last_log = now
        time.sleep(0.1)
    raise TimeoutError(f"IPC endpoints not ready after {timeout_s:.0f}s: {addrs}")


def _detect_thinking_template(model_dir: Path) -> bool:
    """True when the checkpoint's chat template prefills `<think>` (Qwen3 Thinking)."""
    jinja = model_dir / "chat_template.jinja"
    if jinja.is_file():
        text = jinja.read_text(encoding="utf-8", errors="replace")
        return "<|im_start|>assistant\\n<think>" in text or "assistant\\n<think>" in text
    cfg_path = model_dir / "tokenizer_config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        text = cfg.get("chat_template") or ""
        # Qwen3 Thinking templates prefilled the generation prompt with <think>\n
        return "\\n<think>" in text and "reasoning_content" in text
    return False

def _fmt_bytes(n: float) -> str:
    n = float(n)
    if n >= 1024 ** 3:
        return f"{n / 1024 ** 3:.2f} GiB"
    if n >= 1024 ** 2:
        return f"{n / 1024 ** 2:.2f} MiB"
    return f"{n / 1024:.1f} KiB"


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
    ap.add_argument("--draft-model", default=None)
    ap.add_argument("--draft-sps-json", default=None)
    ap.add_argument("--draft-vocab-json", help="JSON array of target token IDs for draft proposals")
    ap.add_argument("--draft-graph-mode", choices=("split", "single"), default="split",
                    help="Single graph applies to greedy, overlapped DSpark with burst=1")
    ap.add_argument("--draft-kv-update", choices=["all", "last"], default="all")
    ap.add_argument("--spec-burst-steps", type=int, default=1)
    ap.add_argument("--cuda-graph-buckets", nargs="+", type=int, default=None)
    ap.add_argument("--max-pages", type=int, default=None)
    ap.add_argument("--api-key", default=os.environ.get("FINFER_API_KEY", ""),
                    help="require this API key for /v1/* (or set FINFER_API_KEY)")
    args = ap.parse_args()
    if (args.draft_vocab_json or args.draft_graph_mode == "single") and not args.draft_model:
        ap.error("draft vocabulary and single graph require --draft-model")
    setup_logging("finfer-serve")
    log.debug(
        "serve config: model=%s name=%s host=%s port=%d transport=%s gpu=%d max_seqs=%d "
        "context=%d prefill=%d page=%d dtype=%s mem_util=%.2f graph=%s buckets=%s overlap=%s api_key=%s",
        args.model,
        args.served_model_name,
        args.host,
        args.port,
        args.transport,
        args.gpu,
        args.max_num_seqs,
        args.max_context_len,
        args.max_prefill_tokens,
        args.page_size,
        args.dtype,
        args.gpu_memory_utilization,
        not args.no_cuda_graph,
        args.prefill_graph_buckets,
        not args.no_overlap,
        "enabled" if args.api_key else "disabled",
    )

    repo_root = Path(__file__).resolve().parents[1]
    tok_bin = _find_rust_bin(repo_root, "finfer-tokenizer-server")
    fe_bin = _find_rust_bin(repo_root, "finfer-frontend")
    worker_python = repo_root / ".venv" / "bin" / "python"
    if not worker_python.is_file():
        raise SystemExit(f"missing Python venv: {worker_python}")

    model_dir = Path(args.model)
    model_name = args.served_model_name or model_dir.name
    thinking_template = _detect_thinking_template(model_dir)
    log.info(
        "model=%s served_name=%s thinking_template=%s host=%s port=%d context=%d page_size=%d api_key=%s",
        model_dir,
        model_name,
        thinking_template,
        args.host,
        args.port,
        args.max_context_len,
        args.page_size,
        "enabled" if args.api_key else "disabled",
    )
    log.debug(
        "binaries: tokenizer=%s frontend=%s worker_python=%s",
        tok_bin,
        fe_bin,
        worker_python,
    )
    for sf in sorted(model_dir.glob("*.safetensors")):
        log.debug("  safetensors: %s (%s)", sf.name, _fmt_bytes(sf.stat().st_size))

    env_worker = os.environ.copy()
    env_worker["PYTHONPATH"] = str(repo_root / "python")
    env_worker.setdefault("PYTHONWARNINGS", "ignore")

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
        log.info("spawned tokenizer pid=%d (%s)", tok_proc.pid, tok_addr)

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
        if args.draft_model:
            worker_cmd.extend(["--draft-model", str(args.draft_model)])
        if args.draft_vocab_json:
            worker_cmd.extend(["--draft-vocab-json", args.draft_vocab_json])
        if args.draft_graph_mode == "single":
            worker_cmd.extend(["--draft-graph-mode", "single"])
        if args.draft_sps_json:
            worker_cmd.extend(["--draft-sps-json", str(args.draft_sps_json)])
        if args.draft_kv_update != "all":
            worker_cmd.extend(["--draft-kv-update", str(args.draft_kv_update)])
        if int(args.spec_burst_steps) != 1:
            worker_cmd.extend(["--spec-burst-steps", str(args.spec_burst_steps)])
        if args.cuda_graph_buckets:
            worker_cmd.extend(["--cuda-graph-buckets", *map(str, args.cuda_graph_buckets)])
        if args.max_pages is not None:
            worker_cmd.extend(["--max-pages", str(args.max_pages)])
        eng_proc = subprocess.Popen(worker_cmd, env=env_worker)
        log.info("spawned worker pid=%d (%s)", eng_proc.pid, eng_addr)

        with phase("load model + KV cache + graphs + warmup", logger=log):
            _wait_ready([tok_addr, eng_addr], [tok_proc, eng_proc])

        fe_cmd = [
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
            "--context-length",
            str(args.max_context_len),
            "--tools-python",
            str(worker_python),
            "--tools-script",
            str(repo_root / "scripts" / "finfer_tools.py"),
        ]
        if args.api_key:
            fe_cmd.extend(["--api-key", args.api_key])
        if thinking_template:
            fe_cmd.append("--thinking-template")
        fe_proc = subprocess.Popen(fe_cmd)
        log.info(
            "server ready: http://%s:%d model=%s (frontend pid=%d, context=%d)",
            args.host,
            args.port,
            model_name,
            fe_proc.pid,
            args.max_context_len,
        )

        while not stop:
            for name, p in (("tokenizer", tok_proc), ("engine", eng_proc), ("frontend", fe_proc)):
                if p.poll() is not None:
                    log.error("child %s pid=%d exited unexpectedly with code %d", name, p.pid, p.returncode)
                    raise RuntimeError(f"{name} exited unexpectedly with code {p.returncode}")
            time.sleep(0.2)
    finally:
        with phase("shutdown child processes", logger=log):
            for p in (fe_proc, eng_proc, tok_proc):
                if p is not None and p.poll() is None:
                    p.terminate()
            for p in (fe_proc, eng_proc, tok_proc):
                if p is not None:
                    try:
                        p.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        log.warning("child pid=%d did not exit in 15s, killing", p.pid)
                        p.kill()
                        p.wait()
        shutil.rmtree(tmpdir, ignore_errors=True)
        log.info("serve supervisor stopped")


if __name__ == "__main__":
    main()
