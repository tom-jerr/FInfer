"""Headless GPU worker speaking MiniInfer's AF_UNIX binary IPC wire protocol."""

from __future__ import annotations

import argparse
import json
from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
import signal
import socket
import struct
import threading
import time

import torch

from finfer import EngineBuilder, Qwen3, SingleGPU
from finfer.logging_utils import (
    clear_activity,
    cuda_memory,
    format_bytes,
    format_vram,
    get_logger,
    log_vram,
    phase,
    set_activity,
    setup_logging,
)

log = get_logger(__name__)

_MSG_GENERATE = 1
_MSG_ABORT = 2
_MSG_TOKEN_OUTPUT = 3
_MSG_REQUEST_USAGE = 4

_HDR_STRUCT = struct.Struct("<IB")
_GEN_HEAD_STRUCT = struct.Struct("<QQifB")
_U32_STRUCT = struct.Struct("<I")
_OUT_HEAD_STRUCT = struct.Struct("<QiBI")
_USAGE_STRUCT = struct.Struct("<QII")


@dataclass
class _IpcGenerateRequest:
    req_id: int
    namespace_id: int
    max_tokens: int
    temperature: float
    ignore_eos: bool
    prompt_token_ids: list[int]
    rendered_prompt: str


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    chunks: list[bytes] = []
    got = 0
    while got < n:
        data = sock.recv(n - got)
        if not data:
            return None
        chunks.append(data)
        got += len(data)
    return b"".join(chunks)


def _recv_frame(sock: socket.socket) -> tuple[int, bytes] | None:
    hdr = _recv_exact(sock, 4)
    if hdr is None:
        return None
    (total,) = _U32_STRUCT.unpack(hdr)
    if total == 0 or total > 64 * 1024 * 1024:
        return None
    body = _recv_exact(sock, total)
    if body is None:
        return None
    return body[0], body[1:]


def _decode_generate(payload: bytes) -> _IpcGenerateRequest | None:
    if len(payload) < _GEN_HEAD_STRUCT.size + 8:
        return None
    req_id, ns_id, max_tokens, temperature, ignore_eos = _GEN_HEAD_STRUCT.unpack_from(
        payload, 0
    )
    off = _GEN_HEAD_STRUCT.size
    (n_toks,) = _U32_STRUCT.unpack_from(payload, off)
    off += 4
    tok_bytes = n_toks * 4
    if off + tok_bytes + 4 > len(payload):
        return None
    prompt_ids = list(struct.unpack_from(f"<{n_toks}i", payload, off))
    off += tok_bytes
    (plen,) = _U32_STRUCT.unpack_from(payload, off)
    off += 4
    if off + plen > len(payload):
        return None
    rendered = payload[off : off + plen].decode("utf-8", errors="replace")
    return _IpcGenerateRequest(
        req_id=int(req_id),
        namespace_id=int(ns_id),
        max_tokens=int(max_tokens),
        temperature=float(temperature),
        ignore_eos=bool(ignore_eos != 0),
        prompt_token_ids=prompt_ids,
        rendered_prompt=rendered,
    )


def _encode_token_output(req_id: int, token_id: int, finished: bool, reason: str) -> bytes:
    reason_bytes = reason.encode("utf-8")
    payload_len = 1 + _OUT_HEAD_STRUCT.size + len(reason_bytes)
    return (
        _HDR_STRUCT.pack(payload_len, _MSG_TOKEN_OUTPUT)
        + _OUT_HEAD_STRUCT.pack(
            int(req_id), int(token_id), 1 if finished else 0, len(reason_bytes)
        )
        + reason_bytes
    )


def _encode_request_usage(req_id: int, prompt_tokens: int, cached_tokens: int) -> bytes:
    payload_len = 1 + _USAGE_STRUCT.size
    return (
        _HDR_STRUCT.pack(payload_len, _MSG_REQUEST_USAGE)
        + _USAGE_STRUCT.pack(int(req_id), int(prompt_tokens), int(cached_tokens))
    )


class _UnixIpcServer:
    """Minimal AF_UNIX server matching MiniInfer's `miniinfer::fe::UnixIpcEngineServer`."""

    def __init__(self, socket_path: str) -> None:
        self.socket_path = socket_path
        self._stop = False
        self._listen_sock: socket.socket | None = None
        self._client_mu = threading.Lock()
        self._client_sock: socket.socket | None = None
        self._in_mu = threading.Lock()
        self._in_cv = threading.Condition(self._in_mu)
        self._incoming: deque[_IpcGenerateRequest] = deque()
        self._aborts: list[int] = []
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self.socket_path.startswith("tcp://"):
            addr = self.socket_path[len("tcp://") :]
            host, port_s = addr.rsplit(":", 1)
            ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            ls.bind((host, int(port_s)))
            ls.listen(4)
            ls.settimeout(0.05)
            self._listen_sock = ls
            self._is_unix = False
        else:
            unix_path = (
                self.socket_path[len("unix://") :]
                if self.socket_path.startswith("unix://")
                else self.socket_path
            )
            p = Path(unix_path)
            if p.exists():
                p.unlink()
            ls = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            ls.bind(unix_path)
            ls.listen(4)
            ls.settimeout(0.05)
            self._listen_sock = ls
            self._unix_path = p
            self._is_unix = True
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop = True
        with self._in_cv:
            self._in_cv.notify_all()
        if self._listen_sock is not None:
            try:
                self._listen_sock.close()
            except OSError:
                pass
            self._listen_sock = None
        with self._client_mu:
            if self._client_sock is not None:
                try:
                    self._client_sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    self._client_sock.close()
                except OSError:
                    pass
                self._client_sock = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        unix_path = getattr(self, "_unix_path", None)
        if unix_path is not None and unix_path.exists():
            try:
                unix_path.unlink()
            except OSError:
                pass

    def _serve_loop(self) -> None:
        assert self._listen_sock is not None
        while not self._stop:
            try:
                cfd, _ = self._listen_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            if not getattr(self, "_is_unix", True):
                try:
                    cfd.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            with self._client_mu:
                self._client_sock = cfd
            log.info("ipc client connected")
            try:
                while not self._stop:
                    frame = _recv_frame(cfd)
                    if frame is None:
                        break
                    msg_type, payload = frame
                    if msg_type == _MSG_GENERATE:
                        req = _decode_generate(payload)
                        if req is not None:
                            with self._in_cv:
                                self._incoming.append(req)
                                self._in_cv.notify()
                    elif msg_type == _MSG_ABORT and len(payload) >= 8:
                        (rid,) = struct.unpack_from("<Q", payload, 0)
                        with self._in_cv:
                            self._aborts.append(int(rid))
                            self._in_cv.notify()
            except OSError:
                pass
            finally:
                with self._client_mu:
                    if self._client_sock is cfd:
                        try:
                            cfd.close()
                        except OSError:
                            pass
                        self._client_sock = None
                        log.info("ipc client disconnected")

    def drain_requests(self, wait_ms: int = 0) -> list[_IpcGenerateRequest]:
        with self._in_cv:
            if wait_ms > 0 and not self._incoming and not self._aborts and not self._stop:
                self._in_cv.wait(timeout=wait_ms / 1000.0)
            res = list(self._incoming)
            self._incoming.clear()
            return res

    def drain_aborts(self) -> list[int]:
        with self._in_mu:
            res = list(self._aborts)
            self._aborts.clear()
            return res

    def push_output(self, req_id: int, token_id: int, finished: bool, reason: str = "") -> None:
        frame = _encode_token_output(req_id, token_id, finished, reason)
        with self._client_mu:
            cfd = self._client_sock
            if cfd is None:
                return
            try:
                cfd.sendall(frame)
            except OSError:
                pass

    def push_usage(self, req_id: int, prompt_tokens: int, cached_tokens: int) -> None:
        frame = _encode_request_usage(req_id, prompt_tokens, cached_tokens)
        with self._client_mu:
            cfd = self._client_sock
            if cfd is None:
                return
            try:
                cfd.sendall(frame)
            except OSError:
                pass


def _warmup_engine(engine, max_prefill_tokens: int, max_context_len: int) -> None:
    # Brief decode + prefill warmup so FlashInfer JIT/cuBLAS paths are hot before serving.
    _, s0, g0 = engine.submit([1, 2, 3, 4], max_new_tokens=2, ignore_eos=True)
    while engine.live_requests() > 0:
        engine.step()
    warm_len = min(2048, max_prefill_tokens, max_context_len - 8)
    if warm_len >= 16:
        prompt = [100 + (i % 512) for i in range(warm_len)]
        _, s1, g1 = engine.submit(prompt, max_new_tokens=2, ignore_eos=True)
        engine.step()
        if (s1, g1) in engine.executor._active_by_slot:
            engine.cancel(s1, g1)
    torch.cuda.synchronize()


def _log_scheduler_state(
    engine,
    pending: deque,
    fe_to_eng: dict,
    eng_to_fe: dict,
    *,
    reason: str,
    level: str = "info",
) -> None:
    """Prints a concise scheduler + engine snapshot for crash/post-mortem inference."""
    try:
        state = engine.debug_state()
        kv = state.get("kv", {})
        eng = state.get("engine", {})
        reqs = state.get("requests", [])
        req_txt = ",".join(
            f"#{r['req_id']}:{r['generated_tokens']}/{r['max_new_tokens']}tok"
            for r in reqs[:6]
        ) or "-"
        total_pages = max(1, int(kv.get("total_pages", 1)))
        active_pages = int(kv.get("active_pages", 0))
        log_fn = getattr(log, level, log.info)
        log_fn(
            "scheduler[%s]: live=%d active_slots=%d queued=%d map_fe=%d map_eng=%d "
            "pending_decode=%s kv=%d/%d pages (%.1f%%) reqs=[%s] | engine: capacity=%d tokens %s/token | VRAM %s",
            reason,
            int(state.get("live_requests", 0)),
            int(state.get("active_slots", 0)),
            len(pending),
            len(fe_to_eng),
            len(eng_to_fe),
            "yes" if state.get("pending_decode") is not None else "no",
            active_pages,
            total_pages,
            100.0 * active_pages / total_pages,
            req_txt,
            int(eng.get("kv_capacity_tokens", 0)),
            format_bytes(int(eng.get("kv_per_token_bytes", 0))),
            format_vram(cuda_memory(engine.executor.kv_pool.device)),
        )
    except Exception as exc:
        log.warning("scheduler debug snapshot failed: %s", exc)


def _stats_loop(engine, stop_event: threading.Event, interval: float) -> None:
    while not stop_event.wait(interval):
        try:
            kv_pool = engine.executor.kv_pool
            active_pages = int(engine.active_pages())
            free_pages = int(engine.free_pages())
            evictable_pages = int(engine.evictable_pages())
            total_pages = max(1, int(kv_pool.num_pages))
            max_tokens = int(kv_pool.num_pages * kv_pool.page_size)
            active_tokens = int(active_pages * kv_pool.page_size)
            log.info(
                "KV/VRAM: VRAM %s | KV %d/%d pages (%.1f%%), %d/%d tokens (%.1f%%), evictable=%d | live=%d",
                format_vram(cuda_memory(kv_pool.device)),
                active_pages,
                total_pages,
                100.0 * active_pages / total_pages,
                active_tokens,
                max_tokens,
                100.0 * active_tokens / max(1, max_tokens),
                evictable_pages,
                int(engine.live_requests()),
            )
        except Exception as exc:
            log.warning("runtime stats failed: %s", exc)


def main() -> None:
    ap = argparse.ArgumentParser(description="FInfer V2 MiniInfer IPC Worker")
    ap.add_argument("--model", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--max-context-len", type=int, default=8192)
    ap.add_argument("--max-prefill-tokens", type=int, default=2048)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--dtype", default="bfloat16", choices=["auto", "bfloat16", "float16"])
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    ap.add_argument("--no-cuda-graph", action="store_true")
    ap.add_argument("--prefill-graph-buckets", nargs="+", type=int, default=())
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
    args = ap.parse_args()
    if (args.draft_vocab_json or args.draft_graph_mode == "single") and not args.draft_model:
        ap.error("draft vocabulary and single graph require --draft-model")
    setup_logging("finfer-worker")
    log.debug(
        "worker args: model=%s socket=%s gpu=%d max_num_seqs=%d max_context_len=%d "
        "max_prefill_tokens=%d page_size=%d dtype=%s gpu_mem_util=%.2f cuda_graph=%s overlap=%s",
        args.model,
        args.socket,
        args.gpu,
        args.max_num_seqs,
        args.max_context_len,
        args.max_prefill_tokens,
        args.page_size,
        args.dtype,
        args.gpu_memory_utilization,
        not args.no_cuda_graph,
        not args.no_overlap,
    )

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "auto": None}

    if not torch.cuda.is_available():
        log.error("CUDA is not available; worker cannot start")
        raise SystemExit(1)
    props = torch.cuda.get_device_properties(0)
    total_vram_gb = props.total_memory / (1024**3)
    vram_budget_gb = min(5.5, max(2.5, total_vram_gb * float(args.gpu_memory_utilization)))
    log.info(
        "CUDA context: %s (sm%d.%d) | VRAM %s",
        props.name,
        props.major,
        props.minor,
        format_vram(cuda_memory(0)),
    )

    model = Qwen3(args.model, dtype=dtype_map[args.dtype], device="cuda")
    draft_model = None
    draft_planner = None
    if args.draft_model:
        from finfer import DSparkDraftModel

        ids = None
        if args.draft_vocab_json:
            with open(args.draft_vocab_json, encoding="utf-8") as f:
                ids = json.load(f)
            if not isinstance(ids, list):
                raise ValueError("--draft-vocab-json must contain an array of token IDs")
        draft_model = DSparkDraftModel(args.draft_model, draft_vocab_ids=ids)
        log.info("DSpark draft vocab=%d, graph=%s", draft_model.draft_vocab_size, args.draft_graph_mode)
        if args.draft_sps_json:
            from finfer.speculative import DSparkBudgetPlanner, SpsCostTable

            sps_tbl = SpsCostTable.from_json(args.draft_sps_json)
            gamma = int(draft_model.config.gamma)
            draft_planner = DSparkBudgetPlanner(
                gamma=gamma,
                width=gamma + 1,
                sps_table=sps_tbl,
            )
    engine = EngineBuilder(
        model=model,
        parallel=SingleGPU(),
        max_batch=int(args.max_num_seqs),
        max_seq_len=int(args.max_context_len),
        max_prefill_tokens=int(args.max_prefill_tokens),
        page_size=int(args.page_size),
        vram_budget_gb=vram_budget_gb,
        max_pages=args.max_pages,
        enable_cuda_graph=not args.no_cuda_graph,
        cuda_graph_buckets=args.cuda_graph_buckets,
        prefill_graph_buckets=args.prefill_graph_buckets,
        enable_overlap=not args.no_overlap,
        draft_model=draft_model,
        draft_budget_planner=draft_planner,
        draft_kv_update=str(args.draft_kv_update),
        draft_graph_mode=args.draft_graph_mode,
        spec_burst_steps=int(args.spec_burst_steps),
    ).build()

    warmup_started = time.perf_counter()
    _warmup_engine(engine, int(args.max_prefill_tokens), int(args.max_context_len))
    log.info(
        "Warmup: %.2fs | VRAM %s",
        time.perf_counter() - warmup_started,
        format_vram(cuda_memory(0)),
    )

    stop = False
    debug_requested = False

    def _on_sig(_sig, _frame) -> None:
        nonlocal stop
        stop = True

    def _on_sigusr1(_sig, _frame) -> None:
        nonlocal debug_requested
        debug_requested = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _on_sigusr1)

    ipc = _UnixIpcServer(args.socket)
    ipc.start()
    log.info("IPC ready: %s", args.socket)

    stats_stop = threading.Event()
    try:
        stats_interval = float(os.environ.get("FINFER_LOG_STATS_INTERVAL", "30"))
    except ValueError:
        stats_interval = 30.0
    if stats_interval > 0:
        threading.Thread(
            target=_stats_loop,
            args=(engine, stats_stop, stats_interval),
            name="finfer-stats",
            daemon=True,
        ).start()
        log.debug("periodic runtime stats interval=%.1fs", stats_interval)

    pending: deque[_IpcGenerateRequest] = deque()
    fe_to_eng: dict[int, tuple[int, int, int]] = {}  # fe_req_id -> (eng_req_id, slot, gen)
    eng_to_fe: dict[int, tuple[int, int]] = {}  # eng_req_id -> (fe_req_id, max_tokens)
    req_started: dict[int, float] = {}
    req_first_token: dict[int, bool] = {}
    was_idle_state = True
    try:
        scheduler_debug_interval = float(os.environ.get("FINFER_SCHEDULER_DEBUG_INTERVAL", "0"))
    except ValueError:
        scheduler_debug_interval = 0.0
    scheduler_debug_steps = os.environ.get("FINFER_SCHEDULER_DEBUG", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    last_scheduler_debug = time.monotonic()

    try:
        while not stop:
            was_idle = not eng_to_fe and not pending
            reqs = ipc.drain_requests(wait_ms=10 if was_idle else 0)
            if was_idle and reqs:
                # Match MiniInfer's brief burst coalescing window so shared prefixes arrive together.
                deadline = time.monotonic() + 0.010
                while time.monotonic() < deadline:
                    more = ipc.drain_requests(wait_ms=1)
                    if not more:
                        break
                    reqs.extend(more)
            pending.extend(reqs)

            if was_idle and not reqs and engine.live_requests() == 0 and was_idle_state:
                set_activity("idle: waiting for requests", watch=False)
            was_idle_state = not reqs and engine.live_requests() == 0

            for fe_rid in ipc.drain_aborts():
                pending = deque(r for r in pending if r.req_id != fe_rid)
                entry = fe_to_eng.pop(fe_rid, None)
                if entry is not None:
                    eng_rid, slot, gen = entry
                    eng_to_fe.pop(eng_rid, None)
                    try:
                        engine.cancel(slot, gen)
                    except Exception:
                        pass
                    log.debug("abort request: fe_req=%d eng_req=%d", fe_rid, eng_rid)
                else:
                    log.debug("abort request: fe_req=%d (dropped before submit)", fe_rid)
                req_started.pop(fe_rid, None)
                req_first_token.pop(fe_rid, None)

            while pending and engine.live_requests() < int(args.max_num_seqs):
                r = pending.popleft()
                if not r.prompt_token_ids:
                    log.error("reject request %d: empty prompt_token_ids", r.req_id)
                    ipc.push_output(r.req_id, -1, True, "error: empty prompt_token_ids")
                    continue
                try:
                    eng_rid, slot, gen = engine.submit(
                        r.prompt_token_ids,
                        max_new_tokens=max(1, r.max_tokens),
                        temperature=float(r.temperature),
                        ignore_eos=bool(r.ignore_eos),
                    )
                except Exception as exc:
                    log.exception("engine.submit failed for request %d", r.req_id)
                    ipc.push_output(r.req_id, -1, True, f"error: {exc}")
                    continue
                fe_to_eng[r.req_id] = (eng_rid, slot, gen)
                eng_to_fe[eng_rid] = (r.req_id, r.max_tokens)
                req_started[r.req_id] = time.perf_counter()
                req_first_token[r.req_id] = False
                log.debug(
                    "generate request: fe_req=%d eng_req=%d slot=%d gen=%d prompt_tokens=%d "
                    "max_new_tokens=%d temperature=%.2f ignore_eos=%s live_requests=%d "
                    "KV active_pages=%d free_pages=%d",
                    r.req_id,
                    eng_rid,
                    slot,
                    gen,
                    len(r.prompt_token_ids),
                    r.max_tokens,
                    r.temperature,
                    r.ignore_eos,
                    engine.live_requests(),
                    engine.active_pages(),
                    engine.free_pages(),
                )

            now = time.monotonic()
            if scheduler_debug_steps and engine.live_requests() > 0:
                _log_scheduler_state(
                    engine, pending, fe_to_eng, eng_to_fe, reason="step", level="debug"
                )
            if debug_requested or (
                scheduler_debug_interval > 0
                and now - last_scheduler_debug >= scheduler_debug_interval
            ):
                _log_scheduler_state(
                    engine,
                    pending,
                    fe_to_eng,
                    eng_to_fe,
                    reason="signal" if debug_requested else "periodic",
                    level="info",
                )
                debug_requested = False
                last_scheduler_debug = now

            if (
                engine.live_requests() == 0
                and engine.executor._pending_decode is None
                and engine.executor._pending_spec_decode is None
            ):
                continue

            set_activity(
                f"engine step (live_requests={engine.live_requests()}, pending={len(pending)})",
                watch=True,
            )
            if args.no_overlap:
                emitted = engine.step_with_outputs()
            else:
                emitted = engine.step_overlap_with_outputs()
            if emitted:
                for eng_rid, tok_id, fin in emitted:
                    info = eng_to_fe.get(eng_rid)
                    if info is None:
                        continue
                    fe_rid, _max_toks = info
                    reason = "stop" if fin else ""
                    if not req_first_token.get(fe_rid, False):
                        req_first_token[fe_rid] = True
                        started = req_started.get(fe_rid, time.perf_counter())
                        log.debug(
                            "first token: fe_req=%d eng_req=%d token=%d ttft=%.1fms",
                            fe_rid,
                            eng_rid,
                            tok_id,
                            (time.perf_counter() - started) * 1000.0,
                        )
                    if fin:
                        prompt_tokens = 0
                        cached_tokens = 0
                        out_tokens = 0
                        try:
                            out_info = engine.outputs(eng_rid)
                            prompt_tokens = int(out_info.prompt_tokens)
                            cached_tokens = int(out_info.cached_tokens)
                            out_tokens = len(out_info.token_ids)
                        except Exception:
                            pass
                        elapsed_s = max(time.perf_counter() - req_started.get(fe_rid, time.perf_counter()), 1e-9)
                        log.debug(
                            "finish request: fe_req=%d eng_req=%d reason=%s generated_tokens=%d "
                            "elapsed=%.2fs tps=%.1f prompt_tokens=%d cached_tokens=%d "
                            "KV active_pages=%d free_pages=%d",
                            fe_rid,
                            eng_rid,
                            reason or "stop",
                            out_tokens,
                            elapsed_s,
                            out_tokens / elapsed_s,
                            prompt_tokens,
                            cached_tokens,
                            engine.active_pages(),
                            engine.free_pages(),
                        )
                        ipc.push_usage(fe_rid, prompt_tokens, cached_tokens)
                        req_started.pop(fe_rid, None)
                        req_first_token.pop(fe_rid, None)
                    ipc.push_output(fe_rid, tok_id, fin, reason)
                    if fin:
                        eng_to_fe.pop(eng_rid, None)
                        fe_to_eng.pop(fe_rid, None)
    except Exception:
        log.exception("worker main loop crashed")
        _log_scheduler_state(
            engine, pending, fe_to_eng, eng_to_fe, reason="crash", level="error"
        )
        raise
    finally:
        _log_scheduler_state(engine, pending, fe_to_eng, eng_to_fe, reason="shutdown", level="debug")
        stats_stop.set()
        clear_activity()
        ipc.stop()
        engine.close()
        log.debug("worker stopped")


if __name__ == "__main__":
    main()
