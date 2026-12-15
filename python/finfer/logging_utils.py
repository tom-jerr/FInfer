"""Colored vLLM-style logging with file:line, phase timing and stall watchdog."""

from __future__ import annotations

from contextlib import contextmanager
import logging
import os
import sys
import threading
import time

RESET = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[90m"
RED = "\x1b[31m"
GREEN = "\x1b[32m"
YELLOW = "\x1b[33m"
BLUE = "\x1b[34m"
MAGENTA = "\x1b[35m"
CYAN = "\x1b[36m"

_SERVICE_COLORS = {
    "finfer-serve": MAGENTA,
    "finfer-worker": CYAN,
    "finfer-tokenizer": GREEN,
    "finfer-frontend": BLUE,
}
_LEVEL_COLORS = {
    "DEBUG": DIM,
    "INFO": GREEN,
    "WARNING": YELLOW,
    "ERROR": RED,
    "CRITICAL": BOLD + RED,
}


def _color_enabled() -> bool:
    mode = os.environ.get("FINFER_LOG_COLOR", "auto").strip().lower()
    # Explicit mode wins (so users can force colors even when NO_COLOR is set).
    if mode in ("always", "1", "true", "yes", "on"):
        return True
    if mode in ("never", "0", "false", "no", "off"):
        return False
    if os.environ.get("NO_COLOR") is not None:
        return False
    return bool(getattr(sys.stderr, "isatty", lambda: False)())


class _ServiceFormatter(logging.Formatter):
    def __init__(self, service: str, color: bool) -> None:
        super().__init__()
        self.service = service
        self.color = color

    def format(self, record: logging.LogRecord) -> str:
        ts = time.strftime("%m-%d %H:%M:%S", time.localtime(record.created))
        level = record.levelname
        loc = f"{record.filename}:{record.lineno}"
        pid = record.process if record.process is not None else os.getpid()
        message = record.getMessage()
        if record.exc_info:
            message += "\n" + self.formatException(record.exc_info)
        if not self.color:
            prefix = f"({self.service} pid={pid}) {level} {ts} [{loc}] "
        else:
            svc_color = _SERVICE_COLORS.get(self.service, CYAN)
            lvl_color = _LEVEL_COLORS.get(level, "")
            prefix = (
                f"{svc_color}({self.service} pid={pid}){RESET} "
                f"{lvl_color}{level}{RESET} {ts} "
                f"{DIM}[{loc}]{RESET} "
            )
        lines = message.splitlines()
        if not lines:
            return prefix
        return "\n".join(f"{prefix}{line}" for line in lines)


def setup_logging(service: str, level: str | None = None) -> logging.Logger:
    """Configure the shared `finfer` logger once for a service process."""
    logger = logging.getLogger("finfer")
    logger.setLevel((level or os.environ.get("FINFER_LOG_LEVEL", "INFO")).upper())
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_ServiceFormatter(service, _color_enabled()))
    logger.addHandler(handler)
    _ensure_watchdog(logger)
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    logger = logging.getLogger("finfer")
    if not logger.handlers:
        setup_logging("finfer-worker")
    return logger if not name else logger.getChild(name)


# ---------------------------------------------------------------------------
# Current phase/activity tracking + stall watchdog
# ---------------------------------------------------------------------------

_activity_lock = threading.Lock()
_activity: dict[str, object] = {
    "name": "idle",
    "where": "-",
    "started": time.monotonic(),
    "watch": False,
    "last_warn": 0.0,
}
_watchdog_thread: threading.Thread | None = None


def _caller_location(depth: int = 1) -> str:
    try:
        frame = sys._getframe(depth + 1)
        # Skip logging_utils / contextlib wrapper frames so the reported file:line
        # is the actual call site (e.g. `with phase(...)` in builder.py).
        while frame is not None and os.path.basename(frame.f_code.co_filename) in (
            "logging_utils.py",
            "contextlib.py",
        ):
            frame = frame.f_back
        if frame is None:
            return "?"
        return f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno} {frame.f_code.co_name}"
    except Exception:
        return "?"


def set_activity(name: str, *, watch: bool = True, where: str | None = None) -> None:
    """Record the currently-running stage (used by the stall watchdog)."""
    loc = where or _caller_location(1)
    now = time.monotonic()
    with _activity_lock:
        if _activity["name"] != name or not _activity["watch"]:
            _activity["started"] = now
            _activity["last_warn"] = 0.0
        _activity["name"] = name
        _activity["where"] = loc
        _activity["watch"] = watch


def clear_activity(name: str | None = None) -> None:
    with _activity_lock:
        if name is None or _activity["name"] == name:
            _activity["name"] = "idle"
            _activity["where"] = "-"
            _activity["started"] = time.monotonic()
            _activity["watch"] = False
            _activity["last_warn"] = 0.0


def _ensure_watchdog(logger: logging.Logger) -> None:
    global _watchdog_thread
    with _activity_lock:
        if _watchdog_thread is not None and _watchdog_thread.is_alive():
            return
    try:
        threshold = float(os.environ.get("FINFER_LOG_STALL_SEC", "10"))
    except ValueError:
        threshold = 10.0

    def _loop() -> None:
        while True:
            time.sleep(0.5)
            with _activity_lock:
                watch = bool(_activity["watch"])
                name = str(_activity["name"])
                where = str(_activity["where"])
                started = float(_activity["started"])
                last_warn = float(_activity["last_warn"])
            if not watch or not name:
                continue
            now = time.monotonic()
            elapsed = now - started
            if elapsed >= threshold and now - last_warn >= threshold:
                logger.warning(
                    "STALL: phase '%s' has been running for %.1fs (entered at %s)",
                    name,
                    elapsed,
                    where,
                )
                with _activity_lock:
                    _activity["last_warn"] = now

    _watchdog_thread = threading.Thread(target=_loop, name="finfer-log-watchdog", daemon=True)
    _watchdog_thread.start()


@contextmanager
def phase(
    name: str,
    *,
    logger: logging.Logger | None = None,
    level: int = logging.INFO,
    watch: bool = True,
    log_start: bool = False,
    log_done: bool = True,
):
    """Times a stage, updates stall activity, and logs start / done / failure."""
    log = logger or get_logger()
    where = _caller_location(1)
    set_activity(name, watch=watch, where=where)
    started = time.perf_counter()
    if log_start:
        log.log(level, "-> %s", name, stacklevel=3)
    try:
        yield
    except Exception:
        log.exception("!! %s failed after %.1f ms (at %s)", name, (time.perf_counter() - started) * 1000, where)
        raise
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000
        if log_done:
            log.log(level, "<- %s done in %.1f ms", name, elapsed_ms, stacklevel=3)
        if watch:
            clear_activity(name)


# ---------------------------------------------------------------------------
# VRAM helpers
# ---------------------------------------------------------------------------

def format_bytes(n: float | int) -> str:
    n = float(n)
    if abs(n) >= 1024 ** 3:
        return f"{n / (1024 ** 3):.2f} GiB"
    if abs(n) >= 1024 ** 2:
        return f"{n / (1024 ** 2):.2f} MiB"
    if abs(n) >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n:.0f} B"


def cuda_memory(device: int | str | object = 0) -> dict[str, int] | None:
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        if isinstance(device, torch.device):
            dev = device
        elif isinstance(device, int):
            dev = torch.device("cuda", device)
        else:
            dev = torch.device(str(device))
        if dev.type != "cuda":
            dev = torch.device("cuda", torch.cuda.current_device())
        free, total = torch.cuda.mem_get_info(dev)
        props = torch.cuda.get_device_properties(dev)
        index = dev.index if dev.index is not None else torch.cuda.current_device()
        return {
            "free": int(free),
            "total": int(total),
            "used": int(total - free),
            "allocated": int(torch.cuda.memory_allocated(dev)),
            "reserved": int(torch.cuda.memory_reserved(dev)),
            "peak_allocated": int(torch.cuda.max_memory_allocated(dev)),
            "device": str(props.name),
            "device_index": int(index),
        }
    except Exception:
        return None


def format_vram(info: dict[str, int] | None, *, detail: bool = False) -> str:
    if info is None:
        return "CUDA unavailable"
    total = max(1, int(info["total"]))
    used = int(info["used"])
    pct = 100.0 * used / total
    text = (
        f"{format_bytes(used)}/{format_bytes(total)} used ({pct:.1f}%), "
        f"{format_bytes(info['free'])} free"
    )
    if detail:
        text += (
            f" | torch alloc={format_bytes(info['allocated'])} "
            f"reserved={format_bytes(info['reserved'])} peak={format_bytes(info['peak_allocated'])}"
        )
    return text


def log_vram(
    stage: str,
    *,
    device: int | str | object = 0,
    logger: logging.Logger | None = None,
    detail: bool = False,
) -> dict[str, int] | None:
    log = logger or get_logger()
    info = cuda_memory(device)
    if info is None:
        log.info("VRAM[%s]: CUDA unavailable", stage, stacklevel=2)
        return None
    log.info("VRAM[%s]: %s", stage, format_vram(info, detail=detail), stacklevel=2)
    if detail:
        log.debug(
            "VRAM[%s] detail: device=%s cuda=%d",
            stage,
            info["device"],
            info["device_index"],
        )
    return info
