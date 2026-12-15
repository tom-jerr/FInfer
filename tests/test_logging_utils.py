"""Tests for vLLM-style Python logging formatting in finfer.logging_utils."""

from __future__ import annotations

import logging
from pathlib import Path
import re
import sys

_PYTHON_ROOT = str(Path(__file__).resolve().parents[1] / "python")
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

from finfer.logging_utils import _ServiceFormatter


def _make_record(msg: str, level: int = logging.INFO) -> logging.LogRecord:
    return logging.LogRecord(
        name="finfer.test",
        level=level,
        pathname=__file__,
        lineno=42,
        msg=msg,
        args=(),
        exc_info=None,
    )


def test_plain_single_line_matches_vllm_format() -> None:
    fmt = _ServiceFormatter("finfer-worker", color=False)
    out = fmt.format(_make_record("hello"))
    assert re.match(
        r"^\(finfer-worker pid=\d+\) INFO \d{2}-\d{2} \d{2}:\d{2}:\d{2} "
        r"\[test_logging_utils\.py:42\] hello$",
        out,
    ), out


def test_plain_multiline_prefixes_every_line() -> None:
    fmt = _ServiceFormatter("finfer-serve", color=False)
    out = fmt.format(_make_record("line one\nline two", level=logging.WARNING))
    lines = out.splitlines()
    assert len(lines) == 2
    pat = re.compile(
        r"^\(finfer-serve pid=\d+\) WARNING \d{2}-\d{2} \d{2}:\d{2}:\d{2} "
        r"\[test_logging_utils\.py:42\] "
    )
    assert pat.match(lines[0]) and lines[0].endswith("line one")
    assert pat.match(lines[1]) and lines[1].endswith("line two")


def test_colored_format_uses_ansi_and_vllm_layout() -> None:
    fmt = _ServiceFormatter("finfer-worker", color=True)
    out = fmt.format(_make_record("colored", level=logging.ERROR))
    assert "\x1b[" in out
    assert re.search(
        r"\(finfer-worker pid=\d+\)\x1b\[0m \x1b\[31mERROR\x1b\[0m \d{2}-\d{2} \d{2}:\d{2}:\d{2} "
        r"\x1b\[90m\[test_logging_utils\.py:42\]\x1b\[0m colored$",
        out,
    ), repr(out)
