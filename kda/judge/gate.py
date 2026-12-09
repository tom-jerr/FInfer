#!/usr/bin/env python3
"""Authoritative mechanical gate for FInfer KDA tasks (contract + build/bench + metric)."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def _tail(text: str, n: int = 40) -> str:
    lines = text.splitlines()
    return "\n".join(lines[-n:])


def _emit(passed: bool, stage: str, metric: float | None, output: str) -> int:
    print(json.dumps({"pass": passed, "stage": stage, "metric": metric, "tail": _tail(output)}))
    return 0 if passed else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir", help="Path to kda/kernels/<op> or kda/engine/<task>")
    ap.add_argument("--base-ref", default="HEAD", help="Git ref to diff against")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    task_path = Path(args.task_dir)
    if not task_path.is_absolute():
        task_path = (Path.cwd() / task_path) if (Path.cwd() / task_path).exists() else (repo_root / task_path)
    task_path = task_path.resolve()

    contract_path = task_path / "contract.json"
    if not contract_path.exists():
        return _emit(False, "contract", None, f"Missing {contract_path}")

    contract = json.loads(contract_path.read_text())
    check_script = Path(__file__).resolve().with_name("check_contract.py")
    res = subprocess.run(
        [sys.executable, str(check_script), str(task_path), "--repo-root", str(repo_root), "--base-ref", args.base_ref],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return _emit(False, "contract", None, (res.stdout + "\n" + res.stderr).strip())

    gate_cfg = contract.get("gate") or {}
    cmds = gate_cfg.get("cmds") or []
    timeout_s = gate_cfg.get("timeout_s", 1800)
    last_stdout = ""
    for i, cmd in enumerate(cmds):
        try:
            proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            out = f"TIMEOUT after {timeout_s}s: {cmd}\n{exc.stdout or ''}\n{exc.stderr or ''}"
            return _emit(False, f"cmd{i}", None, out)
        last_stdout = proc.stdout
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        if proc.returncode != 0:
            return _emit(False, f"cmd{i}", None, combined)

    regex = gate_cfg.get("metric_regex", "")
    matches = re.findall(regex, last_stdout) if regex else []
    if not matches:
        return _emit(False, "metric", None, last_stdout)

    val = matches[-1] if isinstance(matches[-1], str) else matches[-1][0]
    return _emit(True, "pass", float(val), last_stdout)


if __name__ == "__main__":
    sys.exit(main())
