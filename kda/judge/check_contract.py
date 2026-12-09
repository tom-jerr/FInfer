#!/usr/bin/env python3
"""Deterministic anti-hack & contract gate for FInfer KDA tasks (kernel & engine)."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def run_git(args: list[str], cwd: Path) -> str:
    res = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    return res.stdout


def count_branches(text: str) -> int:
    # Count control-flow branches in added lines (ignoring comments)
    branch_re = re.compile(r"\b(if|else\s+if|switch|case)\b|\?[^?:]+:")
    total = 0
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("*") or s.startswith("#"):
            continue
        total += len(branch_re.findall(s))
    return total


def find_suspicious_magic_checks(text: str, forbidden_patterns: list[str]) -> list[str]:
    hits = []
    default_re = re.compile(
        r"\b(?:B|T|batch|seq_len|prompt_len|ctx_len|concurrency)\s*==\s*(\d+)"
    )
    for idx, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("//"):
            continue
        m = default_re.search(s)
        if m:
            val = int(m.group(1))
            if val not in (0, 1, 2, 4, 8, 16, 32, 64, 128):
                hits.append(f"L{idx}: suspicious shape equality check: {s}")
        for pat in forbidden_patterns:
            if re.search(pat, s):
                hits.append(f"L{idx}: forbidden pattern '{pat}': {s}")
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir", help="Path to kda/kernels/<op> or kda/engine/<task>")
    ap.add_argument("--repo-root", default=".", help="Repository root")
    ap.add_argument("--base-ref", default="HEAD", help="Git ref to diff against")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    task_dir = Path(args.task_dir).resolve()
    contract_path = task_dir / "contract.json"
    if not contract_path.exists():
        print(f"ERROR: missing {contract_path}", file=sys.stderr)
        return 2

    contract = json.loads(contract_path.read_text())
    immutable = contract.get("immutable_paths", [])
    allowed = contract.get("allowed_paths", [])
    max_added_loc = contract.get("max_added_loc", 1200)
    max_added_branches = contract.get("max_added_branches", 80)
    forbidden_patterns = contract.get("forbidden_patterns", [])

    # Check git diff against base_ref (tracked changes) + untracked in task_dir
    changed = [
        p.strip()
        for p in run_git(["diff", "--name-only", args.base_ref], repo_root).splitlines()
        if p.strip()
    ]

    violations = []
    for p in changed:
        for imm in immutable:
            if p == imm or p.startswith(imm.rstrip("/") + "/"):
                violations.append(f"IMMUTABLE_PATH_MODIFIED: {p} (matches {imm})")

    # Inspect solution/ files (kernel mode) or git diff added lines of allowed_paths (engine mode)
    code_blobs = []
    solution_dir = task_dir / "solution"
    if solution_dir.exists():
        for fp in sorted(solution_dir.rglob("*")):
            if fp.is_file() and fp.suffix in (".cu", ".cuh", ".cpp", ".hpp", ".h"):
                code_blobs.append((str(fp.relative_to(repo_root)), fp.read_text()))
    else:
        for p in changed:
            if any(p == a or p.startswith(a.rstrip("/") + "/") for a in allowed):
                fp = repo_root / p
                if fp.is_file() and fp.suffix in (".cu", ".cuh", ".cpp", ".hpp", ".h"):
                    diff_out = run_git(["diff", "-U0", args.base_ref, "--", p], repo_root)
                    added_lines = [
                        line[1:]
                        for line in diff_out.splitlines()
                        if line.startswith("+") and not line.startswith("+++")
                    ]
                    code_blobs.append((p, "\n".join(added_lines)))

    total_loc = 0
    total_branches = 0
    magic_hits = []
    for rel, content in code_blobs:
        lines = [l for l in content.splitlines() if l.strip()]
        total_loc += len(lines)
        total_branches += count_branches(content)
        for h in find_suspicious_magic_checks(content, forbidden_patterns):
            magic_hits.append(f"{rel}:{h}")

    if total_loc > max_added_loc:
        violations.append(f"LOC_BUDGET_EXCEEDED: {total_loc} > {max_added_loc}")
    if total_branches > max_added_branches:
        violations.append(
            f"BRANCH_BUDGET_EXCEEDED: {total_branches} > {max_added_branches}"
        )

    # Check required evidence artifacts
    required_files = contract.get("required_evidence", [])
    for rf in required_files:
        if not (task_dir / rf).exists():
            violations.append(f"MISSING_EVIDENCE: {rf}")

    report = {
        "task": contract.get("task_id", task_dir.name),
        "kind": contract.get("kind", "kernel"),
        "scanned_files": [rel for rel, _ in code_blobs],
        "solution_loc": total_loc,
        "solution_branches": total_branches,
        "max_added_loc": max_added_loc,
        "max_added_branches": max_added_branches,
        "magic_warnings": magic_hits,
        "violations": violations,
        "status": "FAIL" if violations else "PASS",
    }
    print(json.dumps(report, indent=2))
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
