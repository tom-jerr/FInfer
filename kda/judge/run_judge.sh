#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <task_dir> <kernel|engine>" >&2
  exit 2
fi

TASK_DIR="$1"
KIND="$2"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CODEX_BIN="${CODEX_BIN:-$(command -v codex || echo /home/lzy/.local/bin/codex)}"

if [[ "$KIND" == "kernel" ]]; then
  RUBRIC="$REPO_ROOT/kda/judge/judge_prompt_kernel.md"
elif [[ "$KIND" == "engine" ]]; then
  RUBRIC="$REPO_ROOT/kda/judge/judge_prompt_engine.md"
else
  echo "ERROR: kind must be 'kernel' or 'engine'" >&2
  exit 2
fi

echo "[1/2] Running deterministic contract gate..."
STATIC_JSON="$(python3 "$REPO_ROOT/kda/judge/check_contract.py" "$TASK_DIR" --repo-root "$REPO_ROOT")" || {
  echo "$STATIC_JSON"
  echo "HARD REJECT: check_contract.py failed." >&2
  exit 1
}
echo "$STATIC_JSON"

OUT_REPORT="$REPO_ROOT/$TASK_DIR/docs/judge_report.md"
mkdir -p "$(dirname "$OUT_REPORT")"

CODEX_EFFORT="${CODEX_REASONING_EFFORT:-medium}"
echo "[2/2] Invoking independent Codex Judge (read-only sandbox, effort=$CODEX_EFFORT)..."
{
  cat "$RUBRIC"
  echo ""
  echo "## Task Directory"
  echo "\`$TASK_DIR\`"
  echo ""
  echo "## Static Contract Gate Output"
  echo '```json'
  echo "$STATIC_JSON"
  echo '```'
  echo ""
  if [[ "$KIND" == "kernel" ]]; then
    echo "Please inspect the files under \`$TASK_DIR\` (prompt.md, contract.json, baseline/, solution/, bench/, docs/results.md, profile/) directly in read-only mode and produce your audit report."
  else
    echo "Please inspect \`$TASK_DIR\` (prompt.md, contract.json, bench/, docs/results.md, docs/baseline.json, docs/cand2.json) and the scoped \`git diff -- include/ src/\` directly in read-only mode and produce your audit report."
  fi
} | "$CODEX_BIN" exec -s read-only -C "$REPO_ROOT" -c "model_reasoning_effort=\"$CODEX_EFFORT\"" --ephemeral -o "$OUT_REPORT" -

echo "=== Judge Report saved to $OUT_REPORT ==="
cat "$OUT_REPORT"
grep -q "VERDICT: PASS" "$OUT_REPORT"
