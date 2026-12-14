#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-${ROOT_DIR}/.venv/bin/python}"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Python interpreter not executable: $PYTHON_BIN" >&2
    exit 1
fi

EXT_SUFFIX="$("$PYTHON_BIN" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX') or '.so')")"

PYO3_PYTHON="$PYTHON_BIN" cargo build \
    --release \
    -p finfer-py \
    --offline \
    --manifest-path "${ROOT_DIR}/Cargo.toml"

SRC_SO="${ROOT_DIR}/target/release/libfinfer_py.so"
DST_SO="${ROOT_DIR}/python/finfer/_finfer_core${EXT_SUFFIX}"

mkdir -p "$(dirname "$DST_SO")"
cp -f "$SRC_SO" "$DST_SO"

LDD_OUT="$(ldd "$DST_SO")"
printf '%s\n' "$LDD_OUT"

if printf '%s\n' "$LDD_OUT" | grep -qi "libtorch"; then
    echo "ERROR: libtorch linkage detected in $DST_SO" >&2
    exit 1
fi

if printf '%s\n' "$LDD_OUT" | grep -qi "not found"; then
    echo "ERROR: unresolved shared library dependency in $DST_SO" >&2
    exit 1
fi

echo "OK: built $DST_SO with zero libtorch linkage"
