#!/usr/bin/env bash
# Expose the locally running FInfer server (127.0.0.1:30000) to the internet
# through a free SSH reverse tunnel (localhost.run). Internet access requires
# the API key stored in .finfer_api_key (or FINFER_API_KEY).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KEY_FILE="$ROOT/.finfer_api_key"
URL_FILE="$ROOT/.public_url"
LOG_FILE="$ROOT/.tunnel.log"

if [ ! -f "$KEY_FILE" ]; then
  python3 -c "import secrets; print('finfer-'+secrets.token_urlsafe(18))" > "$KEY_FILE"
  chmod 600 "$KEY_FILE"
fi
KEY="$(cat "$KEY_FILE")"

if ! curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:30000/health >/dev/null 2>&1; then
  cat >&2 <<EOF
FInfer is not running on 127.0.0.1:30000.
Start it with API key auth first:
  FINFER_API_KEY="$KEY" "$ROOT/finfer" serve --model /home/lzy/models/Qwen3-4B-Thinking-NVFP4 --host 0.0.0.0 --port 30000
EOF
  exit 1
fi

echo "API key: $KEY" >&2
echo "Starting SSH reverse tunnel (https://<random>.app.lhr.life -> 127.0.0.1:30000)..."
echo "Open the printed https URL, click API Key, and enter the key above."
ssh -T \
  -o StrictHostKeyChecking=no \
  -o UserKnownHostsFile=/tmp/finfer_known_hosts \
  -o ServerAliveInterval=30 \
  -o ExitOnForwardFailure=yes \
  -R 80:127.0.0.1:30000 \
  nokey@localhost.run 2>&1 | tee "$LOG_FILE"
