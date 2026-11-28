#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
if [[ -f "$ROOT/.env.local" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env.local"
  set +a
elif [[ -f "$ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env"
  set +a
fi

VPS_HOST="${VPS_HOST:-}"
VPS_USER="${VPS_USER:-ubuntu}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
LOCAL_PORT="${LOCAL_PORT:-8765}"
REMOTE_PORT="${REMOTE_PORT:-18765}"

if [[ -z "$VPS_HOST" ]]; then
  echo "请设置 VPS_HOST 环境变量或在 .env.local 中配置（例如 VPS_HOST=1.2.3.4）" >&2
  exit 1
fi

echo "[Tunnel] Connecting Mac 127.0.0.1:${LOCAL_PORT} <-> VPS ${VPS_USER}@${VPS_HOST} (127.0.0.1:${REMOTE_PORT})"
while true; do
  ssh -i "$SSH_KEY" \
    -N \
    -o BatchMode=yes \
    -o StrictHostKeyChecking=accept-new \
    -o ServerAliveInterval=15 \
    -o ServerAliveCountMax=3 \
    -o ExitOnForwardFailure=yes \
    -R "127.0.0.1:${REMOTE_PORT}:127.0.0.1:${LOCAL_PORT}" \
    "${VPS_USER}@${VPS_HOST}" || true
  echo "[Tunnel] Disconnected, retrying in 3s..."
  sleep 3
done
