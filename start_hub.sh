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

PY="${PYTHON_BIN:-$(command -v python3)}"
if [[ -x "/opt/homebrew/Caskroom/miniforge/base/bin/python3" && -z "${PYTHON_BIN:-}" ]]; then
  PY="/opt/homebrew/Caskroom/miniforge/base/bin/python3"
fi
exec "$PY" "$ROOT/scripts/run_hub.py" "$@"
