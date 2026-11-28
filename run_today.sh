#!/usr/bin/env bash
# 一键本地零云端 Token 执行日常任务（快手 + 雪球五连 + 招行目录巡检）
# 用法:
#   ./run_today.sh                    # 默认 fast_moe (Qwen3.6-35B-A3B, ~3.7s/step)
#   ./run_today.sh --profile light_9b # 轻量低内存模式 (蒸馏 Qwen3.5-9B+LoRA, ~6.5GB)
#   ./run_today.sh --dry-run          # 只看不点
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
export PYTHONPATH="$ROOT/src"
PY="${PYTHON_BIN:-$(command -v python3)}"
if [[ -x "/opt/homebrew/Caskroom/miniforge/base/bin/python3" && -z "${PYTHON_BIN:-}" ]]; then
  PY="/opt/homebrew/Caskroom/miniforge/base/bin/python3"
fi

if [[ "$*" == *"--dry-run"* ]] || [[ "$*" == *"--live"* ]]; then
  exec "$PY" "$ROOT/scripts/run_daily.py" "$@"
else
  exec "$PY" "$ROOT/scripts/run_daily.py" --profile fast_moe --tasks kuaishou,xueqiu_suite,cmb_book --live "$@"
fi
