#!/opt/homebrew/Caskroom/miniforge/base/bin/python3
"""CLI to inspect per-task local model token consumption from runtime/runs/.

Examples:
  # View today's token consumption aggregated by task:
  python3 scripts/token_stats.py

  # View all historical dates aggregated by top-level domain (kuaishou / xueqiu / cmb):
  python3 scripts/token_stats.py --all --group-by domain

  # View every individual run for a specific date:
  python3 scripts/token_stats.py --date 2026-11-27 --by-run

  # Filter to xueqiu tasks and output JSON:
  python3 scripts/token_stats.py --all --task xueqiu --json
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from local_pilot.token_stats import aggregate_records, format_token_table, load_run_records


def main() -> int:
    parser = argparse.ArgumentParser(description="查看 Local Pilot 各任务的 Token 消耗统计")
    parser.add_argument(
        "--date",
        default=None,
        help="筛选日期（YYYY-MM-DD 或 YYYYMMDD），默认今天；传 --all 查看全部日期",
    )
    parser.add_argument("--all", action="store_true", help="统计全部历史日期")
    parser.add_argument("--by-run", action="store_true", help="按单次运行明细展示（默认按任务汇总）")
    parser.add_argument(
        "--group-by",
        choices=("task", "domain"),
        default="task",
        help="汇总维度：task=具体子任务(如 xueqiu:闯关)，domain=大类(kuaishou/xueqiu/cmb)",
    )
    parser.add_argument("--task", default=None, help="按任务或域名关键字过滤（如 xueqiu、cmb、kuaishou）")
    parser.add_argument(
        "--runs-dir",
        default=str(ROOT / "runtime" / "runs"),
        help="运行日志目录（默认 runtime/runs）",
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args()

    date_filter = None if args.all else (args.date or datetime.date.today().isoformat())
    records = load_run_records(runs_dir=args.runs_dir, date_filter=date_filter, task_filter=args.task)

    if args.by_run:
        rows = records
        mode = "runs"
    else:
        rows = aggregate_records(records, group_by=args.group_by)
        mode = "summary"

    if args.json:
        payload = {
            "scope": "all" if args.all else date_filter,
            "mode": mode,
            "group_by": None if args.by_run else args.group_by,
            "task_filter": args.task,
            "totals": {
                "runs": sum(int(r.get("runs", 1) or 1) for r in rows),
                "steps_taken": sum(int(r.get("steps_taken", 0) or 0) for r in rows),
                "model_calls": sum(int(r.get("model_calls", 0) or 0) for r in rows),
                "zero_token_hits": sum(int(r.get("zero_token_hits", 0) or 0) for r in rows),
                "prompt_tokens": sum(int(r.get("prompt_tokens", 0) or 0) for r in rows),
                "generation_tokens": sum(int(r.get("generation_tokens", 0) or 0) for r in rows),
                "total_tokens": sum(int(r.get("total_tokens", 0) or 0) for r in rows),
                "model_elapsed_sec": round(sum(float(r.get("model_elapsed_sec", 0.0) or 0.0) for r in rows), 3),
            },
            "rows": rows,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    scope_label = "全部日期" if args.all else str(date_filter)
    view_label = "单次运行明细" if args.by_run else ("按大类汇总" if args.group_by == "domain" else "按任务汇总")
    filter_label = f" | 过滤={args.task}" if args.task else ""
    print(f"=== Local Pilot Token 消耗统计（{scope_label} | {view_label}{filter_label}）===")
    print(format_token_table(rows, mode=mode))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
