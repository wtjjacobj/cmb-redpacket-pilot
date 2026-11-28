"""Per-task token consumption aggregation and CLI table formatting for Local Pilot."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

RUN_DIR_RE = re.compile(r"^(\d{8})_(\d{6})_(.+)$")


def display_width(text: str) -> int:
    width = 0
    for ch in text:
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def pad_display(text: str, width: int, align: str = "left") -> str:
    pad = max(0, width - display_width(text))
    if align == "right":
        return (" " * pad) + text
    return text + (" " * pad)


def _fmt_int(value: int, tracked: bool = True) -> str:
    if not tracked:
        return "-"
    return f"{value:,}"


def _fmt_sec(value: float, tracked: bool = True) -> str:
    if not tracked:
        return "-"
    return f"{value:.1f}s"


def summary_to_record(summary: Any) -> dict[str, Any]:
    """Convert a TaskSummary instance to a uniform token-usage record dict."""
    prompt_tokens = int(getattr(summary, "prompt_tokens", 0) or 0)
    generation_tokens = int(getattr(summary, "generation_tokens", 0) or 0)
    return {
        "task_label": getattr(summary, "task_label", "") or getattr(summary, "domain", "unknown"),
        "domain": getattr(summary, "domain", "unknown"),
        "status": getattr(summary, "status", ""),
        "runs": 1,
        "tracked_runs": 1,
        "legacy_runs": 0,
        "has_token_data": True,
        "steps_taken": int(getattr(summary, "steps_taken", 0) or 0),
        "model_calls": int(getattr(summary, "model_calls", 0) or 0),
        "zero_token_hits": int(getattr(summary, "zero_token_hits", 0) or 0),
        "prompt_tokens": prompt_tokens,
        "generation_tokens": generation_tokens,
        "total_tokens": prompt_tokens + generation_tokens,
        "model_elapsed_sec": round(float(getattr(summary, "model_elapsed_sec", 0.0) or 0.0), 3),
        "model_id": getattr(summary, "model_id", "") or "",
        "run_dir": getattr(summary, "run_dir", "") or "",
    }


def load_single_run(run_dir: Path) -> Optional[dict[str, Any]]:
    """Load token & step metrics for one runtime/runs/<run_id>_<domain> directory."""
    if not run_dir.is_dir():
        return None
    m = RUN_DIR_RE.match(run_dir.name)
    date_compact = m.group(1) if m else ""
    time_compact = m.group(2) if m else ""
    dir_domain = m.group(3) if m else run_dir.name
    date_iso = (
        f"{date_compact[:4]}-{date_compact[4:6]}-{date_compact[6:8]}"
        if len(date_compact) == 8
        else ""
    )
    time_hms = (
        f"{time_compact[:2]}:{time_compact[2:4]}:{time_compact[4:6]}"
        if len(time_compact) == 6
        else ""
    )

    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            p_tok = int(data.get("prompt_tokens", 0) or 0)
            g_tok = int(data.get("generation_tokens", 0) or 0)
            t_tok = int(data.get("total_tokens", p_tok + g_tok) or (p_tok + g_tok))
            has_tokens = any(k in data for k in ("prompt_tokens", "generation_tokens", "total_tokens"))
            domain = str(data.get("domain") or dir_domain)
            subtask = data.get("subtask")
            label = str(data.get("task_label") or (f"{domain}:{subtask}" if subtask else domain))
            return {
                "run_id": str(data.get("run_id") or f"{date_compact}_{time_compact}"),
                "date": date_iso,
                "time": time_hms,
                "ts": str(data.get("ts") or f"{date_iso} {time_hms}".strip()),
                "domain": domain,
                "subtask": subtask,
                "task_label": label,
                "model_id": str(data.get("model_id") or ""),
                "status": str(data.get("status") or "unknown"),
                "runs": 1,
                "tracked_runs": 1 if has_tokens else 0,
                "legacy_runs": 0 if has_tokens else 1,
                "has_token_data": has_tokens,
                "steps_taken": int(data.get("steps_taken", 0) or 0),
                "model_calls": int(data.get("model_calls", 0) or 0),
                "zero_token_hits": int(data.get("zero_token_hits", 0) or 0),
                "prompt_tokens": p_tok,
                "generation_tokens": g_tok,
                "total_tokens": t_tok,
                "model_elapsed_sec": round(float(data.get("model_elapsed_sec", 0.0) or 0.0), 3),
                "run_dir": str(run_dir),
            }
        except Exception:
            pass

    trace_path = run_dir / "trace.jsonl"
    if not trace_path.exists():
        return None

    steps = 0
    model_calls = 0
    zero_hits = 0
    p_tok = 0
    g_tok = 0
    model_sec = 0.0
    saw_token_field = False
    domain = dir_domain
    subtask = None
    label = ""
    model_id = ""
    last_action = ""

    for line in trace_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        steps += 1
        src = str(rec.get("source") or "")
        if src.startswith("l0_"):
            zero_hits += 1
        else:
            calls_in_step = int(rec.get("model_calls", 1) or 1)
            model_calls += calls_in_step

        if any(k in rec for k in ("prompt_tokens", "generation_tokens", "total_tokens")):
            saw_token_field = True
            p_tok += int(rec.get("prompt_tokens", 0) or 0)
            g_tok += int(rec.get("generation_tokens", 0) or 0)
        if "model_sec" in rec:
            model_sec += float(rec.get("model_sec", 0.0) or 0.0)
        if rec.get("domain"):
            domain = str(rec["domain"])
        if rec.get("subtask"):
            subtask = str(rec["subtask"])
        if rec.get("task_label"):
            label = str(rec["task_label"])
        if rec.get("model_id"):
            model_id = str(rec["model_id"])
        dec = rec.get("decision") or {}
        if isinstance(dec, dict) and dec.get("action"):
            last_action = str(dec["action"])

    if steps == 0:
        return None

    has_tokens = saw_token_field or (model_calls == 0 and zero_hits > 0)
    if not label:
        label = f"{domain}:{subtask}" if subtask else domain

    status_map = {
        "finish_subtask": "completed",
        "skip_item": "skipped",
        "hard_stop": "hard_stop",
        "escalate_teacher": "stalled",
    }
    status = status_map.get(last_action, "recorded")

    return {
        "run_id": f"{date_compact}_{time_compact}".strip("_") or run_dir.name,
        "date": date_iso,
        "time": time_hms,
        "ts": f"{date_iso} {time_hms}".strip(),
        "domain": domain,
        "subtask": subtask,
        "task_label": label,
        "model_id": model_id,
        "status": status,
        "runs": 1,
        "tracked_runs": 1 if has_tokens else 0,
        "legacy_runs": 0 if has_tokens else 1,
        "has_token_data": has_tokens,
        "steps_taken": steps,
        "model_calls": model_calls,
        "zero_token_hits": zero_hits,
        "prompt_tokens": p_tok,
        "generation_tokens": g_tok,
        "total_tokens": p_tok + g_tok,
        "model_elapsed_sec": round(model_sec, 3),
        "run_dir": str(run_dir),
    }


def load_run_records(
    runs_dir: str | Path = Path(__file__).resolve().parent.parent.parent / "runtime" / "runs",
    date_filter: Optional[str] = None,
    task_filter: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Scan runtime/runs/* and return run records filtered by date (YYYY-MM-DD or YYYYMMDD) and task."""
    base = Path(runs_dir)
    if not base.exists():
        return []

    date_norm = date_filter.replace("-", "").strip() if date_filter else None
    task_norm = task_filter.lower().strip() if task_filter else None

    records: list[dict[str, Any]] = []
    for entry in sorted(base.iterdir()):
        if not entry.is_dir():
            continue
        if date_norm and not entry.name.startswith(date_norm):
            continue
        rec = load_single_run(entry)
        if rec is None:
            continue
        if task_norm:
            haystack = f"{rec.get('task_label', '')} {rec.get('domain', '')} {rec.get('subtask') or ''}".lower()
            if task_norm not in haystack:
                continue
        records.append(rec)
    return records


def aggregate_records(records: Iterable[dict[str, Any]], group_by: str = "task") -> list[dict[str, Any]]:
    """Aggregate run records by task_label ('task') or top-level domain ('domain')."""
    buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "task_label": "",
            "domain": "",
            "runs": 0,
            "tracked_runs": 0,
            "legacy_runs": 0,
            "tracked_model_calls": 0,
            "legacy_model_calls": 0,
            "has_token_data": False,
            "steps_taken": 0,
            "model_calls": 0,
            "zero_token_hits": 0,
            "prompt_tokens": 0,
            "generation_tokens": 0,
            "total_tokens": 0,
            "model_elapsed_sec": 0.0,
        }
    )
    for r in records:
        key = r.get("domain", "unknown") if group_by == "domain" else (r.get("task_label") or r.get("domain") or "unknown")
        b = buckets[key]
        b["task_label"] = key
        b["domain"] = r.get("domain", key)
        has_tok = bool(r.get("has_token_data", True))
        calls_n = int(r.get("model_calls", 0) or 0)
        b["runs"] += int(r.get("runs", 1) or 1)
        b["tracked_runs"] += int(r.get("tracked_runs", 1 if has_tok else 0) or 0)
        b["legacy_runs"] += int(r.get("legacy_runs", 0 if has_tok else 1) or 0)
        if has_tok:
            b["tracked_model_calls"] += calls_n
        else:
            b["legacy_model_calls"] += calls_n
        b["steps_taken"] += int(r.get("steps_taken", 0) or 0)
        b["model_calls"] += calls_n
        b["zero_token_hits"] += int(r.get("zero_token_hits", 0) or 0)
        b["prompt_tokens"] += int(r.get("prompt_tokens", 0) or 0)
        b["generation_tokens"] += int(r.get("generation_tokens", 0) or 0)
        b["total_tokens"] += int(r.get("total_tokens", 0) or 0)
        b["model_elapsed_sec"] = round(b["model_elapsed_sec"] + float(r.get("model_elapsed_sec", 0.0) or 0.0), 3)

    out = list(buckets.values())
    for b in out:
        if b["legacy_model_calls"] > 0 and b["tracked_model_calls"] == 0:
            b["has_token_data"] = False
        else:
            b["has_token_data"] = b["tracked_runs"] > 0
    out.sort(key=lambda x: (-x["total_tokens"], -x["model_calls"], x["task_label"]))
    return out


def format_token_table(
    rows: list[dict[str, Any]],
    mode: str = "summary",
) -> str:
    """Format a CJK-aligned table of per-task or per-run token usage.

    mode:
      - 'live': rows from a single run_daily.py session (shows 状态 column)
      - 'summary': aggregated rows by task/domain (shows 次数 column)
      - 'runs': individual historical runs (shows 时间 & 状态 columns)
    """
    if not rows:
        return "(暂无任务记录)"

    if mode == "runs":
        headers = ["时间", "任务", "状态", "步数", "调用", "零tok", "输入Tokens", "输出Tokens", "合计Tokens", "耗时"]
        aligns = ["left", "left", "left", "right", "right", "right", "right", "right", "right", "right"]
    elif mode == "live":
        headers = ["任务", "状态", "步数", "调用", "零tok", "输入Tokens", "输出Tokens", "合计Tokens", "耗时"]
        aligns = ["left", "left", "right", "right", "right", "right", "right", "right", "right"]
    else:
        headers = ["任务", "次数", "步数", "调用", "零tok", "输入Tokens", "输出Tokens", "合计Tokens", "耗时"]
        aligns = ["left", "right", "right", "right", "right", "right", "right", "right", "right"]

    table_rows: list[list[str]] = []
    tot_runs = 0
    tot_steps = 0
    tot_calls = 0
    tot_zero = 0
    tot_prompt = 0
    tot_gen = 0
    tot_all = 0
    tot_sec = 0.0
    any_tracked = False
    any_legacy = False

    for r in rows:
        tracked = bool(r.get("has_token_data", True))
        legacy_n = int(r.get("legacy_runs", 0 if tracked else 1) or 0)
        if tracked:
            any_tracked = True
        if legacy_n > 0:
            any_legacy = True

        runs_n = int(r.get("runs", 1) or 1)
        steps_n = int(r.get("steps_taken", 0) or 0)
        calls_n = int(r.get("model_calls", 0) or 0)
        zero_n = int(r.get("zero_token_hits", 0) or 0)
        p_n = int(r.get("prompt_tokens", 0) or 0)
        g_n = int(r.get("generation_tokens", 0) or 0)
        t_n = int(r.get("total_tokens", p_n + g_n) or (p_n + g_n))
        sec_n = float(r.get("model_elapsed_sec", 0.0) or 0.0)

        tot_runs += runs_n
        tot_steps += steps_n
        tot_calls += calls_n
        tot_zero += zero_n
        tot_prompt += p_n
        tot_gen += g_n
        tot_all += t_n
        tot_sec += sec_n

        label = str(r.get("task_label") or r.get("domain") or "unknown")
        if mode == "summary" and tracked and legacy_n > 0:
            label = f"{label}*"
        elif not tracked:
            label = f"{label} (旧)"

        if mode == "runs":
            ts_str = str(r.get("ts") or "")
            row_cells = [
                ts_str,
                label,
                str(r.get("status") or ""),
                str(steps_n),
                str(calls_n),
                str(zero_n),
                _fmt_int(p_n, tracked),
                _fmt_int(g_n, tracked),
                _fmt_int(t_n, tracked),
                _fmt_sec(sec_n, tracked and sec_n > 0 or (tracked and calls_n == 0)),
            ]
        elif mode == "live":
            row_cells = [
                label,
                str(r.get("status") or ""),
                str(steps_n),
                str(calls_n),
                str(zero_n),
                _fmt_int(p_n, tracked),
                _fmt_int(g_n, tracked),
                _fmt_int(t_n, tracked),
                _fmt_sec(sec_n, tracked),
            ]
        else:
            row_cells = [
                label,
                str(runs_n),
                str(steps_n),
                str(calls_n),
                str(zero_n),
                _fmt_int(p_n, tracked),
                _fmt_int(g_n, tracked),
                _fmt_int(t_n, tracked),
                _fmt_sec(sec_n, tracked),
            ]
        table_rows.append(row_cells)

    if mode == "runs":
        total_row = [
            "合计",
            f"{len(rows)}次运行",
            "",
            str(tot_steps),
            str(tot_calls),
            str(tot_zero),
            _fmt_int(tot_prompt, any_tracked),
            _fmt_int(tot_gen, any_tracked),
            _fmt_int(tot_all, any_tracked),
            _fmt_sec(tot_sec, any_tracked),
        ]
    elif mode == "live":
        total_row = [
            "合计",
            f"{len(rows)}项",
            str(tot_steps),
            str(tot_calls),
            str(tot_zero),
            _fmt_int(tot_prompt, any_tracked),
            _fmt_int(tot_gen, any_tracked),
            _fmt_int(tot_all, any_tracked),
            _fmt_sec(tot_sec, any_tracked),
        ]
    else:
        total_row = [
            "合计",
            str(tot_runs),
            str(tot_steps),
            str(tot_calls),
            str(tot_zero),
            _fmt_int(tot_prompt, any_tracked),
            _fmt_int(tot_gen, any_tracked),
            _fmt_int(tot_all, any_tracked),
            _fmt_sec(tot_sec, any_tracked),
        ]

    all_rows = [headers, *table_rows, total_row]
    col_widths = [max(display_width(row[i]) for row in all_rows) for i in range(len(headers))]

    def render(cells: list[str]) -> str:
        return "  ".join(pad_display(cells[i], col_widths[i], aligns[i]) for i in range(len(cells)))

    sep = "-" * (sum(col_widths) + 2 * (len(col_widths) - 1))
    lines = [render(headers), sep]
    lines.extend(render(r) for r in table_rows)
    lines.append(sep)
    lines.append(render(total_row))
    if any_legacy:
        lines.append("注：标有 (旧) 或 * 的记录包含本次升级前产生的历史日志（当时未落盘精确 token 数，仅统计步数与调用次数）。")
    return "\n".join(lines)
