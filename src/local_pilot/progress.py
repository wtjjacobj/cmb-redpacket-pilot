"""Harness-compatible 3-line progress.md writer, state store, and deduplicated redpacket ledger."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any


_ROOT = Path(__file__).resolve().parent.parent.parent


class ProgressTracker:
    def __init__(
        self,
        runtime_dir: str | Path = _ROOT / "runtime",
        progress_md_path: str | Path = _ROOT / "runtime" / "progress.md",
    ):
        self.runtime_dir = Path(runtime_dir)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.progress_md_path = Path(progress_md_path)
        self.state_path = self.runtime_dir / "state.json"
        self.ledger_path = self.runtime_dir / "ledger.json"

    def load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"runs": [], "quiz_answers": {}, "completed_today": {}}

    def save_state(self, state: dict[str, Any]) -> None:
        self.state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def append_ledger(self, activity_key: str, amount: float, note: str = "") -> tuple[bool, float]:
        """Append a newly verified cash reward once per day+activity_key. Returns (appended, total)."""
        today = datetime.date.today().isoformat()
        data = {"total": 0.0, "entries": []}
        if self.ledger_path.exists():
            try:
                data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        dedup_id = f"{today}:{activity_key}"
        if any(e.get("id") == dedup_id for e in data.get("entries", [])):
            return False, round(float(data.get("total", 0.0)), 2)

        data.setdefault("entries", []).append(
            {
                "id": dedup_id,
                "date": today,
                "activity": activity_key,
                "amount": round(float(amount), 2),
                "note": note,
                "ts": datetime.datetime.now().isoformat(timespec="seconds"),
            }
        )
        data["total"] = round(sum(float(e.get("amount", 0.0)) for e in data["entries"]), 2)
        self.ledger_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return True, data["total"]

    def prepend_progress_entry(self, done: str, next_step: str, blocked: str) -> None:
        """Prepend a harness.md-compatible 3-line block (已经完成的 / 下一步 / 卡在哪)."""
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        block = (
            f"今天（{now_str}）：\n"
            f"已经完成的：{done}\n"
            f"下一步：{next_step}\n"
            f"卡在哪：{blocked}\n\n"
        )
        existing = self.progress_md_path.read_text(encoding="utf-8") if self.progress_md_path.exists() else ""
        self.progress_md_path.parent.mkdir(parents=True, exist_ok=True)
        self.progress_md_path.write_text(block + existing, encoding="utf-8")


def format_xueqiu_group_message(answers_by_activity: dict[str, list[str]]) -> str:
    """Format Xueqiu daily quiz summary strictly as '活动名称：答案' without explanation."""
    lines = []
    for activity, ans in answers_by_activity.items():
        if not ans:
            continue
        joined = "、".join(ans)
        lines.append(f"{activity}：{joined}")
    return "\n".join(lines)
