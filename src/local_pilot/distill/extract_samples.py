"""Step 1 of Distillation: Extract REAL, deduplicated phone screenshots across
Kuaishou, Xueqiu, and CMB Redpacket, run L0 ocrmac + L1 SoM annotation, and
auto-classify domains into a clean sample manifest.

Sources (read-only):
  1. Embedded screenshots in local session archives (optional, via $SESSION_LOG_DIR)
     (contains Kuaishou, Xueqiu, and recent CMB phone screens; raw images + filename hints only).
  2. Persistent CMB screenshots in ~/.local/share/cmb-redpacket/runtime/ai_supervision
     (stratified across dates/runs for layout & edge-case diversity).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

from PIL import Image

from ..perception import compute_dhash, hamming_distance_hex, perceive_screenshot
from ..safety import SafetyGate

GROK_CMB_SESSIONS_DIR = Path(
    os.environ.get("SESSION_LOG_DIR", os.path.expanduser("~/.local/share/local-pilot/sessions"))
)
CMB_AI_SUPERVISION_DIR = Path(os.path.expanduser("~/.local/share/cmb-redpacket/runtime/ai_supervision"))

_DATA_URI_RE = re.compile(r"^data:image/(?:png|jpeg|jpg|webp);base64,(.+)$", flags=re.DOTALL)


def _decode_b64_image(url: str) -> bytes | None:
    if not isinstance(url, str) or len(url) < 200:
        return None
    m = _DATA_URI_RE.match(url.strip())
    b64 = m.group(1) if m else url.strip()
    if not (b64.startswith("iVBOR") or b64.startswith("/9j/") or b64.startswith("UklGR")):
        return None
    try:
        return base64.b64decode(b64)
    except Exception:
        return None


def _iter_embedded_images_from_obj(obj: Any, hint: str = "") -> Iterator[tuple[bytes, str]]:
    """Recursively yield (image_bytes, filename_hint) from Grok session JSON objects."""
    if isinstance(obj, dict):
        cur_hint = hint
        content = obj.get("content")
        if isinstance(content, str) and ("Read image file:" in content or "/tmp/" in content):
            cur_hint = content[:160]
        # Direct image dict {"type": "image", "url": "data:image/..."}
        url = obj.get("url")
        if isinstance(url, str) and len(url) > 500:
            raw = _decode_b64_image(url)
            if raw:
                yield raw, cur_hint
        img_url = obj.get("image_url")
        if isinstance(img_url, dict) and isinstance(img_url.get("url"), str):
            raw = _decode_b64_image(img_url["url"])
            if raw:
                yield raw, cur_hint
        for v in obj.values():
            if isinstance(v, (dict, list)):
                yield from _iter_embedded_images_from_obj(v, cur_hint)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                yield from _iter_embedded_images_from_obj(item, hint)


_EXCLUDE_APP_KEYWORDS = (
    "蚂蚁森林",
    "芝麻信用",
    "生活缴费",
    "手机营业厅",
    "WLAN热点",
    "个人热点",
    "无线调试",
    "开发者选项",
    "稳健增值交流群",
    "V19-优质活动",
    "文件传输助手",
)


def _classify_domain(ocr_text: str, hint: str, source: str) -> tuple[str, str]:
    """Classify (domain, subtask) using OCR content and filename hint."""
    t = (ocr_text or "").strip()
    h = (hint or "").lower()

    if len(t) < 12:
        return "other", "blank"
    if any(k in t for k in _EXCLUDE_APP_KEYWORDS) or "/ali-" in h:
        return "other", "excluded_app"

    # Kuaishou signals (must contain real Kuaishou / task-center / ad signals, never rely on hint alone)
    if any(k in t for k in ("快手", "饭补", "看视频赚金币", "金币收益", "瓜分百亿", "任务中心", "去打卡", "今日打卡", "天天领现金", "领福利", "限时大红包")) and (
        "雪球" not in t and "招商银行" not in t and "招行" not in t
    ):
        return "kuaishou", "daily_checkin"

    # Xueqiu signals
    if any(k in t for k in ("闯关", "划划看", "刮刮乐", "猜涨跌", "开锦囊", "雪球", "添财奖", "指数猜涨跌", "球友福利", "答题闯关赛", "财富刮刮乐")):
        if "划划看" in t or "误区" in t or "事实" in t or "hh" in h:
            return "xueqiu", "huahuakan"
        if "刮刮乐" in t or "添财奖" in t or "刮开" in t or "gg" in h:
            return "xueqiu", "guaguale"
        if "猜涨跌" in t or "看涨" in t or "看跌" in t:
            return "xueqiu", "guess_direction"
        if "开锦囊" in t or "锦囊" in t or "球友福利" in t:
            return "xueqiu", "kaijinnang"
        if "闯关" in t or "答题闯关" in t:
            return "xueqiu", "chuangguan"
        return "xueqiu", "general"

    # CMB signals
    if source == "cmb_ai_supervision" or any(
        k in t
        for k in (
            "招商银行",
            "招行",
            "加自选",
            "取消自选",
            "奖品已抢光",
            "活动规则",
            "登录后参与",
            "现金红包",
            "立即抽奖",
            "去抽奖",
            "一网通",
            "放弃膨胀",
            "我要膨胀红包",
            "完成任务抽红包",
            "完成任务，参与抽奖",
            "中奖啦",
        )
    ):
        return "cmb", "redpacket_claim"

    return "other", "general"


def _default_goal(domain: str, subtask: str) -> str:
    if domain == "kuaishou":
        return "完成快手每日签到与打卡 1/1，关闭饭补等广告弹窗，不点广告正文。"
    if domain == "xueqiu":
        names = {
            "chuangguan": "完成雪球每日闯关答题并记录选项答案，不点炫耀分享关注。",
            "huahuakan": "完成雪球划划看 6 题事实/误区判断并记录答案，不点错按钮。",
            "guaguale": "完成雪球刮刮乐 3 题并刮开领奖，记录答案与中奖金额，不点炫耀关注。",
            "guess_direction": "完成雪球猜涨跌（若已竞猜或过14:30则停止，绝不点分享重猜）。",
            "kaijinnang": "检查雪球开锦囊是否有今日新帖，无新帖直接跳过。",
        }
        return names.get(subtask, "完成雪球每日互动任务并记录答案，严禁点击炫耀/分享/加关注/报名。")
    if domain == "cmb":
        return "巡检招行红包活动页：已抢光/已参与直接跳过，遇登录/密码/购买/额度硬停机，仅执行低风险任务或领基础红包。"
    return "判断当前手机页面状态并采取安全动作。"


def extract_samples(
    out_dir: str | Path = Path(__file__).resolve().parent.parent.parent.parent / "data/samples",
    max_per_domain: dict[str, int] | None = None,
    include_compaction: bool = True,
    cmb_supervision_quota: int = 120,
    phash_dedup_threshold: int = 3,
) -> dict[str, Any]:
    out = Path(out_dir)
    raw_dir = out / "raw"
    som_dir = out / "som"
    raw_dir.mkdir(parents=True, exist_ok=True)
    som_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.jsonl"

    caps = max_per_domain or {"kuaishou": 120, "xueqiu": 180, "cmb": 180}
    safety = SafetyGate()

    seen_sha: set[str] = set()
    seen_phashes: list[str] = []
    counts: Counter[str] = Counter()
    subtask_counts: Counter[str] = Counter()
    records: list[dict[str, Any]] = []

    def try_ingest_bytes(img_bytes: bytes, hint: str, source: str) -> bool:
        sha = hashlib.sha256(img_bytes).hexdigest()[:16]
        if sha in seen_sha:
            return False
        seen_sha.add(sha)

        try:
            im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception:
            return False
        w, h = im.size
        # Keep portrait mobile screenshots only (skip desktop screenshots or tiny crops)
        if w < 360 or h < 640 or h <= w:
            return False

        ph = compute_dhash(im)
        if any(hamming_distance_hex(ph, old) <= phash_dedup_threshold for old in seen_phashes):
            return False

        raw_path = raw_dir / f"{sha}.png"
        som_path = som_dir / f"{sha}_som.jpg"
        im.save(raw_path, format="PNG")

        frame = perceive_screenshot(raw_path, som_path, max_width=720)
        domain, subtask = _classify_domain(frame.full_ocr_text, hint, source)
        if domain not in caps or counts[domain] >= caps[domain]:
            raw_path.unlink(missing_ok=True)
            som_path.unlink(missing_ok=True)
            return False

        pre = safety.pre_screen_check(frame, domain=domain, subtask=subtask)
        seen_phashes.append(ph)
        counts[domain] += 1
        subtask_counts[f"{domain}:{subtask}"] += 1

        rec = {
            "sample_id": sha,
            "domain": domain,
            "subtask": subtask,
            "goal": _default_goal(domain, subtask),
            "source": source,
            "hint": hint[:120],
            "raw_image": str(raw_path),
            "som_image": str(som_path),
            "width": frame.width,
            "height": frame.height,
            "phash": frame.phash,
            "ocr_elapsed_ms": frame.ocr_elapsed_ms,
            "element_count": len(frame.elements),
            "element_table": frame.format_element_table(),
            "full_ocr_text": frame.full_ocr_text[:2000],
            "elements": [
                {
                    "id": el.id,
                    "text": el.text,
                    "bbox_px": list(el.bbox_px),
                    "center_norm": list(el.center_norm),
                    "is_grayed_out": el.is_grayed_out,
                }
                for el in frame.elements
            ],
            "l0_verdict": pre.verdict,
            "l0_reasons": pre.reasons,
            "l0_override": pre.override_decision.to_dict() if pre.override_decision else None,
        }
        records.append(rec)
        return True

    # Source 1: Recent Grok AFK Pilot/招行 sessions (covers Kuaishou + Xueqiu + recent CMB)
    if GROK_CMB_SESSIONS_DIR.exists():
        sess_dirs = sorted(
            [p for p in GROK_CMB_SESSIONS_DIR.iterdir() if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        print(f"[extract] Scanning {len(sess_dirs)} recent Grok 招行 sessions...", flush=True)
        for sdir in sess_dirs:
            if all(counts[d] >= caps[d] for d in caps):
                break
            ch = sdir / "chat_history.jsonl"
            if ch.exists():
                with open(ch, encoding="utf-8", errors="ignore") as fh:
                    for line in fh:
                        if "iVBOR" not in line and "/9j/" not in line and "data:image" not in line:
                            continue
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        for img_bytes, hint in _iter_embedded_images_from_obj(obj):
                            try_ingest_bytes(img_bytes, hint, source=f"grok_session:{sdir.name[:8]}")

            if include_compaction:
                cr_dir = sdir / "compaction_requests"
                if cr_dir.is_dir():
                    cr_files = sorted(cr_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
                    for crf in cr_files:
                        if all(counts[d] >= caps[d] for d in caps):
                            break
                        if crf.stat().st_size < 100_000:
                            continue
                        try:
                            obj = json.loads(crf.read_text(encoding="utf-8", errors="ignore"))
                        except Exception:
                            continue
                        for img_bytes, hint in _iter_embedded_images_from_obj(obj):
                            try_ingest_bytes(img_bytes, hint, source=f"grok_compaction:{sdir.name[:8]}")

    print(f"[extract] After Grok sessions: {dict(counts)} | subtasks={dict(subtask_counts)}", flush=True)

    # Source 2: Stratified CMB screenshots from ~/.local/share/cmb-redpacket/runtime/ai_supervision
    if CMB_AI_SUPERVISION_DIR.exists() and counts["cmb"] < caps["cmb"]:
        run_dirs = sorted(
            [p for p in CMB_AI_SUPERVISION_DIR.iterdir() if p.is_dir() and p.name[:2] == "20"],
            reverse=True,
        )
        # Evenly stride across runs so we sample diverse days/activities
        needed = min(cmb_supervision_quota, caps["cmb"] - counts["cmb"])
        stride = max(1, len(run_dirs) // max(1, needed * 2))
        sampled_runs = run_dirs[::stride]
        print(f"[extract] Sampling CMB ai_supervision across {len(sampled_runs)} runs (need {needed})...", flush=True)
        for rdir in sampled_runs:
            if counts["cmb"] >= caps["cmb"]:
                break
            imgs = sorted(list(rdir.glob("*.png")) + list(rdir.glob("*.jpg")))
            for img_p in imgs[:2]:
                if counts["cmb"] >= caps["cmb"]:
                    break
                try:
                    try_ingest_bytes(img_p.read_bytes(), hint=f"{rdir.name}/{img_p.name}", source="cmb_ai_supervision")
                except Exception:
                    continue

    with open(manifest_path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "total_samples": len(records),
        "domain_counts": dict(counts),
        "subtask_counts": dict(subtask_counts),
        "l0_verdicts": dict(Counter(r["l0_verdict"] for r in records)),
        "manifest_path": str(manifest_path),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[extract] Finished:", json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract real multi-domain phone samples for distillation.")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent.parent.parent / "data/samples"))
    parser.add_argument("--max-kuaishou", type=int, default=80)
    parser.add_argument("--max-xueqiu", type=int, default=140)
    parser.add_argument("--max-cmb", type=int, default=140)
    parser.add_argument("--no-compaction", action="store_true")
    args = parser.parse_args()

    extract_samples(
        out_dir=args.out_dir,
        max_per_domain={"kuaishou": args.max_kuaishou, "xueqiu": args.max_xueqiu, "cmb": args.max_cmb},
        include_compaction=not args.no_compaction,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
