"""HTTP Decision, Multi-Device Isolation & Global Link Hub Server (Mac / Future VPS).

Features:
  - Global active link feed (runtime/active_feed.json): update the 4-char 3.ke33.cn code or
    paste extra cmbt.cn links once on the web console/API, and ALL connected phones receive
    the newest full unexpired activity list automatically (code='auto').
  - Full concurrent resolution of all unexpired tokens (no 40-item truncation!).
  - Strict per-device isolation (device_id): each phone tracks its own settled activities
    and cash ledger under runtime/devices/<device_id>/ so phone A never blocks phone B.
  - Reuses the battle-tested CMB L0 engine, SafetyGate, and lazy local MLX / OpenAI VLM.
"""

from __future__ import annotations

import base64
import concurrent.futures
import datetime
import html
import io
import json
import os
import re
import socket
import subprocess
import threading
import time
import xml.sax.saxutils as saxutils
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, urljoin, urlparse

import requests
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image, ImageStat
from pydantic import BaseModel, Field

from .llm_client import LocalMLXClient, LocalOpenAIClient, MiniMaxCodingPlanVLMClient
from .perception import hamming_distance_hex, perceive_screenshot
from .progress import ProgressTracker
from .runner import _cmb_has_pending_task, detect_cmb_l0_decision
from .safety import SafetyGate
from .schemas import StepDecision

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CMB_GOAL = (
    "安全完成招行红包活动：只做低风险关注/加自选/访问/指定评论/分享任务，完成后返回活动页点击抽奖领现金红包；"
    "严禁点击顶栏时钟「添加」；膨胀选放弃膨胀；登录/密码/支付/额度页立即 hard_stop；"
    "仅在确实已抢光/已参与/已结束时 skip_item，请先完成下方任务且未见活动规则时必须上滑。"
)
ANDROID_CHINESE_COMMENTS = (
    "已关注该基金并认真阅读了产品介绍，结合当前市场轮动节奏，坚持理性看待短期波动，通过多元资产配置和长期分批定投来平滑风险，持续跟踪基本面变化与业绩表现，期待后续稳健表现！",
    "一直在关注这个方向的中长期配置价值，平时更注重分散持仓和严格控制回撤，遇到市场回调时保持耐心分批观察，不盲目追涨杀跌，持续学习理财知识，期待后续行情逐步回暖带来好体验！",
    "认真看了这只产品的运作思路和配置方向，觉得在当下震荡环境中做好股债平衡与长期规划非常重要，平时坚持用闲钱理性参与、定期复盘持仓结构，持续关注后续市场表现和投研动态！",
    "最近一直在跟踪相关板块的估值变化和行业景气度，个人比较认同长期持有和分批定投的思路，减少频繁操作带来的情绪干扰，做好风险控制与资产搭配，期待接下来市场稳步向好发展！",
    "已关注并加入自选方便后续跟踪，面对市场起伏还是要把心态放稳，结合自身风险承受能力合理规划资金比例，多看基本面数据和长期趋势，保持耐心慢慢积累，祝大家投资路上都顺顺利利！",
)
ANDROID_CHINESE_COMMENT = ANDROID_CHINESE_COMMENTS[0]


def get_lan_ip() -> str:
    for iface in ("en0", "en1"):
        try:
            out = subprocess.run(["ipconfig", "getifaddr", iface], capture_output=True, text=True, timeout=2.0)
            ip = out.stdout.strip()
            if ip and not ip.startswith("198.18.") and not ip.startswith("127."):
                return ip
        except Exception:
            pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("198.18."):
            return ip
    except Exception:
        pass
    return "127.0.0.1"


def sanitize_device_id(device_id: Optional[str]) -> str:
    raw = (device_id or "default").strip()
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._-")
    return (safe or "default")[:64]


def extract_ke33_code(raw_input: str) -> str:
    s = (raw_input or "").strip()
    m = re.search(r"ke33\.cn/([A-Za-z0-9]{2,16})", s)
    if m:
        return m.group(1)
    m2 = re.search(r"code=([A-Za-z0-9]{2,16})", s)
    if m2:
        return m2.group(1)
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", s)
    return cleaned or "SsqN"


def _resolve_single_link(url: str, import_date: str = "") -> Optional[dict[str, str]]:
    cur = (url or "").strip()
    if not cur:
        return None
    aid = None
    final_url = cur
    if "cmbt.cn" in cur:
        aid = (parse_qs(urlparse(cur).query).get("activityId") or [None])[0]
    elif "ke33.cn" in cur or cur.startswith("http"):
        for _ in range(5):
            try:
                resp = requests.get(cur, timeout=10, allow_redirects=False)
            except Exception:
                break
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location", "")
                if not loc:
                    break
                cur = urljoin(cur, loc)
                if "cmbt.cn" in cur:
                    aid = (parse_qs(urlparse(cur).query).get("activityId") or [None])[0]
                    final_url = cur
                    break
            else:
                break
    if not aid:
        return None
    return {
        "activity_id": aid,
        "url": final_url,
        "import_date": import_date or datetime.date.today().isoformat(),
    }


def load_active_feed(runtime_dir: Path) -> dict[str, Any]:
    feed_path = runtime_dir / "active_feed.json"
    default_feed = {
        "active_code": "SsqN",
        "extra_urls": [],
        "updated_at": "",
        "note": "",
    }
    if feed_path.exists():
        try:
            data = json.loads(feed_path.read_text(encoding="utf-8"))
            default_feed.update(data)
        except Exception:
            pass
    return default_feed


def save_active_feed(runtime_dir: Path, feed: dict[str, Any]) -> dict[str, Any]:
    feed_path = runtime_dir / "active_feed.json"
    feed["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    feed_path.parent.mkdir(parents=True, exist_ok=True)
    feed_path.write_text(json.dumps(feed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return feed


def _device_settled_path(runtime_dir: Path, device_id: str, cmb_code: str) -> Path:
    dev = sanitize_device_id(device_id)
    if dev == "default":
        return runtime_dir / f"cmb_{cmb_code}_settled.json"
    p = runtime_dir / "devices" / dev / f"cmb_{cmb_code}_settled.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _device_ledger_dir(runtime_dir: Path, device_id: str) -> Path:
    dev = sanitize_device_id(device_id)
    if dev == "default":
        return runtime_dir
    d = runtime_dir / "devices" / dev
    d.mkdir(parents=True, exist_ok=True)
    return d


def sync_cmb_directory(
    cmb_code: str,
    runtime_dir: Path,
    device_id: str = "default",
    limit: int = 300,
    force_refresh: bool = False,
    extra_urls: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Load or concurrently resolve ALL unexpired CMB activity links and filter by per-device settled."""
    q_path = runtime_dir / f"cmb_{cmb_code}_queue.json"
    done_path = _device_settled_path(runtime_dir, device_id, cmb_code)
    settled: dict[str, Any] = {}
    if done_path.exists():
        try:
            settled = json.loads(done_path.read_text(encoding="utf-8"))
        except Exception:
            settled = {}

    items: list[dict[str, Any]] = []
    if q_path.exists() and not force_refresh:
        try:
            data = json.loads(q_path.read_text(encoding="utf-8"))
            items = data.get("items", [])
        except Exception:
            items = []

    refreshed = False
    if force_refresh or not items:
        try:
            today_str = datetime.date.today().isoformat()
            candidates: list[tuple[str, str]] = []

            # 1. Extra manually pasted URLs first (highest priority!)
            for raw_u in extra_urls or []:
                u = (raw_u or "").strip()
                if u.startswith("http"):
                    candidates.append((u, today_str))

            # 2. All unexpired tokens from 3.ke33.cn directory
            if cmb_code and cmb_code.lower() != "manual":
                r = requests.get(
                    f"https://3.ke33.cn/api.php?action=config&code={cmb_code}",
                    timeout=15,
                )
                r.raise_for_status()
                payload = r.json()
                tokens = payload.get("tokens") or []
                tokens.sort(
                    key=lambda t: str(t.get("importDate") or t.get("createdAt") or "")[:10],
                    reverse=True,
                )
                for t in tokens:
                    exp = str(t.get("expiresAt") or "")[:10]
                    if exp and exp < today_str:
                        continue
                    url = str(t.get("url") or "").strip()
                    if url:
                        imp = str(t.get("importDate") or t.get("createdAt") or "")[:10]
                        candidates.append((url, imp))

            # Reuse already-resolved cache if same short URL was seen before
            fresh_items: list[dict[str, Any]] = []
            seen: set[str] = set()
            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
                resolved_list = list(pool.map(lambda c: _resolve_single_link(c[0], c[1]), candidates))
            for rec in resolved_list:
                if rec and rec["activity_id"] not in seen:
                    seen.add(rec["activity_id"])
                    fresh_items.append(rec)

            if fresh_items:
                items = fresh_items
                q_path.parent.mkdir(parents=True, exist_ok=True)
                q_path.write_text(
                    json.dumps(
                        {
                            "code": cmb_code,
                            "synced_at": datetime.datetime.now().isoformat(timespec="seconds"),
                            "total": len(items),
                            "items": items,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                refreshed = True
        except Exception as exc:
            if not items:
                raise RuntimeError(f"同步招行目录 {cmb_code} 失败: {exc}") from exc

    pending = [x for x in items if x.get("activity_id") not in settled]
    return {
        "code": cmb_code,
        "device_id": sanitize_device_id(device_id),
        "refreshed": refreshed,
        "total_count": len(items),
        "settled_count": len(settled),
        "remaining_count": len(pending),
        "items": pending[:limit],
    }


def _ui_nodes_to_xml(
    ui_nodes: list[dict[str, Any]],
    screen_w: int,
    screen_h: int,
    img_w: int,
    img_h: int,
) -> str:
    if not ui_nodes:
        return ""
    sx = float(img_w) / float(max(1, screen_w))
    sy = float(img_h) / float(max(1, screen_h))
    parts = ['<hierarchy rotation="0">']
    for n in ui_nodes[:220]:
        b = n.get("bounds") or []
        if len(b) != 4:
            continue
        x1 = max(0, int(round(b[0] * sx)))
        y1 = max(0, int(round(b[1] * sy)))
        x2 = min(img_w, int(round(b[2] * sx)))
        y2 = min(img_h, int(round(b[3] * sy)))
        if x2 <= x1 or y2 <= y1:
            continue
        text = saxutils.escape(str(n.get("text") or ""), {'"': "&quot;"})
        desc = saxutils.escape(str(n.get("desc") or ""), {'"': "&quot;"})
        rid = saxutils.escape(str(n.get("resource_id") or ""), {'"': "&quot;"})
        clickable = "true" if n.get("clickable") else "false"
        parts.append(
            f'<node text="{text}" content-desc="{desc}" resource-id="{rid}" '
            f'clickable="{clickable}" bounds="[{x1},{y1}][{x2},{y2}]" />'
        )
    parts.append("</hierarchy>")
    return "\n".join(parts)


def _is_black_secure_frame(img: Image.Image) -> bool:
    gray = img.convert("L").resize((64, 64))
    stat = ImageStat.Stat(gray)
    return stat.mean[0] < 4.0 and stat.stddev[0] < 2.5


@dataclass
class SessionState:
    session_id: str
    activity_id: str
    device_id: str = "default"
    cmb_state: dict[str, Any] = field(
        default_factory=lambda: {
            "cmb_share_opened": False,
            "cmb_share_clicked_homepage": False,
            "cmb_comment_typed": False,
            "cmb_comment_sync_unchecked": False,
            "cmb_comment_published": False,
            "cmb_scroll_top_tries": 0,
            "cmb_video_waited": False,
            "cmb_video_shared": False,
            "cmb_accordion_expanded": False,
            "cmb_fund_watchlist_tapped": False,
            "cmb_loading_waits": 0,
            "cmb_egg_tapped": False,
        }
    )
    recent_steps: list[str] = field(default_factory=list)
    recent_phashes: list[str] = field(default_factory=list)
    last_phash: str = ""
    stall_count: int = 0
    prompt_tokens: int = 0
    generation_tokens: int = 0
    model_calls: int = 0
    zero_token_hits: int = 0
    updated_at: float = field(default_factory=time.time)


class UiNodeIn(BaseModel):
    text: str = ""
    desc: str = ""
    resource_id: str = ""
    bounds: list[int] = Field(default_factory=list)
    clickable: bool = False


class DecideRequest(BaseModel):
    session_id: str
    device_id: str = "default"
    device_name: str = ""
    activity_id: str = ""
    step_idx: int = 1
    screen_width: int = 1080
    screen_height: int = 2400
    activity_name: str = ""
    image_b64: str = ""
    secure_window: bool = False
    ui_nodes: list[UiNodeIn] = Field(default_factory=list)
    goal: str = DEFAULT_CMB_GOAL


class ReportRequest(BaseModel):
    device_id: str = "default"
    device_name: str = ""
    cmb_code: str = "auto"
    activity_id: str
    status: str  # completed | skipped | risk_skipped | stalled | max_steps | hard_stop
    claimed_amount: float = 0.0
    steps: int = 0
    blocked_reason: str = ""
    note: str = ""


class ProbeRequest(BaseModel):
    device_id: str = "default"
    device_name: str = ""
    screen_width: int = 1080
    screen_height: int = 2400
    activity_name: str = ""
    image_b64: str = ""
    secure_window: bool = False
    ui_nodes: list[UiNodeIn] = Field(default_factory=list)


class UpdateFeedRequest(BaseModel):
    code: str = "SsqN"
    extra_urls: list[str] = Field(default_factory=list)
    extra_urls_text: str = ""
    note: str = ""
    sync_now: bool = True


class HubEngine:
    """Thread-safe coordinator supporting multi-phone isolation, global feed sync, and local VLM."""

    def __init__(
        self,
        profile: str = "fast_moe",
        runtime_dir: Path = ROOT / "runtime",
        apk_path: Path = ROOT / "runtime" / "dist" / "cmb-pilot-debug.apk",
        client_factory: Optional[Callable[[], Any]] = None,
        api_token: Optional[str] = None,
    ):
        self.profile = profile
        self.runtime_dir = Path(runtime_dir)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.apk_path = Path(apk_path)
        self.api_token = api_token or os.environ.get("PILOT_HUB_TOKEN") or ""
        self.safety = SafetyGate()
        self._client_factory = client_factory
        self._student_client: Any = None
        self._lock = threading.Lock()
        self._sessions: dict[str, SessionState] = {}

    def _resolve_code(self, code: Optional[str]) -> str:
        c = (code or "").strip()
        if not c or c.lower() == "auto":
            return load_active_feed(self.runtime_dir).get("active_code") or "SsqN"
        return extract_ke33_code(c)

    def _touch_device_meta(self, device_id: str, device_name: str = "") -> None:
        dev = sanitize_device_id(device_id)
        if dev == "default":
            return
        d = _device_ledger_dir(self.runtime_dir, dev)
        meta_p = d / "device.json"
        meta: dict[str, Any] = {"device_id": dev, "device_name": device_name or dev}
        if meta_p.exists():
            try:
                meta.update(json.loads(meta_p.read_text(encoding="utf-8")))
            except Exception:
                pass
        if device_name:
            meta["device_name"] = device_name
        meta["last_seen"] = datetime.datetime.now().isoformat(timespec="seconds")
        meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def list_devices_summary(self, cmb_code: Optional[str] = None) -> list[dict[str, Any]]:
        code = self._resolve_code(cmb_code)
        q_path = self.runtime_dir / f"cmb_{code}_queue.json"
        total_links = 0
        if q_path.exists():
            try:
                total_links = len(json.loads(q_path.read_text(encoding="utf-8")).get("items", []))
            except Exception:
                pass

        out: list[dict[str, Any]] = []
        # Include legacy default if present
        def_settled = _device_settled_path(self.runtime_dir, "default", code)
        if def_settled.exists():
            try:
                s_map = json.loads(def_settled.read_text(encoding="utf-8"))
                out.append(
                    {
                        "device_id": "default",
                        "device_name": "默认/主机历史账本",
                        "code": code,
                        "settled_count": len(s_map),
                        "total_links": total_links,
                        "ledger_total": round(self.get_ledger_total("default"), 2),
                        "last_seen": "",
                    }
                )
            except Exception:
                pass

        devs_dir = self.runtime_dir / "devices"
        if devs_dir.exists():
            for d in sorted(devs_dir.iterdir()):
                if not d.is_dir():
                    continue
                dev = d.name
                meta: dict[str, Any] = {"device_id": dev, "device_name": dev, "last_seen": ""}
                mp = d / "device.json"
                if mp.exists():
                    try:
                        meta.update(json.loads(mp.read_text(encoding="utf-8")))
                    except Exception:
                        pass
                sp = d / f"cmb_{code}_settled.json"
                settled_cnt = 0
                if sp.exists():
                    try:
                        settled_cnt = len(json.loads(sp.read_text(encoding="utf-8")))
                    except Exception:
                        pass
                out.append(
                    {
                        "device_id": dev,
                        "device_name": meta.get("device_name") or dev,
                        "code": code,
                        "settled_count": settled_cnt,
                        "total_links": total_links,
                        "ledger_total": round(self.get_ledger_total(dev), 2),
                        "last_seen": meta.get("last_seen", ""),
                    }
                )
        return out

    def update_global_feed(self, req: UpdateFeedRequest) -> dict[str, Any]:
        code = extract_ke33_code(req.code)
        urls: list[str] = list(req.extra_urls or [])
        if req.extra_urls_text:
            for m in re.findall(r"https?://[^\s\"'<>]+", req.extra_urls_text):
                if m not in urls:
                    urls.append(m)
        feed = save_active_feed(
            self.runtime_dir,
            {
                "active_code": code,
                "extra_urls": urls,
                "note": req.note.strip(),
            },
        )
        sync_res = None
        if req.sync_now:
            sync_res = sync_cmb_directory(
                cmb_code=code,
                runtime_dir=self.runtime_dir,
                device_id="default",
                limit=500,
                force_refresh=True,
                extra_urls=urls,
            )
        return {
            "ok": True,
            "feed": feed,
            "total_links": sync_res["total_count"] if sync_res else 0,
        }

    def _get_student(self):
        if self.profile == "l0_only":
            return None
        if self._student_client is not None:
            return self._student_client
        if self._client_factory is not None:
            self._student_client = self._client_factory()
            return self._student_client
        vlm_backend = os.environ.get("PILOT_VLM_BACKEND", "").strip().lower()
        server_url = os.environ.get("PILOT_OPENAI_URL", "").strip()
        if vlm_backend == "minimax_coding_plan" or "coding_plan/vlm" in server_url:
            endpoint = server_url if "coding_plan/vlm" in server_url else "https://api.minimaxi.com/v1/coding_plan/vlm"
            self._student_client = MiniMaxCodingPlanVLMClient(endpoint=endpoint)
            return self._student_client
        if server_url:
            model_name = os.environ.get("PILOT_OPENAI_MODEL", "mlx-community/Qwen3.6-35B-A3B-4bit")
            self._student_client = LocalOpenAIClient(base_url=server_url, model=model_name)
            return self._student_client
        if self.profile == "light_9b":
            adapter_p = ROOT / "data" / "adapters" / "active"
            self._student_client = LocalMLXClient(
                model_path="mlx-community/Qwen3.5-9B-MLX-4bit",
                adapter_path=str(adapter_p) if adapter_p.exists() else None,
                max_tokens=384,
                temperature=0.0,
                enable_thinking=False,
            )
        else:
            self._student_client = LocalMLXClient(
                model_path="mlx-community/Qwen3.6-35B-A3B-4bit",
                max_tokens=384,
                temperature=0.0,
                enable_thinking=False,
            )
        return self._student_client

    def _get_session(self, session_id: str, activity_id: str, device_id: str) -> SessionState:
        now = time.time()
        stale = [k for k, v in self._sessions.items() if now - v.updated_at > 7200]
        for k in stale:
            self._sessions.pop(k, None)
        key = f"{sanitize_device_id(device_id)}:{session_id}"
        st = self._sessions.get(key)
        if st is None:
            st = SessionState(session_id=session_id, activity_id=activity_id, device_id=sanitize_device_id(device_id))
            self._sessions[key] = st
        st.updated_at = now
        return st

    def _decode_image(self, image_b64: str) -> Image.Image:
        raw = image_b64.split(",", 1)[-1] if "," in image_b64 else image_b64
        return Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")

    def probe_frame(self, req: ProbeRequest) -> dict[str, Any]:
        self._touch_device_meta(req.device_id, req.device_name)
        if req.secure_window or not req.image_b64:
            return {
                "ok": False,
                "secure_window": True,
                "message": "系统返回防截屏（FLAG_SECURE）或截图为空；若当前为招行登录/支付页属正常安全保护，请切到普通活动页再测。",
                "activity_name": req.activity_name,
                "ui_nodes_count": len(req.ui_nodes),
                "ocr_count": 0,
                "ocr_preview": [],
            }
        img = self._decode_image(req.image_b64)
        if _is_black_secure_frame(img):
            return {
                "ok": False,
                "secure_window": True,
                "message": "截图全黑（命中 FLAG_SECURE 防截屏保护），请确认是否停在登录页或招行是否禁止当前页截屏。",
                "activity_name": req.activity_name,
                "ui_nodes_count": len(req.ui_nodes),
                "ocr_count": 0,
                "ocr_preview": [],
            }
        probe_dir = self.runtime_dir / "hub_probes"
        probe_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        raw_p = probe_dir / f"probe_{sanitize_device_id(req.device_id)}_{ts}_raw.png"
        som_p = probe_dir / f"probe_{sanitize_device_id(req.device_id)}_{ts}_som.jpg"
        img.save(raw_p, format="PNG")
        ui_xml = _ui_nodes_to_xml(
            [n.model_dump() for n in req.ui_nodes],
            req.screen_width,
            req.screen_height,
            img.width,
            img.height,
        )
        frame = perceive_screenshot(raw_p, som_p, ui_xml=ui_xml, activity_name=req.activity_name)
        ocr_lines = [e.text for e in frame.elements if e.source == "ocr"]
        return {
            "ok": len(ocr_lines) > 0 or len(req.ui_nodes) > 0,
            "secure_window": False,
            "image_size": [img.width, img.height],
            "screen_size": [req.screen_width, req.screen_height],
            "activity_name": req.activity_name,
            "ui_nodes_count": len(req.ui_nodes),
            "ocr_count": len(ocr_lines),
            "ocr_ms": frame.ocr_elapsed_ms,
            "ocr_preview": ocr_lines[:15],
            "message": f"截屏+OCR正常（{img.width}x{img.height}，识别 {len(ocr_lines)} 段文字，{len(req.ui_nodes)} 个无障碍节点，耗时 {frame.ocr_elapsed_ms:.0f}ms）",
        }

    def decide_step(self, req: DecideRequest) -> dict[str, Any]:
        with self._lock:
            self._touch_device_meta(req.device_id, req.device_name)
            sess = self._get_session(req.session_id, req.activity_id, req.device_id)

            if req.secure_window or not req.image_b64:
                dec = StepDecision(
                    domain="cmb",
                    page_state="login_or_risk_blocked",
                    action="hard_stop",
                    safety_flags=["android_secure_window"],
                    confidence=1.0,
                    reason="手机命中系统防截屏保护（可能为招行登录/密码/支付页），安全停机请人工接管",
                )
                return self._format_response(dec, "l0_secure_window", None, req, sess, 0, 0, 0.0)

            img = self._decode_image(req.image_b64)
            if _is_black_secure_frame(img):
                dec = StepDecision(
                    domain="cmb",
                    page_state="login_or_risk_blocked",
                    action="hard_stop",
                    safety_flags=["black_secure_frame"],
                    confidence=1.0,
                    reason="截屏全黑（FLAG_SECURE 敏感页保护），安全停机请人工接管",
                )
                return self._format_response(dec, "l0_black_secure_frame", None, req, sess, 0, 0, 0.0)

            run_dir = self.runtime_dir / "hub_runs" / f"{sanitize_device_id(req.device_id)}_{req.session_id}"
            run_dir.mkdir(parents=True, exist_ok=True)
            raw_p = run_dir / f"step_{req.step_idx:03d}_raw.png"
            som_p = run_dir / f"step_{req.step_idx:03d}_som.jpg"
            img.save(raw_p, format="PNG")

            ui_xml = _ui_nodes_to_xml(
                [n.model_dump() for n in req.ui_nodes],
                req.screen_width,
                req.screen_height,
                img.width,
                img.height,
            )
            frame = perceive_screenshot(raw_p, som_p, ui_xml=ui_xml, activity_name=req.activity_name)

            extra_node_texts = [
                t
                for n in req.ui_nodes
                for t in ((n.text or "").strip(), (n.desc or "").strip())
                if t and t not in (frame.full_ocr_text or "")
            ]
            if extra_node_texts:
                frame.full_ocr_text = ((frame.full_ocr_text or "") + "\n" + "\n".join(extra_node_texts)).strip()

            if len(frame.elements) < 2 and len((frame.full_ocr_text or "").strip()) < 8:
                dec = StepDecision(
                    domain="cmb",
                    page_state="loading",
                    action="wait",
                    confidence=1.0,
                    reason="页面仍在加载中，等待 2 秒后重试",
                )
                sess.zero_token_hits += 1
                return self._format_response(dec, "l0_blank_wait", frame, req, sess, 0, 0, 0.0)

            if sess.last_phash and hamming_distance_hex(sess.last_phash, frame.phash) <= 2:
                sess.stall_count += 1
            else:
                sess.stall_count = 0
            sess.last_phash = frame.phash
            cycle_hits = sum(1 for h in sess.recent_phashes[-10:] if hamming_distance_hex(h, frame.phash) <= 2)
            sess.recent_phashes.append(frame.phash)

            if sess.stall_count >= 2 or cycle_hits >= 3:
                dec = StepDecision(
                    domain="cmb",
                    page_state="stalled",
                    action="skip_item",
                    safety_flags=["stalled_loop"],
                    confidence=1.0,
                    reason=f"第{req.step_idx}步画面重复停滞(stall={sess.stall_count}/cycle={cycle_hits})，防死循环跳过",
                )
                return self._format_response(dec, "l0_stall_stop", frame, req, sess, 0, 0, 0.0, forced_status="stalled")

            pre = self.safety.pre_screen_check(frame, domain="cmb")
            cmb_l0_dec, cmb_l0_src = (
                detect_cmb_l0_decision(frame, sess.recent_steps, sess.cmb_state)
                if pre.verdict != "hard_stop"
                else (None, None)
            )
            # Android Accessibility ACTION_SET_TEXT natively supports Chinese text (satisfies >=10 Chinese char check!)
            if cmb_l0_dec is not None and cmb_l0_src == "l0_cmb_comment_type":
                idx = abs(hash(f"{req.device_id}:{req.activity_id}:{req.step_idx}")) % len(ANDROID_CHINESE_COMMENTS)
                chosen_comment = ANDROID_CHINESE_COMMENTS[idx]
                cmb_l0_dec.input_text = chosen_comment
                sess.cmb_state["cmb_last_comment_prefix"] = chosen_comment[:6]
                cmb_l0_dec.reason = "L0 评论闭环：通过手机无障碍直接写入自然中文观点（激活发布按钮）"

            step_prompt = 0
            step_gen = 0
            step_sec = 0.0

            if pre.verdict == "hard_stop" and pre.override_decision is not None:
                decision = pre.override_decision
                source = f"l0_{pre.verdict}"
                sess.zero_token_hits += 1
            elif cmb_l0_dec is not None and cmb_l0_src is not None:
                decision = cmb_l0_dec
                source = cmb_l0_src
                sess.zero_token_hits += 1
            elif pre.verdict == "terminal_skip" and pre.override_decision is not None:
                decision = pre.override_decision
                source = f"l0_{pre.verdict}"
                sess.zero_token_hits += 1
            else:
                client = self._get_student()
                if client is None:
                    decision = StepDecision(
                        domain="cmb",
                        page_state="unknown",
                        action="skip_item",
                        confidence=0.5,
                        reason="当前处于纯 L0 规则模式（未挂载 VLM），此页面未命中规则安全跳过",
                    )
                    source = "l0_only_fallback"
                    sess.zero_token_hits += 1
                else:
                    inf = client.decide(
                        frame=frame,
                        domain="cmb",
                        goal=req.goal,
                        recent_steps=sess.recent_steps,
                    )
                    sess.model_calls += 1
                    step_prompt += int(getattr(inf, "prompt_tokens", 0) or 0)
                    step_gen += int(getattr(inf, "generation_tokens", 0) or 0)
                    step_sec += float(getattr(inf, "elapsed_sec", 0.0) or 0.0)
                    source = "student"

                    if inf.decision is None:
                        try:
                            inf = client.decide(
                                frame=frame,
                                domain="cmb",
                                goal=req.goal,
                                recent_steps=sess.recent_steps,
                                force_thinking=False,
                            )
                            sess.model_calls += 1
                            step_prompt += int(getattr(inf, "prompt_tokens", 0) or 0)
                            step_gen += int(getattr(inf, "generation_tokens", 0) or 0)
                            step_sec += float(getattr(inf, "elapsed_sec", 0.0) or 0.0)
                            source = "student_retry_nothink"
                        except TypeError:
                            pass

                    if inf.decision is None:
                        decision = StepDecision(
                            domain="cmb",
                            page_state="parse_error",
                            action="hard_stop",
                            safety_flags=[f"parse_error:{inf.parse_error}"],
                            confidence=0.0,
                            reason=f"模型 JSON 解析失败: {inf.parse_error}",
                        )
                        source = f"{source}_parse_error"
                    else:
                        post = self.safety.validate_decision(inf.decision, frame, domain="cmb")
                        if post.verdict != "allow" and post.override_decision is not None:
                            decision = post.override_decision
                            source = f"safety_{post.verdict}"
                        else:
                            decision = inf.decision

                        ocr_now = frame.full_ocr_text or ""
                        has_reward_proof = any(
                            k in ocr_now
                            for k in ("恭喜您", "恭喜你", "中奖啦", "已获得现金红包", "获得现金红包", "未中奖", "谢谢参与", "很遗憾", "明日再来")
                        )
                        if "添加自选成功" in ocr_now and not has_reward_proof:
                            sess.cmb_state["cmb_egg_tapped"] = False
                            sess.cmb_state["cmb_scroll_top_tries"] = 0
                            decision.action = "back"
                            decision.target_id = None
                            decision.reason = "L0 护栏：添加自选成功，自动返回招行活动页继续/抽奖"
                            source = "l0_cmb_back_after_watchlist"
                        elif decision.action == "finish_subtask" and not has_reward_proof:
                            # Never allow fake finish_subtask or fake claimed_amount without real reward proof!
                            decision.claimed_amount = None
                            is_subpage = any(
                                k in ocr_now
                                for k in ("最新净值", "取消自选", "业绩走势", "购买费率", "讨论区", "招财号", "参与记录", "还未领取")
                            )
                            if is_subpage:
                                sess.cmb_state["cmb_egg_tapped"] = False
                                sess.cmb_state["cmb_scroll_top_tries"] = 0
                                decision.action = "back"
                                decision.target_id = None
                                decision.reason = "L0 护栏：仍在子页/记录页且无中奖凭证，自动返回活动页完成抽奖"
                                source = "l0_cmb_back_from_subpage"
                            else:
                                decision.action = "skip_item"
                                decision.reason = "L0 护栏：页面无明确中奖凭证，禁止虚报完成与金额，改为安全跳过"
                                source = "l0_cmb_block_fake_finish"
                        elif (
                            decision.action == "swipe"
                            and decision.swipe_dir == "up"
                            and ("活动规则" in ocr_now or "更多活动" in ocr_now)
                            and not _cmb_has_pending_task(frame, ocr_now)
                            and "已完成" in ocr_now
                        ):
                            sess.cmb_state["cmb_egg_tapped"] = False
                            decision.swipe_dir = "down"
                            decision.reason = "L0 护栏：已在活动规则底部且全部任务已完成，禁止继续上滑改为下滑回顶抽奖"
                            source = "l0_cmb_flip_scroll_to_top"
                        elif (
                            decision.action == "skip_item"
                            and "请先完成下方任务" in ocr_now
                            and not any(k in ocr_now for k in ("已抢光", "已领完", "已参与", "活动已结束", "活动规则"))
                        ):
                            decision.action = "swipe"
                            decision.swipe_dir = "up"
                            decision.target_id = None
                            decision.reason = "L0 护栏：主钮仍为请先完成下方任务且未见活动规则，上滑查看隐藏任务"
                            source = "l0_cmb_scroll_tasks"

            sess.prompt_tokens += step_prompt
            sess.generation_tokens += step_gen
            sess.recent_steps.append(
                f"step{req.step_idx}: {decision.page_state} -> {decision.action}({decision.target_id or decision.swipe_dir or ''}) | {decision.reason}"
            )
            return self._format_response(decision, source, frame, req, sess, step_prompt, step_gen, step_sec)

    def _format_response(
        self,
        decision: StepDecision,
        source: str,
        frame: Any,
        req: DecideRequest,
        sess: SessionState,
        step_prompt: int,
        step_gen: int,
        step_sec: float,
        forced_status: Optional[str] = None,
    ) -> dict[str, Any]:
        tap_px: Optional[list[int]] = None
        post_sleep_ms = 1400
        if decision.action == "tap_id" and frame is not None:
            el = frame.get_element(decision.target_id)
            if el is not None:
                tx = int(round(el.center_norm[0] * req.screen_width / 1000.0))
                ty = int(round(el.center_norm[1] * req.screen_height / 1000.0))
                tap_px = [tx, ty]
                if decision.page_state == "cmb_draw_unlocked" or any(
                    k in el.text for k in ("抽奖", "抽红包", "开红包", "翻牌")
                ):
                    post_sleep_ms = 3600
                elif source == "l0_cmb_tap_pending_task":
                    post_sleep_ms = 2600
        elif decision.action == "tap_norm" and decision.norm_xy:
            tx = int(round(decision.norm_xy[0] * req.screen_width / 1000.0))
            ty = int(round(decision.norm_xy[1] * req.screen_height / 1000.0))
            tap_px = [tx, ty]
            if source == "l0_cmb_tap_golden_egg" or decision.page_state == "cmb_draw_unlocked":
                post_sleep_ms = 3600
            elif source == "l0_cmb_comment_uncheck_sync":
                post_sleep_ms = 800
        elif decision.action == "swipe":
            post_sleep_ms = 1100
        elif decision.action == "back":
            post_sleep_ms = 1300
        elif decision.action == "wait":
            post_sleep_ms = 2200
        elif decision.action == "input_text":
            post_sleep_ms = 900

        is_login_stop = decision.action == "hard_stop" and any(
            k in (decision.reason + " " + " ".join(decision.safety_flags))
            for k in ("login_wall", "PBLoginActivity", "登录", "密码", "secure_window", "black_secure_frame")
        )
        return {
            "source": source,
            "action": decision.action,
            "forced_status": forced_status,
            "page_state": decision.page_state,
            "tap_px": tap_px,
            "swipe_dir": decision.swipe_dir,
            "input_text": decision.input_text,
            "claimed_amount": decision.claimed_amount or 0.0,
            "reason": decision.reason,
            "safety_flags": decision.safety_flags,
            "is_login_stop": is_login_stop,
            "post_sleep_ms": post_sleep_ms,
            "tokens": {
                "prompt": step_prompt,
                "generation": step_gen,
                "total": step_prompt + step_gen,
                "session_total": sess.prompt_tokens + sess.generation_tokens,
                "model_sec": round(step_sec, 3),
            },
        }

    def record_report(self, req: ReportRequest) -> dict[str, Any]:
        with self._lock:
            code = self._resolve_code(req.cmb_code)
            dev = sanitize_device_id(req.device_id)
            self._touch_device_meta(dev, req.device_name)

            done_path = _device_settled_path(self.runtime_dir, dev, code)
            settled: dict[str, Any] = {}
            if done_path.exists():
                try:
                    settled = json.loads(done_path.read_text(encoding="utf-8"))
                except Exception:
                    settled = {}

            if req.status in ("completed", "skipped", "risk_skipped"):
                settled[req.activity_id] = {
                    "status": req.status,
                    "amount": round(float(req.claimed_amount or 0.0), 2),
                    "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                    "via": "android_app",
                    "device_name": req.device_name or dev,
                }
                done_path.write_text(json.dumps(settled, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

            dev_dir = _device_ledger_dir(self.runtime_dir, dev)
            tracker = ProgressTracker(runtime_dir=dev_dir, progress_md_path=self.runtime_dir.parent / "progress.md")
            ledger_total = self.get_ledger_total(dev)
            if req.claimed_amount and req.claimed_amount > 0:
                _, ledger_total = tracker.append_ledger(
                    f"cmb:{req.activity_id}",
                    float(req.claimed_amount),
                    req.note or f"[{req.device_name or dev}] 自动领取 {req.activity_id[-8:]} 实得 {req.claimed_amount:.2f}元",
                )

            rep_path = dev_dir / f"cmb_{code}_hub_report.json"
            hist: list[dict[str, Any]] = []
            if rep_path.exists():
                try:
                    hist = json.loads(rep_path.read_text(encoding="utf-8"))
                except Exception:
                    hist = []
            hist.append(
                {
                    "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                    "device_id": dev,
                    "device_name": req.device_name or dev,
                    "activity_id": req.activity_id,
                    "status": req.status,
                    "claimed_amount": round(float(req.claimed_amount or 0.0), 2),
                    "steps": req.steps,
                    "blocked_reason": req.blocked_reason,
                    "note": req.note,
                }
            )
            rep_path.write_text(json.dumps(hist[-300:], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return {
                "ok": True,
                "device_id": dev,
                "code": code,
                "settled_count": len(settled),
                "ledger_total": round(ledger_total, 2),
            }

    def get_ledger_total(self, device_id: str = "default") -> float:
        lp = _device_ledger_dir(self.runtime_dir, device_id) / "ledger.json"
        if lp.exists():
            try:
                return float(json.loads(lp.read_text(encoding="utf-8")).get("total", 0.0))
            except Exception:
                return 0.0
        return 0.0


def create_app(engine: Optional[HubEngine] = None) -> FastAPI:
    eng = engine or HubEngine()
    app = FastAPI(title="CMB Redpacket Pilot Hub", version="1.1.0")

    def _check_auth(x_pilot_token: Optional[str]) -> None:
        if eng.api_token and (x_pilot_token or "") != eng.api_token:
            raise HTTPException(status_code=401, detail="Invalid X-Pilot-Token")

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        ip = get_lan_ip()
        apk_ready = eng.apk_path.exists()
        apk_size_mb = (eng.apk_path.stat().st_size / (1024 * 1024)) if apk_ready else 0.0
        feed = load_active_feed(eng.runtime_dir)
        code = feed.get("active_code", "SsqN")
        extra_txt = "\n".join(feed.get("extra_urls", []))
        q_path = eng.runtime_dir / f"cmb_{code}_queue.json"
        total_links = 0
        synced_at = feed.get("updated_at") or "未同步"
        if q_path.exists():
            try:
                qd = json.loads(q_path.read_text(encoding="utf-8"))
                total_links = len(qd.get("items", []))
                synced_at = qd.get("synced_at") or synced_at
            except Exception:
                pass

        devices = eng.list_devices_summary(code)
        dev_rows = "".join(
            f"<tr><td>{html.escape(d['device_name'])}<br><small class='muted'>{html.escape(d['device_id'])}</small></td>"
            f"<td>{d['settled_count']} / {d['total_links']}</td>"
            f"<td><b>¥{d['ledger_total']:.2f}</b></td>"
            f"<td><small>{html.escape(d['last_seen'] or '-')}</small></td></tr>"
            for d in devices
        ) or "<tr><td colspan='4' class='muted'>暂无设备连接记录</td></tr>"

        apk_html = (
            f'<a class="btn" href="/download/app.apk?v=1.2.6">下载安装 Android App v1.2.6 ({apk_size_mb:.1f} MB)</a>'
            if apk_ready
            else '<span class="muted">APK 尚未编译</span>'
        )
        public_url = os.environ.get("PUBLIC_BASE_URL", "").strip().rstrip("/")
        public_row = (
            f'<div><b>跨网公网地址（全国 4G/5G 填这个）：</b><code>{html.escape(public_url)}</code> &nbsp; '
            f'<a href="/install">亲友安装指南页</a></div>'
            if public_url
            else '<div><b>亲友安装指南页：</b><a href="/install">/install</a></div>'
        )
        return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>招行红包助手 · 多手机中控台</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,sans-serif;max-width:740px;margin:24px auto;padding:0 16px;color:#111;line-height:1.55;background:#f8fafc}}
.card{{border:1px solid #e2e8f0;border-radius:14px;padding:18px;margin:14px 0;background:#fff;box-shadow:0 2px 8px rgba(0,0,0,.04)}}
.btn{{display:inline-block;background:#dc2626;color:#fff;padding:10px 16px;border-radius:10px;text-decoration:none;font-weight:600;border:none;cursor:pointer;font-size:14px}}
.btn-blue{{background:#2563eb}}
input,textarea{{width:100%;box-sizing:border-box;padding:10px;border:1px solid #cbd5e1;border-radius:8px;font-size:14px;margin:6px 0 12px}}
code{{background:#f1f5f9;padding:2px 6px;border-radius:6px}}
table{{width:100%;border-collapse:collapse;font-size:14px}}
th,td{{text-align:left;padding:8px 6px;border-bottom:1px solid #e2e8f0}}
.muted{{color:#64748b}}
#msg{{margin-top:10px;font-weight:600}}
</style></head><body>
<h2>招行红包助手 · 多手机全局中控台</h2>
<div class="card">
  {public_row}
  <div><b>同 Wi-Fi 局域网地址：</b><code>http://{html.escape(ip)}:8765</code> &nbsp;|&nbsp; <b>引擎：</b><code>{html.escape(eng.profile)}</code></div>
  <div><b>当前全局目录：</b><code>{html.escape(code)}</code>（共 <b>{total_links}</b> 条未过期招行链接，同步于 {html.escape(str(synced_at))}）</div>
</div>

<div class="card">
  <h3>1. 更新全局招行红包链接（所有手机自动同步生效）</h3>
  <label><b>3.ke33.cn 短码或完整网址</b>（如 <code>SsqN</code> 或 <code>https://3.ke33.cn/xxxx</code>）</label>
  <input id="code" value="{html.escape(code)}" placeholder="输入4位短码或完整网址" />
  <label><b>额外补充招行链接</b>（可选，每行一条 <code>cmbt.cn</code> 或 <code>3.ke33.cn</code> 链接，自动置顶去重）</label>
  <textarea id="extra" rows="4" placeholder="可直接粘贴微信群里的零散招行红包链接...">{html.escape(extra_txt)}</textarea>
  <label><b>公网管理 Token</b>（已启用公网保护时填写）</label>
  <input id="tok" type="password" placeholder="如已启用 --token 请填入（浏览器自动记住）" />
  <button class="btn btn-blue" onclick="updateFeed()">全量同步并下发给所有手机</button>
  <div id="msg"></div>
</div>

<div class="card">
  <h3>2. 已连接手机独立进度与账本（每台手机独立去重，互不冲突）</h3>
  <table>
    <thead><tr><th>设备名称</th><th>已领/总链接</th><th>本机账本</th><th>最近活跃</th></tr></thead>
    <tbody>{dev_rows}</tbody>
  </table>
</div>

<div class="card">
  <h3>3. 多台手机免线安装 / 升级 APK</h3>
  <p>新手机连同一 Wi-Fi 打开本页即可直接下载安装，App 内短码保持 <code>auto</code> 即自动领最新全量链接：</p>
  <p>{apk_html}</p>
</div>

<script>
const tokEl = document.getElementById('tok');
if (tokEl) tokEl.value = localStorage.getItem('pilot_hub_token') || '';
async function updateFeed() {{
  const msg = document.getElementById('msg');
  msg.style.color = '#2563eb';
  msg.textContent = '正在全量并发解析最新未过期链接（约 5~10 秒）...';
  const tok = tokEl ? tokEl.value.trim() : '';
  if (tok) localStorage.setItem('pilot_hub_token', tok);
  try {{
    const headers = {{'Content-Type': 'application/json'}};
    if (tok) headers['X-Pilot-Token'] = tok;
    const r = await fetch('/api/v1/feed', {{
      method: 'POST',
      headers,
      body: JSON.stringify({{
        code: document.getElementById('code').value,
        extra_urls_text: document.getElementById('extra').value,
        sync_now: true
      }})
    }});
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || '同步失败');
    msg.style.color = '#059669';
    msg.textContent = '✅ 更新成功！全局目录 ' + j.feed.active_code + ' 共就绪 ' + j.total_links + ' 条未过期活动，所有手机现在点开始即可全部领取！';
    setTimeout(() => location.reload(), 1200);
  }} catch (e) {{
    msg.style.color = '#dc2626';
    msg.textContent = '❌ 失败：' + e.message;
  }}
}}
</script>
</body></html>"""

    @app.get("/install", response_class=HTMLResponse)
    def install_guide() -> str:
        apk_ready = eng.apk_path.exists()
        apk_size_mb = (eng.apk_path.stat().st_size / (1024 * 1024)) if apk_ready else 0.0
        feed = load_active_feed(eng.runtime_dir)
        code = feed.get("active_code", "bMCD")
        q_path = eng.runtime_dir / f"cmb_{code}_queue.json"
        total_links = 0
        if q_path.exists():
            try:
                total_links = len(json.loads(q_path.read_text(encoding="utf-8")).get("items", []))
            except Exception:
                pass
        public_url = os.environ.get("PUBLIC_BASE_URL", "").strip().rstrip("/")
        display_addr = public_url or f"http://{get_lan_ip()}:8765"
        return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>招行红包助手 · 安卓安装指南</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,sans-serif;max-width:560px;margin:20px auto;padding:0 16px 32px;color:#111827;line-height:1.65;background:#f8fafc}}
.hero{{background:linear-gradient(135deg,#dc2626,#b91c1c);color:#fff;border-radius:16px;padding:22px 20px;margin-bottom:16px}}
.hero h2{{margin:0 0 6px;font-size:21px}}
.hero p{{margin:0;opacity:.92;font-size:13.5px}}
.card{{background:#fff;border:1px solid #e5e7eb;border-radius:14px;padding:18px;margin:12px 0;box-shadow:0 2px 8px rgba(0,0,0,.04)}}
.btn{{display:block;text-align:center;background:#dc2626;color:#fff;padding:14px 18px;border-radius:12px;text-decoration:none;font-weight:700;font-size:16px;margin:10px 0}}
.step{{margin:10px 0;padding-left:4px}}
.badge{{display:inline-block;background:#fee2e2;color:#b91c1c;font-weight:700;border-radius:999px;width:22px;height:22px;text-align:center;line-height:22px;font-size:12px;margin-right:6px}}
.tip{{background:#fffbeb;border:1px solid #fde68a;border-radius:10px;padding:10px 12px;font-size:13px;color:#92400e;margin-top:10px}}
code{{background:#f1f5f9;padding:2px 6px;border-radius:6px;font-size:13px}}
</style></head><body>
<div class="hero">
  <h2>招行红包助手 v1.2.6</h2>
  <p>免口令 · 打开即用 · 默认自动领全部 {total_links} 条最新招行活动（Android 11+）</p>
</div>
<div class="card">
  <a class="btn" href="/download/app.apk?v=1.2.6">立即下载安装 APK v1.2.6 ({apk_size_mb:.1f} MB)</a>
  <div class="tip">若在微信内打不开下载：点击右上角 <b>「···」</b> → 选择 <b>「在默认浏览器中打开」</b> 即可直接下载安装。</div>
</div>
<div class="card">
  <h3 style="margin-top:0">3 步直接开领（无需填写任何参数）</h3>
  <div class="step"><span class="badge">1</span><b>下载安装并打开「招行红包助手」</b>，地址和默认领全部红包都已自动配好，什么都不用填。</div>
  <div class="step"><span class="badge">2</span><b>开启无障碍服务</b>：点 App 里的「① 去开启无障碍服务」→ 找到「已下载的应用」→ 打开「招行红包助手」。
    <div class="tip">如果 Android 13~15 提示「受限设置」开关灰显：回到桌面长按「招行红包助手」图标 → <b>应用信息</b> → 右上角 <b>「···」</b> → 点一次 <b>「允许受限设置」</b>，再回去就能打开了。</div>
  </div>
  <div class="step"><span class="badge">3</span><b>先手动登录招商银行 App</b>，切回助手点 <b>「② 一键开始自动领全部招行红包」</b> 即可全自动领完！</div>
  <div class="tip">安全说明：遇到招行登录、密码、购买、转账、借贷/额度页会自动停机交还本人；运行中屏幕顶部有悬浮进度条，随时可点红色 <b>「急停」</b> 立即中止。</div>
</div>
<div class="card" style="text-align:center">
  <h3 style="margin-top:0">📢 关注公众号「云中雀君」获取后续版本更新</h3>
  <p style="font-size:13px;color:#4b5563;margin:4px 0 12px">长按识别下方二维码或微信搜索 <b>云中雀君</b>，第一时间获取最新安装包与活动同步通知</p>
  <img src="/assets/wechat_official_qr.jpg" alt="云中雀君公众号二维码" style="max-width:220px;width:100%;border-radius:10px;border:1px solid #e5e7eb" />
</div>
</body></html>"""

    @app.get("/health")
    def health(device_id: str = Query("default")) -> dict[str, Any]:
        feed = load_active_feed(eng.runtime_dir)
        code = feed.get("active_code", "SsqN")
        q_path = eng.runtime_dir / f"cmb_{code}_queue.json"
        total_links = 0
        if q_path.exists():
            try:
                total_links = len(json.loads(q_path.read_text(encoding="utf-8")).get("items", []))
            except Exception:
                pass
        return {
            "ok": True,
            "version": "1.1.0",
            "profile": eng.profile,
            "lan_ip": get_lan_ip(),
            "active_code": code,
            "active_total_links": total_links,
            "apk_ready": eng.apk_path.exists(),
            "ledger_total": round(eng.get_ledger_total(device_id), 2),
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        }

    @app.get("/api/v1/feed")
    def get_feed(x_pilot_token: Optional[str] = Header(default=None)) -> dict[str, Any]:
        _check_auth(x_pilot_token)
        feed = load_active_feed(eng.runtime_dir)
        return {
            "ok": True,
            "feed": feed,
            "devices": eng.list_devices_summary(feed.get("active_code")),
        }

    @app.post("/api/v1/feed")
    def set_feed(
        req: UpdateFeedRequest,
        x_pilot_token: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        _check_auth(x_pilot_token)
        try:
            return eng.update_global_feed(req)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/download/app.apk")
    def download_apk():
        if not eng.apk_path.exists():
            raise HTTPException(status_code=404, detail="APK not built yet")
        return FileResponse(
            path=str(eng.apk_path),
            media_type="application/vnd.android.package-archive",
            filename="cmb-redpacket-pilot-v1.2.6.apk",
        )

    @app.get("/assets/wechat_official_qr.jpg")
    def wechat_official_qr() -> FileResponse:
        qr_path = ROOT / "assets" / "wechat_official_qr.jpg"
        if not qr_path.exists():
            raise HTTPException(status_code=404, detail="QR image not found")
        return FileResponse(path=str(qr_path), media_type="image/jpeg")

    @app.get("/api/v1/cmb/queue")
    def get_queue(
        code: str = Query("auto", min_length=1, max_length=64),
        device_id: str = Query("default", max_length=64),
        device_name: str = Query("", max_length=64),
        limit: int = Query(300, ge=1, le=500),
        refresh: bool = Query(False),
        x_pilot_token: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        _check_auth(x_pilot_token)
        eng._touch_device_meta(device_id, device_name)
        feed = load_active_feed(eng.runtime_dir)
        resolved_code = eng._resolve_code(code)
        extra_urls = feed.get("extra_urls", []) if resolved_code == feed.get("active_code") else []
        try:
            data = sync_cmb_directory(
                resolved_code,
                runtime_dir=eng.runtime_dir,
                device_id=device_id,
                limit=limit,
                force_refresh=refresh,
                extra_urls=extra_urls,
            )
            data["ledger_total"] = round(eng.get_ledger_total(device_id), 2)
            return data
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/v1/cmb/probe")
    def probe(
        req: ProbeRequest,
        x_pilot_token: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        _check_auth(x_pilot_token)
        return eng.probe_frame(req)

    @app.post("/api/v1/cmb/decide")
    def decide(
        req: DecideRequest,
        x_pilot_token: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        _check_auth(x_pilot_token)
        return eng.decide_step(req)

    @app.post("/api/v1/cmb/report")
    def report(
        req: ReportRequest,
        x_pilot_token: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        _check_auth(x_pilot_token)
        return eng.record_report(req)

    return app
