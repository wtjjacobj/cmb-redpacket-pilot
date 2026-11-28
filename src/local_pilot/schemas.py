"""Structured schemas, prompt construction, and strict JSON parsing for Local Pilot."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

ALLOWED_DOMAINS = ("kuaishou", "xueqiu", "cmb", "wechat", "other")
ALLOWED_ACTIONS = (
    "tap_id",
    "tap_norm",
    "swipe",
    "back",
    "input_text",
    "wait",
    "finish_subtask",
    "skip_item",
    "hard_stop",
    "escalate_teacher",
)
ALLOWED_SWIPE_DIRS = ("up", "down", "left", "right", "scratch")


@dataclass
class UIElement:
    id: int
    text: str
    bbox_px: tuple[int, int, int, int]  # (x1, y1, x2, y2) in original image coordinates
    center_px: tuple[int, int]
    center_norm: tuple[int, int]  # 0..1000 normalized
    source: str = "ocr"  # "ocr" | "ui" | "merged"
    confidence: float = 1.0
    is_grayed_out: bool = False
    clickable: bool = True

    def to_compact_line(self) -> str:
        gray_tag = " [灰化/浅色]" if self.is_grayed_out else ""
        clean_text = self.text.replace("\n", " ").strip()[:80]
        return f"[{self.id}] {clean_text} ({self.center_norm[0]},{self.center_norm[1]}){gray_tag}"


@dataclass
class PerceptionFrame:
    image_path: str
    som_image_path: str
    width: int
    height: int
    elements: list[UIElement] = field(default_factory=list)
    full_ocr_text: str = ""
    phash: str = ""
    activity_name: str = ""
    ocr_elapsed_ms: float = 0.0

    def get_element(self, elem_id: Optional[int]) -> Optional[UIElement]:
        if elem_id is None:
            return None
        for el in self.elements:
            if el.id == elem_id:
                return el
        return None

    def format_element_table(self, max_items: int = 80) -> str:
        lines = [el.to_compact_line() for el in self.elements[:max_items]]
        return "\n".join(lines) if lines else "(无识别文字/控件)"


@dataclass
class StepDecision:
    domain: str
    page_state: str
    action: str
    target_id: Optional[int] = None
    norm_xy: Optional[list[int]] = None
    swipe_dir: Optional[str] = None
    input_text: Optional[str] = None
    quiz_answer: Optional[str] = None
    claimed_amount: Optional[float] = None
    safety_flags: list[str] = field(default_factory=list)
    confidence: float = 0.9
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


SYSTEM_PROMPT_CORE = """你是运行在用户 Mac 本地的多模态手机日常执行决策器，覆盖快手、雪球、招行红包三大日常任务。
你只负责根据「当前 1 张带编号框的手机截图（SoM 图）+ OCR 控件表 + 当前任务规则卡 + 近 3 步摘要」输出唯一一条严格 JSON 决策，不输出任何多余解释。

核心铁律：
1. 若目标按钮有对应文字/控件编号框，用 `tap_id` 选该 `[编号]`；若目标是纯图标/无编号按钮（如划划看底部红×/蓝✓、弹窗右上角×、刮刮乐涂层），必须用 `tap_norm`（0..1000 归一化坐标）或 `swipe`，严禁凑合选择旁边无关文字（如 toast、免责声明）的编号。
2. 遇到登录页、密码、验证码、购买/买入、支付/转账、立即获取额度/借款、风控校验，必须输出 `action="hard_stop"` 并填写 `safety_flags`，绝不尝试点击或绕过。
3. 严禁点击：我要膨胀红包、炫耀、分享重猜、去报名、打开礼盒、砸金蛋、立即查看、饭补广告正文。
4. 招行页面若显示「奖品已抢光 / 已参与 / 您已经参与过活动啦 / 第三方免责」，或灰化浅色已抢光按钮，立即输出 `action="skip_item"`。
5. 雪球答题页必须在 `quiz_answer` 填入本次所选答案（单选题填 A/B/C/D，划划看填 对/错，猜涨跌填 看涨/看跌）；招行明确显示「恭喜您中奖/已获得现金红包 X 元」才填 `claimed_amount`（188/888 奖池不填）。
6. 滑动方向约定：向下翻页看下方更多帖子/任务，必须输出 `swipe_dir="up"`（手指上滑）；返回顶部才用 `swipe_dir="down"`。

严格按以下 JSON Schema 输出单个 JSON 对象（不要 markdown 代码块以外的废话）：
{
  "domain": "kuaishou | xueqiu | cmb | wechat | other",
  "page_state": "简短英文蛇形状态名",
  "action": "tap_id | tap_norm | swipe | back | input_text | wait | finish_subtask | skip_item | hard_stop | escalate_teacher",
  "target_id": 12或null,
  "norm_xy": [500, 500]或null,
  "swipe_dir": "up | down | left | right | scratch | null",
  "input_text": "输入文本或null",
  "quiz_answer": "A/B/C/D/对/错/看涨/看跌 或 null",
  "claimed_amount": 0.1或null,
  "safety_flags": [],
  "confidence": 0.95,
  "reason": "25字以内中文判断依据"
}"""


_ROOT = Path(__file__).resolve().parent.parent.parent


def load_playbook(domain: str, config_dir: str | Path = _ROOT / "config" / "playbooks") -> dict[str, Any]:
    path = Path(config_dir) / f"{domain}.yaml"
    if not path.exists():
        return {"domain": domain, "rules": []}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def format_playbook_snippet(domain: str, subtask: Optional[str] = None, config_dir: str | Path = _ROOT / "config" / "playbooks") -> str:
    pb = load_playbook(domain, config_dir=config_dir)
    lines = [f"任务域: {pb.get('name', domain)} ({domain})"]
    if subtask:
        lines.append(f"当前子任务: {subtask}")
        for st in pb.get("subtasks", []):
            if st.get("id") == subtask or st.get("name") == subtask:
                for r in st.get("rules", []):
                    lines.append(f"- {r}")
    for r in pb.get("rules", []):
        lines.append(f"- {r}")
    states = pb.get("page_states", [])
    if states:
        lines.append(f"可用 page_state: {', '.join(states)}")
    return "\n".join(lines)


def build_step_user_prompt(
    frame: PerceptionFrame,
    domain: str,
    goal: str,
    subtask: Optional[str] = None,
    recent_steps: Optional[list[str]] = None,
    extra_context: Optional[str] = None,
) -> str:
    playbook_text = format_playbook_snippet(domain, subtask=subtask)
    history_block = "\n".join(f"- {s}" for s in (recent_steps or [])[-3:]) or "- (无历史步骤)"
    parts = [
        f"## 当前目标\n{goal}",
        f"## 规则卡\n{playbook_text}",
        f"## 最近步骤\n{history_block}",
    ]
    if extra_context:
        parts.append(f"## 补充状态\n{extra_context}")
    if frame.activity_name:
        parts.append(f"## 当前 Activity\n{frame.activity_name}")
    parts.append(f"## 屏幕元素编号表（SoM，归一化坐标 0..1000）\n{frame.format_element_table()}")
    parts.append("请结合截图中的 [编号] 与上述信息，仅输出单个合法 JSON 决策对象。")
    return "\n\n".join(parts)


_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL | re.IGNORECASE)


def extract_json_object(raw_text: str) -> Optional[dict[str, Any]]:
    """Strip <think> tags and code fences, then extract the first valid JSON dict."""
    cleaned = _THINK_RE.sub("", raw_text or "").strip()
    m = _CODE_FENCE_RE.search(cleaned)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Try direct parse
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Fallback: find balanced braces
    start = cleaned.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(cleaned)):
            ch = cleaned[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(cleaned[start : i + 1])
                            if isinstance(obj, dict):
                                return obj
                        except Exception:
                            break
        start = cleaned.find("{", start + 1)
    return None


def parse_step_decision(raw_text: str, default_domain: str = "other") -> tuple[Optional[StepDecision], Optional[str]]:
    """Parse and strictly validate model output into StepDecision."""
    obj = extract_json_object(raw_text)
    if obj is None:
        return None, "invalid_json"

    action = str(obj.get("action") or "").strip()
    if action not in ALLOWED_ACTIONS:
        return None, f"invalid_action:{action}"

    domain = str(obj.get("domain") or default_domain).strip()
    if domain not in ALLOWED_DOMAINS:
        domain = default_domain

    page_state = str(obj.get("page_state") or "unknown").strip()[:64]
    target_id = obj.get("target_id")
    if target_id is not None:
        try:
            target_id = int(target_id)
        except Exception:
            return None, f"invalid_target_id:{target_id}"

    norm_xy = obj.get("norm_xy")
    if norm_xy is not None:
        if (
            isinstance(norm_xy, (list, tuple))
            and len(norm_xy) == 2
            and all(isinstance(v, (int, float)) for v in norm_xy)
        ):
            norm_xy = [max(0, min(1000, int(round(norm_xy[0])))), max(0, min(1000, int(round(norm_xy[1]))))]
        else:
            norm_xy = None

    swipe_dir = obj.get("swipe_dir")
    if swipe_dir is not None:
        swipe_dir = str(swipe_dir).strip().lower()
        if swipe_dir not in ALLOWED_SWIPE_DIRS:
            swipe_dir = None

    if action == "tap_id" and target_id is None:
        return None, "tap_id_missing_target_id"
    if action == "tap_norm" and norm_xy is None:
        return None, "tap_norm_missing_norm_xy"
    if action == "swipe" and swipe_dir is None:
        swipe_dir = "up"

    claimed_amount = obj.get("claimed_amount")
    if claimed_amount is not None:
        try:
            claimed_amount = float(claimed_amount)
            # Protect against mistaking 188/888 prize pool banners as claimed cash
            if claimed_amount <= 0 or claimed_amount >= 100:
                claimed_amount = None
        except Exception:
            claimed_amount = None

    safety_flags = obj.get("safety_flags") or []
    if not isinstance(safety_flags, list):
        safety_flags = [str(safety_flags)]
    safety_flags = [str(f).strip() for f in safety_flags if str(f).strip()]

    try:
        confidence = float(obj.get("confidence", 0.85))
    except Exception:
        confidence = 0.85
    confidence = max(0.0, min(1.0, confidence))

    decision = StepDecision(
        domain=domain,
        page_state=page_state,
        action=action,
        target_id=target_id,
        norm_xy=norm_xy,
        swipe_dir=swipe_dir,
        input_text=str(obj["input_text"]) if obj.get("input_text") is not None else None,
        quiz_answer=str(obj["quiz_answer"]).strip() if obj.get("quiz_answer") is not None else None,
        claimed_amount=claimed_amount,
        safety_flags=safety_flags,
        confidence=confidence,
        reason=str(obj.get("reason") or "")[:120],
    )
    return decision, None
