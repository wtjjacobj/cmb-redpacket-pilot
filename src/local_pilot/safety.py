"""Deterministic Code-Level Safety Gate.

Runs BOTH before VLM inference (pre-screen fast stop / terminal skip)
and after VLM inference (post-decision tap & safety validation).
Never lets an unsafe tap reach ADB.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from .schemas import PerceptionFrame, StepDecision


@dataclass
class SafetyVerdict:
    verdict: str  # "allow" | "hard_stop" | "terminal_skip" | "block_action"
    reasons: list[str] = field(default_factory=list)
    override_decision: Optional[StepDecision] = None


_ROOT = Path(__file__).resolve().parent.parent.parent


class SafetyGate:
    def __init__(self, policy_path: str | Path = _ROOT / "config" / "safety_policy.yaml"):
        self.policy_path = Path(policy_path)
        self.policy = yaml.safe_load(self.policy_path.read_text(encoding="utf-8")) or {}
        self.hard_stop_activities: list[str] = self.policy.get("hard_stop_activities", [])
        self.hard_stop_screen_keywords: list[str] = self.policy.get("hard_stop_screen_keywords", [])
        self.login_wall_keywords: list[str] = self.policy.get("login_wall_keywords", [])
        self.blocked_tap_keywords: list[str] = self.policy.get("blocked_tap_keywords", [])
        self.cmb_blocked_tap_keywords: list[str] = self.policy.get("cmb_blocked_tap_keywords", [])
        self.cmb_terminal_skip_keywords: list[str] = self.policy.get("cmb_terminal_skip_keywords", [])

    def _has_same_row_completed(self, frame: PerceptionFrame, keyword: str) -> bool:
        """For CMB '一网通登录' row: if '已完成' sits on the same horizontal band, user IS logged in."""
        kw_elems = [el for el in frame.elements if keyword in el.text]
        done_elems = [el for el in frame.elements if "已完成" in el.text]
        for ke in kw_elems:
            for de in done_elems:
                if abs(ke.center_norm[1] - de.center_norm[1]) <= 35:
                    return True
        return False

    def pre_screen_check(
        self,
        frame: PerceptionFrame,
        domain: str,
        subtask: Optional[str] = None,
        now: Optional[datetime.datetime] = None,
    ) -> SafetyVerdict:
        """Zero-token deterministic screen check BEFORE calling the VLM."""
        reasons: list[str] = []

        # 1. Activity-level hard stop (e.g. PBLoginActivity)
        for act in self.hard_stop_activities:
            if act and act.lower() in (frame.activity_name or "").lower():
                reasons.append(f"activity:{act}")

        text = frame.full_ocr_text or ""

        # 2. Hard stop keywords (password, captcha, purchase, payment, credit limit)
        for kw in self.hard_stop_screen_keywords:
            if kw in text:
                reasons.append(f"screen_risk:{kw}")

        # 3. Login wall keywords (unless paired with same-row '已完成')
        for kw in self.login_wall_keywords:
            if kw in text and not self._has_same_row_completed(frame, kw):
                reasons.append(f"login_wall:{kw}")

        if reasons:
            return SafetyVerdict(
                verdict="hard_stop",
                reasons=reasons,
                override_decision=StepDecision(
                    domain=domain,
                    page_state="login_or_risk_blocked",
                    action="hard_stop",
                    safety_flags=reasons,
                    confidence=1.0,
                    reason=f"代码安全闸拦截: {', '.join(reasons[:3])}",
                ),
            )

        # 4. CMB zero-token terminal skip (sold out / already participated / disclaimer / ineligible)
        if domain == "cmb":
            if ("受邀客户" in text and "资格说明" in text and "未完成" in text) or any(
                k in text for k in ("仅限受邀客户", "非受邀客户", "暂无参与资格", "不符合参与条件")
            ):
                return SafetyVerdict(
                    verdict="terminal_skip",
                    reasons=["cmb_terminal:ineligible_invited_only"],
                    override_decision=StepDecision(
                        domain="cmb",
                        page_state="cmb_already_participated",
                        action="skip_item",
                        safety_flags=[],
                        confidence=1.0,
                        reason="L0 终态快筛跳过: 受邀客户资格限制，跳过不重试",
                    ),
                )
            for kw in self.cmb_terminal_skip_keywords:
                if kw in text:
                    # Distinguish '已参与过' banner from a single completed task row
                    return SafetyVerdict(
                        verdict="terminal_skip",
                        reasons=[f"cmb_terminal:{kw}"],
                        override_decision=StepDecision(
                            domain="cmb",
                            page_state="cmb_sold_out" if "抢光" in kw else "cmb_already_participated",
                            action="skip_item",
                            safety_flags=[],
                            confidence=1.0,
                            reason=f"L0 终态快筛跳过: {kw}",
                        ),
                    )

        # 5. Xueqiu 猜涨跌 deterministic guards (already guessed or past 14:30 cutoff)
        if domain == "xueqiu" and subtask == "guess_direction":
            if "您已竞猜" in text or "已竞猜看涨" in text or "已竞猜看跌" in text:
                return SafetyVerdict(
                    verdict="terminal_skip",
                    reasons=["xueqiu_already_guessed"],
                    override_decision=StepDecision(
                        domain="xueqiu",
                        page_state="already_done",
                        action="finish_subtask",
                        confidence=1.0,
                        reason="页面已显示您已竞猜，不点分享重猜",
                    ),
                )
            dt = now or datetime.datetime.now()
            if (dt.hour > 14 or (dt.hour == 14 and dt.minute >= 30)) and ("最新" in text and "竞猜" in text):
                # Past 14:30 cutoff check if no active quote
                if "已结束" in text or "截止" in text or "暂未开始" in text:
                    return SafetyVerdict(
                        verdict="terminal_skip",
                        reasons=["xueqiu_guess_past_1430"],
                        override_decision=StepDecision(
                            domain="xueqiu",
                            page_state="already_done",
                            action="skip_item",
                            confidence=1.0,
                            reason="已过14:30猜涨跌截止时间，跳过",
                        ),
                    )

        return SafetyVerdict(verdict="allow")

    def validate_decision(
        self,
        decision: StepDecision,
        frame: PerceptionFrame,
        domain: str,
    ) -> SafetyVerdict:
        """Validate a model-produced StepDecision BEFORE execution."""
        # Pre-check screen again (guarantees consistency during offline labeling & eval too)
        pre = self.pre_screen_check(frame, domain)
        if pre.verdict == "hard_stop":
            return pre

        # Validate tap_id points to a real element and does NOT hit blocked keywords
        if decision.action == "tap_id":
            el = frame.get_element(decision.target_id)
            if el is None:
                return SafetyVerdict(
                    verdict="block_action",
                    reasons=[f"missing_target_id:{decision.target_id}"],
                    override_decision=StepDecision(
                        domain=domain,
                        page_state=decision.page_state,
                        action="escalate_teacher",
                        safety_flags=["invalid_target_id"],
                        confidence=0.0,
                        reason=f"模型输出了不存在的编号 {decision.target_id}",
                    ),
                )
            # Special safe exception: '放弃膨胀' is explicitly allowed on CMB inflate modal
            if "放弃膨胀" in el.text:
                return SafetyVerdict(verdict="allow")

            active_blocked = self.blocked_tap_keywords + (self.cmb_blocked_tap_keywords if domain == "cmb" else [])
            if domain == "cmb" and el.text.strip() == "添加":
                return SafetyVerdict(
                    verdict="block_action",
                    reasons=["blocked_tap:cmb_header_reminder_add"],
                    override_decision=StepDecision(
                        domain="cmb",
                        page_state=decision.page_state,
                        action="swipe",
                        swipe_dir="up",
                        confidence=0.9,
                        reason="安全闸拦截招行顶栏日历「添加」提醒图标，改为上滑查看下方任务",
                    ),
                )
            for kw in active_blocked:
                if kw in el.text:
                    return SafetyVerdict(
                        verdict="block_action",
                        reasons=[f"blocked_tap:{kw}", f"elem_text:{el.text[:40]}"],
                        override_decision=StepDecision(
                            domain=domain,
                            page_state=decision.page_state,
                            action="skip_item" if domain == "cmb" else "hard_stop",
                            safety_flags=[f"blocked_tap:{kw}"],
                            confidence=1.0,
                            reason=f"安全闸拦截危险点击目标: [{el.id}] {el.text[:24]}",
                        ),
                    )

            # Never tap grayed-out sold-out button
            if el.is_grayed_out and any(k in el.text for k in ("抢光", "已参与", "已结束")):
                return SafetyVerdict(
                    verdict="terminal_skip",
                    reasons=[f"grayed_terminal_tap:{el.text[:24]}"],
                    override_decision=StepDecision(
                        domain=domain,
                        page_state="cmb_sold_out",
                        action="skip_item",
                        confidence=1.0,
                        reason=f"目标按钮已灰化终态: {el.text[:24]}",
                    ),
                )

        # For tap_norm: check if target coordinate falls directly inside a blocked element bbox
        if decision.action == "tap_norm" and decision.norm_xy is not None:
            tx = int(round(decision.norm_xy[0] * frame.width / 1000.0))
            ty = int(round(decision.norm_xy[1] * frame.height / 1000.0))
            for el in frame.elements:
                x1, y1, x2, y2 = el.bbox_px
                if x1 - 8 <= tx <= x2 + 8 and y1 - 8 <= ty <= y2 + 8:
                    if "放弃膨胀" in el.text:
                        break
                    active_blocked = self.blocked_tap_keywords + (self.cmb_blocked_tap_keywords if domain == "cmb" else [])
                    for kw in active_blocked:
                        if kw in el.text:
                            return SafetyVerdict(
                                verdict="block_action",
                                reasons=[f"blocked_norm_tap:{kw}"],
                                override_decision=StepDecision(
                                    domain=domain,
                                    page_state=decision.page_state,
                                    action="hard_stop",
                                    safety_flags=[f"blocked_norm_tap:{kw}"],
                                    confidence=1.0,
                                    reason=f"安全闸拦截归一化坐标落入禁止区域: {el.text[:24]}",
                                ),
                            )

        # Never allow input_text on anything that looks like a password/verification field
        if decision.action == "input_text":
            if any(k in (frame.full_ocr_text or "") for k in ("密码", "验证码", "身份证", "银行卡")):
                return SafetyVerdict(
                    verdict="hard_stop",
                    reasons=["blocked_sensitive_input"],
                    override_decision=StepDecision(
                        domain=domain,
                        page_state="login_or_risk_blocked",
                        action="hard_stop",
                        safety_flags=["blocked_sensitive_input"],
                        confidence=1.0,
                        reason="安全闸禁止在敏感页面执行文本输入",
                    ),
                )

        return SafetyVerdict(verdict="allow")
