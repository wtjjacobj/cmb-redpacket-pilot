"""Stateless Single-Step Execution Runner for Kuaishou, Xueqiu, and CMB Redpacket.

Key properties:
  - Zero multi-turn image accumulation (every step sends ONLY 1 SoM frame + OCR + last 3 step summaries).
  - Deterministic SafetyGate enforced BEFORE every ADB action.
  - Stall/deadlock detection (2 consecutive identical frames -> skip/escalate).
  - Guaranteed IME restoration & single-slot phone lock via AdbDevice.session_guard().
"""

from __future__ import annotations

import datetime
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .adb_device import AdbDevice
from .llm_client import InferenceResult
from .perception import hamming_distance_hex, perceive_screenshot
from .progress import ProgressTracker, format_xueqiu_group_message
from .safety import SafetyGate
from .schemas import PerceptionFrame, StepDecision, load_playbook


_CMB_REWARD_PROOFS = (
    "恭喜您，中奖啦",
    "恭喜你，中奖啦",
    "恭喜您,中奖啦",
    "恭喜你,中奖啦",
    "中奖啦",
    "已获得现金红包",
    "获得现金红包",
)
_CMB_NO_WIN_PROOFS = ("未中奖", "很遗憾", "谢谢参与")
_CMB_PENDING_BUTTON_EXACT = {
    "去完成",
    "去关注",
    "去浏览",
    "去阅读",
    "去分享",
    "去访问",
    "去加自选",
    "加自选",
    "去添加",
    "去评论",
    "去留言",
    "去讨论",
    "去聊聊",
    "点我聊聊",
    "去体验",
    "去参与",
    "去看看",
    "去发帖",
    "去发表",
    "去打卡",
    "去预约",
    "预约直播",
    "去观看",
    "去回看",
    "立即关注",
    "立即参与",
    "0/1",
    "0/2",
    "0/3",
}
_CMB_TEXT_DRAW_HINTS = (
    "立即抽奖",
    "我要抽奖",
    "点击抽奖",
    "去抽奖",
    "点我抽奖",
    "参与抽奖",
    "立即开奖",
    "抽现金红包",
    "立即抽红包",
    "开始翻牌",
)
_CMB_COMMENT_TEXT = "Following this fund closely and staying disciplined with long-term diversified allocation through market cycles."
_CMB_COMMENT_PLACEHOLDERS = (
    "分享你的看法",
    "享你的看法",
    "你的看法",
    "看法吧",
    "说说你的看法",
    "说点什么",
    "发表评论",
    "写评论",
    "留下你的",
)
_CMB_PENDING_SUFFIXES = ("分享", "阅读", "预约", "留言", "评论", "发帖", "发表", "讨论", "自选", "关注", "浏览", "访问", "观看", "回看", "打卡", "完成")


def _cmb_has_pending_task(frame: PerceptionFrame, ocr_full: str) -> bool:
    if any(k in ocr_full for k in ("请先完成", "登录后参与", "累计完成 0/", "累计完成0/")):
        return True
    for el in frame.elements:
        txt = re.sub(r"[\s()（）【】\[\]<>《》·•①②③④⑤]+", "", el.text or "")
        if not txt or "已完成" in txt or "已关注" in txt or "已预约" in txt or "已参与" in txt or "取消" in txt:
            continue
        if txt in _CMB_PENDING_BUTTON_EXACT:
            # Right-column task action button or explicit pending CTA
            if el.center_norm[0] >= 500 or txt in ("点我聊聊", "去分享", "去关注", "去浏览", "去阅读", "去访问", "去评论", "去留言", "去发帖", "去预约", "去完成"):
                return True
        if len(txt) <= 6 and any(txt.startswith(p) for p in ("去完成", "去关注", "去浏览", "去阅读", "去分享", "去访问", "去评论", "去留言", "去讨论", "去发帖", "去预约", "去观看", "去加自选", "点我聊聊")):
            return True
        if el.center_norm[0] >= 650 and not el.is_grayed_out and 2 <= len(txt) <= 4 and any(txt.endswith(s) for s in _CMB_PENDING_SUFFIXES):
            return True
    return False


def _cmb_find_sync_checkbox(frame: PerceptionFrame) -> Optional[tuple[int, int, bool]]:
    """Locate the '同步到动态' checkbox on CMB discussion composer and check if it is currently checked.

    Returns (norm_x, norm_y, is_checked), or None if '同步到动态' is not present.
    """
    el_sync = next(
        (e for e in frame.elements if e.source == "ocr" and "同步到动态" in (e.text or "")),
        None,
    ) or next((e for e in frame.elements if "同步到动态" in (e.text or "")), None)
    if el_sync is None:
        return None

    # Prefer a dedicated small UI/accessibility checkbox node on the same row to the left
    cb_ui = next(
        (
            e
            for e in frame.elements
            if e.source != "ocr"
            and abs(e.center_norm[1] - el_sync.center_norm[1]) <= 25
            and 15 <= e.center_norm[0] <= 120
            and (e.bbox_px[2] - e.bbox_px[0]) <= max(24, int(round(frame.width * 0.14)))
        ),
        None,
    )
    if cb_ui is not None:
        cb_x_px, cb_y_px = cb_ui.center_px
        cb_norm_x, cb_norm_y = cb_ui.center_norm
    else:
        row_h = max(16, el_sync.bbox_px[3] - el_sync.bbox_px[1])
        if el_sync.bbox_px[0] <= frame.width * 0.08:
            # OCR merged checkbox glyph into text (e.g. 'v 同步到动态' or '区 同步到动态')
            cb_x_px = el_sync.bbox_px[0] + max(10, int(round(row_h * 0.5)))
        else:
            # Text-only box starting to the right of the checkbox square
            cb_x_px = max(16, el_sync.bbox_px[0] - max(16, int(round(frame.width * 0.045))))
        cb_y_px = el_sync.center_px[1]
        cb_norm_x = max(15, min(200, int(round(cb_x_px * 1000.0 / max(1, frame.width)))))
        cb_norm_y = el_sync.center_norm[1]

    # Pixel check: filled checked box has ~75-90% dark pixels; hollow unchecked box has <18%
    is_checked = True
    img_p = Path(frame.image_path) if frame.image_path else None
    if img_p is not None and img_p.exists():
        try:
            from PIL import Image

            with Image.open(img_p) as im:
                gray = im.convert("L")
                sx = gray.width / float(max(1, frame.width))
                sy = gray.height / float(max(1, frame.height))
                gx = int(round(cb_x_px * sx))
                gy = int(round(cb_y_px * sy))
                r = max(6, int(round(gray.width * 0.015)))
                x1 = max(0, gx - r)
                y1 = max(0, gy - r)
                x2 = min(gray.width, gx + r)
                y2 = min(gray.height, gy + r)
                if x2 > x1 and y2 > y1:
                    crop = gray.crop((x1, y1, x2, y2))
                    pix = crop.tobytes()
                    dark_ratio = sum(1 for v in pix if v < 180) / float(max(1, len(pix)))
                    is_checked = dark_ratio >= 0.25
        except Exception:
            is_checked = True

    return cb_norm_x, cb_norm_y, is_checked


def _cmb_find_article_share_xy(frame: PerceptionFrame) -> list[int]:
    """Locate the bottom-bar Share icon on CMB article pages, adapting to 3-button vs gesture nav bars."""
    el_feel = next((e for e in frame.elements if "说说你的当前感想" in (e.text or "")), None)
    row_y = el_feel.center_norm[1] if el_feel is not None else 954

    # Prefer the exact accessibility container box at the share icon column (~x=690) on the same row
    share_ui = next(
        (
            e
            for e in frame.elements
            if e.source != "ocr"
            and 635 <= e.center_norm[0] <= 745
            and abs(e.center_norm[1] - row_y) <= 35
            and (e.bbox_px[2] - e.bbox_px[0]) <= max(40, int(round(frame.width * 0.22)))
        ),
        None,
    )
    if share_ui is not None:
        return [share_ui.center_norm[0], share_ui.center_norm[1]]
    return [690, row_y]


def _cmb_find_text_draw_button(frame: PerceptionFrame):
    for el in frame.elements:
        if el.is_grayed_out:
            continue
        txt = (el.text or "").strip()
        if not txt or len(txt) > 8 or "完成任务" in txt or "以下任务" in txt:
            continue
        if any(k in txt for k in _CMB_TEXT_DRAW_HINTS):
            return el
    return None


def extract_cmb_reward_amount(ocr_text: str) -> Optional[float]:
    """Extract actual claimed CMB cash amount while ignoring promo prize pools like '抽至高188元'."""
    if not ocr_text:
        return None
    cleaned_lines = [
        ln
        for ln in ocr_text.splitlines()
        if not any(k in ln for k in ("至高", "最高", "瓜分", "奖池", "满", "膨胀"))
    ]
    cleaned = "\n".join(cleaned_lines)
    patterns = (
        r"(?<!\d)(\d+(?:\.\d{1,2})?)\s*元\s*现金红包",
        r"现金红包\s*(\d+(?:\.\d{1,2})?)\s*元",
        r"(?<!\d)(\d+(?:\.\d{1,2})?)\s*元\s*(?:红包|现金)",
        r"(?:获得|中得|领取)\s*(\d+(?:\.\d{1,2})?)\s*元",
    )
    for pat in patterns:
        for m in re.finditer(pat, cleaned):
            try:
                val = float(m.group(1))
            except ValueError:
                continue
            if 0.0 < val < 50.0:
                return round(val, 2)
    return None


def detect_cmb_l0_decision(
    frame: PerceptionFrame,
    recent_steps: list[str],
    state: dict,
) -> tuple[Optional[StepDecision], Optional[str]]:
    """Deterministic zero-token rules for verified CMB activity flows."""
    ocr_full = frame.full_ocr_text or ""

    # 0. Loading skeleton / spinner screen -> wait up to 2 steps before acting
    is_loading_screen = (
        any(k in ocr_full for k in ("正在加载", "加载中"))
        and not any(k in ocr_full for k in ("恭喜您", "恭喜你", "中奖啦", "活动规则", "我要抽奖", "立即抽奖"))
        and not any((e.text or "").strip() in ("加自选", "取消自选", "发布") for e in frame.elements)
    )
    if is_loading_screen and state.get("cmb_loading_waits", 0) < 2:
        state["cmb_loading_waits"] = state.get("cmb_loading_waits", 0) + 1
        return (
            StepDecision(
                domain="cmb",
                page_state="loading",
                action="wait",
                confidence=1.0,
                reason="L0 加载护栏：页面仍在加载中，等待渲染完成后再操作",
            ),
            "l0_cmb_loading_wait",
        )
    state["cmb_loading_waits"] = 0

    # 0.4. Guard: exited all the way back to CMB main 5-tab home screen ('首页/社区/财富/生活/我的')
    if (
        "首页" in ocr_full
        and "财富" in ocr_full
        and "我的" in ocr_full
        and ("社区" in ocr_full or "生活" in ocr_full)
        and not any(k in ocr_full for k in ("完成任务", "活动规则", "抽奖", "抽福利", "抽红包", "去完成"))
    ):
        return (
            StepDecision(
                domain="cmb",
                page_state="cmb_main_home",
                action="skip_item",
                confidence=1.0,
                reason="L0 护栏：已退回招行主界面（首页/财富/我的），安全结束本条活动继续下一条",
            ),
            "l0_cmb_exited_to_home",
        )

    # 0.5. Accidental CMB '猜走势' modal in fund discussion -> close immediately
    if "猜走势" in ocr_full and ("今日您觉得近期走势如何" in ocr_full or "请先预测并给出理由" in ocr_full):
        return (
            StepDecision(
                domain="cmb",
                page_state="cmb_modal_dismiss",
                action="back",
                confidence=1.0,
                reason="L0 纠偏：误入讨论区「猜走势」弹窗，自动返回退出",
            ),
            "l0_cmb_close_guess_trend",
        )

    # 0.6. Accidental CMB '参与记录 / 领取记录' empty history subpage -> go back to activity page immediately
    if any(k in ocr_full for k in ("目前您还未领取奖品", "暂无参与记录", "暂无获奖记录", "暂无领取记录")):
        return (
            StepDecision(
                domain="cmb",
                page_state="cmb_modal_dismiss",
                action="back",
                confidence=1.0,
                reason="L0 纠偏：误入空参与记录页，自动返回活动主页面完成抽奖",
            ),
            "l0_cmb_back_from_empty_history",
        )

    # 0.7. CMB watchlist capacity full toast ('TDJA038 - 满啦满啦！您的关注基金已到上限...') -> skip cleanly
    if any(k in ocr_full for k in ("关注基金已到上限", "已到上限", "请先删减已关注基金", "满啦满啦")) and any(
        k in ocr_full for k in ("关注基金", "自选", "删减")
    ):
        return (
            StepDecision(
                domain="cmb",
                page_state="cmb_watchlist_full",
                action="skip_item",
                confidence=1.0,
                reason="L0 护栏：招行自选基金数量已达上限（请先在招行App删减部分自选基金），跳过本条加自选活动",
            ),
            "l0_cmb_watchlist_full",
        )

    # 1. Inflate modal -> always pick '放弃膨胀' (never '我要膨胀红包')
    if "放弃膨胀" in ocr_full:
        el_ab = next((e for e in frame.elements if "放弃膨胀" in e.text), None)
        if el_ab is not None:
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_inflate_choice",
                    action="tap_id",
                    target_id=el_ab.id,
                    confidence=1.0,
                    reason="L0 膨胀陷阱直避：点击放弃膨胀领取基础现金红包",
                ),
                "l0_cmb_abandon_inflate",
            )

    # 2. Reward popup -> immediately finish & record claimed amount (zero tokens, avoids tapping 立即查看)
    if any(k in ocr_full for k in _CMB_REWARD_PROOFS) or ("恭喜" in ocr_full and "现金红包" in ocr_full):
        amt = extract_cmb_reward_amount(ocr_full)
        return (
            StepDecision(
                domain="cmb",
                page_state="cmb_reward_claimed",
                action="finish_subtask",
                claimed_amount=amt,
                confidence=1.0,
                reason=f"L0 中奖终态确认：已中奖{f' {amt:.2f}元现金红包' if amt else ''}，安全结束不点立即查看",
            ),
            "l0_cmb_reward_claimed",
        )

    # 3. Explicit non-winning draw result popup -> finish cleanly
    if any(k in ocr_full for k in _CMB_NO_WIN_PROOFS) and "请先完成" not in ocr_full:
        return (
            StepDecision(
                domain="cmb",
                page_state="cmb_reward_claimed",
                action="finish_subtask",
                claimed_amount=0.0,
                confidence=1.0,
                reason="L0 开奖终态确认：未中奖/谢谢参与，安全结束",
            ),
            "l0_cmb_no_win",
        )

    # 4. WeChat share return -> tap '返回招商银行'
    if "返回招商银行" in ocr_full:
        el_ret = next((e for e in frame.elements if "返回招商银行" in e.text), None)
        return (
            StepDecision(
                domain="cmb",
                page_state="cmb_share_return",
                action="tap_id" if el_ret else "back",
                target_id=el_ret.id if el_ret else None,
                confidence=1.0,
                reason="L0 分享闭环：点击返回招商银行继续抽奖",
            ),
            "l0_cmb_share_return",
        )

    # 5. WeChat forward confirm dialog -> tap '发送'
    if "发送给" in ocr_full and "文件传输助手" in ocr_full:
        el_send = next((e for e in frame.elements if e.text.strip() == "发送"), None)
        if el_send is not None:
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_share_wechat",
                    action="tap_id",
                    target_id=el_send.id,
                    confidence=1.0,
                    reason="L0 分享闭环：微信转发确认点击发送",
                ),
                "l0_cmb_share_wechat_send",
            )

    # 6. WeChat picker -> tap '文件传输助手'
    if "选择一个聊天" in ocr_full and "文件传输助手" in ocr_full:
        el_ft = next((e for e in frame.elements if "文件传输助手" in e.text), None)
        if el_ft is not None:
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_share_wechat",
                    action="tap_id",
                    target_id=el_ft.id,
                    confidence=1.0,
                    reason="L0 分享闭环：微信转发选择文件传输助手",
                ),
                "l0_cmb_share_filehelper",
            )

    # 7. CMB share sheet -> tap blue '个人主页' icon 75px above OCR label (verified live)
    is_share_sheet = any(k in ocr_full for k in ("分享海报", "微信好友", "朋友圈"))
    if is_share_sheet and "个人主页" in ocr_full:
        ocr_hp = next(
            (e for e in frame.elements if e.source == "ocr" and "个人主页" in e.text and e.center_norm[1] > 450),
            None,
        )
        el_hp = ocr_hp or next((e for e in frame.elements if "个人主页" in e.text and e.center_norm[1] > 450), None)
        if el_hp is not None:
            icon_offset = max(20, int(round(frame.height * 0.031)))
            icon_y_px = max(0, el_hp.bbox_px[1] - icon_offset)
            norm_y = max(0, min(999, int(round(icon_y_px * 1000.0 / max(1, frame.height)))))
            state["cmb_share_clicked_homepage"] = True
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_share_sheet",
                    action="tap_norm",
                    norm_xy=[el_hp.center_norm[0], norm_y],
                    confidence=1.0,
                    reason="L0 分享闭环：精准点击分享面板「个人主页」蓝色图标",
                ),
                "l0_cmb_share_homepage",
            )

    # 8. Returned to article OR fund short-video after tapping '个人主页' -> auto back to activity page
    if (
        state.get("cmb_share_clicked_homepage")
        and not is_share_sheet
        and (
            "说说你的当前感想" in ocr_full
            or ("分享" in ocr_full and not any(k in ocr_full for k in ("完成任务", "活动规则", "抽至高", "参与记录", "领取记录")))
        )
    ):
        state["cmb_share_clicked_homepage"] = False
        state["cmb_video_shared"] = False
        state["cmb_egg_tapped"] = False
        state["cmb_scroll_top_tries"] = 0
        return (
            StepDecision(
                domain="cmb",
                page_state="cmb_article_share",
                action="back",
                confidence=1.0,
                reason="L0 分享闭环：个人主页分享完成，自动返回招行活动页",
            ),
            "l0_cmb_share_post_back",
        )

    # 8.4. CMB topic/discussion landing page -> tap '我也来说两句' directly to open composer (never tap '猜走势'!)
    if (
        "我也来说两句" in ocr_full
        and not state.get("cmb_comment_published")
        and not any(k in ocr_full for k in ("完成任务抽", "完成下方任务", "完成以下任务", "活动规则"))
    ):
        el_say = next((e for e in frame.elements if "我也来说两句" in e.text and e.center_norm[1] >= 800), None)
        if el_say is not None:
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_discussion_page",
                    action="tap_id",
                    target_id=el_say.id,
                    confidence=1.0,
                    reason="L0 评论闭环：在话题/讨论页直点底栏「我也来说两句」打开评论框",
                ),
                "l0_cmb_open_comment_box",
            )

    # 8.5. CMB discussion / post / article comment composer -> cursor-resilient type, focus/clip fallback, uncheck sync, publish, back
    has_comment_placeholder = any(k in ocr_full for k in _CMB_COMMENT_PLACEHOLDERS)
    is_full_composer = (
        "发布" in ocr_full
        and (
            "同步到动态" in ocr_full
            or "添加话题" in ocr_full
            or "添加圈子" in ocr_full
            or (("讨论" in ocr_full or "评论" in ocr_full or "话题" in ocr_full) and has_comment_placeholder)
        )
    )
    is_inline_article_composer = (
        ("发送" in ocr_full or "发布" in ocr_full)
        and (has_comment_placeholder or (state.get("cmb_comment_typed") and not state.get("cmb_comment_published")))
        and not any(k in ocr_full for k in ("完成任务", "完成指定任务", "完成下方任务", "完成以下任务", "活动规则", "微信好友", "分享海报"))
    )
    is_comment_composer = is_full_composer or is_inline_article_composer

    if is_comment_composer and (has_comment_placeholder or not state.get("cmb_comment_typed")):
        tries = int(state.get("cmb_comment_type_tries", 0))
        if not state.get("cmb_comment_typed"):
            state["cmb_comment_type_tries"] = tries + 1
            state["cmb_comment_typed"] = True
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_discussion_input",
                    action="input_text",
                    input_text=_CMB_COMMENT_TEXT,
                    confidence=1.0,
                    reason="L0 评论/发帖闭环：写入 80+ 字合规观点（第 1 次尝试）",
                ),
                "l0_cmb_comment_type",
            )
        # Placeholder is STILL visible after previous input_text -> try IME clipboard suggestion chip first!
        if not state.get("cmb_comment_clip_tapped"):
            clip_prefixes = [
                p
                for p in (
                    state.get("cmb_last_comment_prefix") or "",
                    "已关注该基金",
                    "一直在关注",
                    "认真看了这只",
                    "最近一直在",
                    "已关注并加入",
                )
                if p
            ]
            el_clip = next(
                (
                    e
                    for e in frame.elements
                    if e.center_norm[1] >= 480 and any(p in (e.text or "") for p in clip_prefixes)
                ),
                None,
            )
            if el_clip is not None:
                state["cmb_comment_clip_tapped"] = True
                return (
                    StepDecision(
                        domain="cmb",
                        page_state="cmb_discussion_input",
                        action="tap_id",
                        target_id=el_clip.id,
                        confidence=1.0,
                        reason=f"L0 评论/发帖闭环：点击输入法剪贴板候选 [{el_clip.id}] 一键粘贴合规观点",
                    ),
                    "l0_cmb_comment_tap_clip",
                )
        # Next, tap the placeholder box directly to force editor focus & bring up keyboard/clipboard chip
        if not state.get("cmb_comment_focused"):
            el_ph = next(
                (e for e in frame.elements if any(k in (e.text or "") for k in _CMB_COMMENT_PLACEHOLDERS)),
                None,
            )
            if el_ph is not None:
                state["cmb_comment_focused"] = True
                return (
                    StepDecision(
                        domain="cmb",
                        page_state="cmb_discussion_input",
                        action="tap_id",
                        target_id=el_ph.id,
                        confidence=1.0,
                        reason=f"L0 评论/发帖闭环：点击输入框占位符 [{el_ph.id}] 激活焦点与输入法",
                    ),
                    "l0_cmb_comment_focus",
                )
        if tries < 2:
            state["cmb_comment_type_tries"] = tries + 1
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_discussion_input",
                    action="input_text",
                    input_text=_CMB_COMMENT_TEXT,
                    confidence=1.0,
                    reason=f"L0 评论/发帖闭环：聚焦后重试写入合规观点（第 {tries + 1} 次尝试）",
                ),
                "l0_cmb_comment_type",
            )
        # Input failed after focus + retry -> exit composer cleanly instead of stalling on disabled '发布'
        state["cmb_comment_typed"] = False
        state["cmb_comment_type_tries"] = 0
        state["cmb_comment_focused"] = False
        state["cmb_comment_clip_tapped"] = False
        state["cmb_comment_sync_unchecked"] = False
        state["cmb_comment_published"] = False
        return (
            StepDecision(
                domain="cmb",
                page_state="cmb_discussion_input_failed",
                action="back",
                confidence=0.95,
                reason="L0 评论/发帖闭环：输入框聚焦重试后仍未写入成功，退出编辑页防死循环",
            ),
            "l0_cmb_comment_input_abort",
        )
    if (
        is_comment_composer
        and not has_comment_placeholder
        and not state.get("cmb_comment_published")
    ):
        # Uncheck '同步到动态' before publishing so comments don't spam the user's feed
        if "同步到动态" in ocr_full and not state.get("cmb_comment_sync_unchecked"):
            state["cmb_comment_sync_unchecked"] = True
            cb = _cmb_find_sync_checkbox(frame)
            if cb is not None and cb[2]:
                return (
                    StepDecision(
                        domain="cmb",
                        page_state="cmb_discussion_uncheck_sync",
                        action="tap_norm",
                        norm_xy=[cb[0], cb[1]],
                        confidence=1.0,
                        reason="L0 评论闭环：取消勾选「同步到动态」，避免刷屏个人动态",
                    ),
                    "l0_cmb_comment_uncheck_sync",
                )
        el_pub = (
            next((e for e in frame.elements if e.text.strip() in ("发布", "发送") and e.center_norm[1] < 220), None)
            or next((e for e in frame.elements if e.text.strip() in ("发布", "发送") and e.center_norm[0] >= 700), None)
            or next((e for e in frame.elements if e.text.strip() in ("发布", "发送")), None)
        )
        if el_pub is not None:
            state["cmb_comment_published"] = True
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_discussion_input",
                    action="tap_id",
                    target_id=el_pub.id,
                    confidence=1.0,
                    reason=f"L0 评论/发帖闭环：已确认写入正文，点击 [{el_pub.id}] {el_pub.text.strip()}",
                ),
                "l0_cmb_comment_publish",
            )
    if (
        state.get("cmb_comment_published")
        and not is_full_composer
        and "添加话题" not in ocr_full
        and "同步到动态" not in ocr_full
        and not any(k in ocr_full for k in ("完成任务", "完成指定任务", "完成下方任务", "完成以下任务", "参与抽奖", "抽至高", "参与记录", "领取记录", "活动规则"))
    ):
        state["cmb_comment_typed"] = False
        state["cmb_comment_type_tries"] = 0
        state["cmb_comment_focused"] = False
        state["cmb_comment_clip_tapped"] = False
        state["cmb_comment_sync_unchecked"] = False
        state["cmb_comment_published"] = False
        state["cmb_active_task_kind"] = ""
        state["cmb_egg_tapped"] = False
        state["cmb_scroll_top_tries"] = 0
        return (
            StepDecision(
                domain="cmb",
                page_state="cmb_discussion_submitted",
                action="back",
                confidence=1.0,
                reason="L0 评论/发帖闭环：内容已发布，自动返回招行活动页",
            ),
            "l0_cmb_comment_back",
        )

    # 8.7. CMB livestream reservation / watch / replay subpage closed loop ('去预约' / '预约直播')
    is_live_subpage = (
        not is_share_sheet
        and not any(k in ocr_full for k in ("活动规则", "完成任务抽", "完成下方任务", "完成以下任务", "做任务抽", "最新净值", "业绩走势", "购买费率"))
        and (
            state.get("cmb_active_task_kind") == "livestream"
            or any(k in ocr_full for k in ("立即预约", "预约直播", "已预约", "预约成功", "开播提醒", "直播预告", "直播回放"))
        )
        and any(k in ocr_full for k in ("直播", "预约", "开播", "回放", "观看", "热度"))
    )
    if is_live_subpage:
        already_reserved = any(k in ocr_full for k in ("已预约", "预约成功", "取消预约"))
        if not already_reserved and not state.get("cmb_live_reserved"):
            el_res = next(
                (
                    e
                    for e in frame.elements
                    if not e.is_grayed_out
                    and re.sub(r"[\s()（）【】\[\]]+", "", e.text or "")
                    in ("预约", "立即预约", "预约直播", "一键预约", "预约提醒", "免费预约", "预约观看")
                ),
                None,
            )
            if el_res is not None:
                state["cmb_live_reserved"] = True
                return (
                    StepDecision(
                        domain="cmb",
                        page_state="cmb_livestream_reserve",
                        action="tap_id",
                        target_id=el_res.id,
                        confidence=1.0,
                        reason=f"L0 直播预约闭环：点击 [{el_res.id}] {el_res.text} 完成预约直播",
                    ),
                    "l0_cmb_live_reserve",
                )
        if not already_reserved and not state.get("cmb_live_reserved") and not state.get("cmb_live_waited"):
            state["cmb_live_waited"] = True
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_livestream_watch",
                    action="wait",
                    confidence=1.0,
                    reason="L0 直播观看闭环：在直播/回放页短暂停留完成观看任务",
                ),
                "l0_cmb_live_wait",
            )
        state["cmb_live_reserved"] = False
        state["cmb_live_waited"] = False
        state["cmb_active_task_kind"] = ""
        state["cmb_egg_tapped"] = False
        state["cmb_scroll_top_tries"] = 0
        return (
            StepDecision(
                domain="cmb",
                page_state="cmb_livestream_done",
                action="back",
                confidence=1.0,
                reason="L0 直播闭环：预约/观看完成，自动返回招行活动页",
            ),
            "l0_cmb_live_back",
        )

    # 8.8. CMB in-app fund short-video subpage -> tap '分享' if present (covers BOTH 分享热点视频 & 浏览视频!), else wait then back
    is_cmb_video = (
        (
            "#基金经理说" in ocr_full
            or (
                ("市场有风险" in ocr_full or "基金有风险" in ocr_full or "本材料不构成个股推荐" in ocr_full)
                and "分享" in ocr_full
            )
        )
        and not is_share_sheet
        and not any(k in ocr_full for k in ("活动规则", "完成任务", "抽至高", "参与记录", "领取记录", "最新净值", "业绩走势", "说说你的当前感想"))
    )
    if is_cmb_video:
        el_vshare = next((e for e in frame.elements if e.text.strip() == "分享"), None)
        if el_vshare is not None and not state.get("cmb_video_shared"):
            state["cmb_video_shared"] = True
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_video_task",
                    action="tap_id",
                    target_id=el_vshare.id,
                    confidence=1.0,
                    reason=f"L0 视频分享闭环：点击招行短视频页 [{el_vshare.id}] 分享按钮",
                ),
                "l0_cmb_video_tap_share",
            )
        if not state.get("cmb_video_waited") and not state.get("cmb_video_shared"):
            state["cmb_video_waited"] = True
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_video_task",
                    action="wait",
                    confidence=1.0,
                    reason="L0 视频任务闭环：招行基金短视频页短暂停留完成浏览",
                ),
                "l0_cmb_video_wait",
            )
        state["cmb_video_waited"] = False
        state["cmb_video_shared"] = False
        state["cmb_egg_tapped"] = False
        state["cmb_scroll_top_tries"] = 0
        return (
            StepDecision(
                domain="cmb",
                page_state="cmb_video_task",
                action="back",
                confidence=1.0,
                reason="L0 视频任务闭环：浏览/分享完成，返回招行活动页",
            ),
            "l0_cmb_video_back",
        )

    # 9. Entered CMB article page ('说说你的当前感想') -> branch accurately by active task kind!
    if "说说你的当前感想" in ocr_full and not is_share_sheet:
        active_kind = state.get("cmb_active_task_kind", "")
        if active_kind == "comment" and not state.get("cmb_comment_published"):
            el_feel = next((e for e in frame.elements if "说说你的当前感想" in (e.text or "")), None)
            if el_feel is not None:
                return (
                    StepDecision(
                        domain="cmb",
                        page_state="cmb_article_comment",
                        action="tap_id",
                        target_id=el_feel.id,
                        confidence=1.0,
                        reason="L0 文章评论闭环：点击底栏「说说你的当前感想」打开评论输入框",
                    ),
                    "l0_cmb_article_open_comment",
                )
        elif active_kind == "visit":
            if not state.get("cmb_article_visited"):
                state["cmb_article_visited"] = True
                return (
                    StepDecision(
                        domain="cmb",
                        page_state="cmb_article_visit",
                        action="swipe",
                        swipe_dir="up",
                        confidence=1.0,
                        reason="L0 阅读闭环：在指定文章页轻微上滑完成阅读浏览",
                    ),
                    "l0_cmb_article_visit_scroll",
                )
            state["cmb_article_visited"] = False
            state["cmb_active_task_kind"] = ""
            state["cmb_egg_tapped"] = False
            state["cmb_scroll_top_tries"] = 0
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_article_visit",
                    action="back",
                    confidence=1.0,
                    reason="L0 阅读闭环：文章阅读完成，自动返回招行活动页",
                ),
                "l0_cmb_article_visit_back",
            )
        elif not state.get("cmb_share_opened") and not state.get("cmb_share_clicked_homepage"):
            state["cmb_share_opened"] = True
            share_xy = _cmb_find_article_share_xy(frame)
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_article_share",
                    action="tap_norm",
                    norm_xy=share_xy,
                    confidence=1.0,
                    reason=f"L0 分享闭环：自适应底栏高度点击招行文章页分享图标 {share_xy}",
                ),
                "l0_cmb_tap_share_icon",
            )

    # 9.2. CMB fund detail page -> deterministic zero-token '加自选' / '自选' (or re-toggle '取消自选')
    is_fund_detail = (
        any(k in ocr_full for k in ("业绩走势", "单位净值", "近1年涨跌幅", "购买费率", "历史业绩", "基金档案"))
        and not any(k in ocr_full for k in ("完成任务", "活动规则", "添加自选成功", "确认购买", "立即购买"))
    )
    if is_fund_detail and "取消自选" in ocr_full and not state.get("cmb_fund_retoggled"):
        el_confirm = next((e for e in frame.elements if (e.text or "").strip() in ("确定", "确认", "确认取消")), None)
        if el_confirm is not None and any(k in ocr_full for k in ("是否取消", "确定取消", "取消关注")):
            state["cmb_fund_retoggled"] = True
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_fund_detail_selected",
                    action="tap_id",
                    target_id=el_confirm.id,
                    confidence=1.0,
                    reason="L0 加自选闭环：确认取消旧自选以便重新加自选点亮任务",
                ),
                "l0_cmb_fund_confirm_unwatch",
            )
        el_unwl = next(
            (e for e in frame.elements if "取消自选" in (e.text or "") and e.center_norm[1] >= 840 and e.center_norm[0] <= 600),
            None,
        )
        if el_unwl is not None:
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_fund_detail_selected",
                    action="tap_id",
                    target_id=el_unwl.id,
                    confidence=1.0,
                    reason="L0 加自选闭环：基金已在自选中，先点取消自选再重加点亮任务",
                ),
                "l0_cmb_fund_unwatch",
            )
    if is_fund_detail and "取消自选" not in ocr_full and not state.get("cmb_fund_watchlist_tapped"):
        el_wl = next(
            (
                e
                for e in frame.elements
                if (e.text or "").strip() in ("加自选", "自选") and e.center_norm[1] >= 840 and e.center_norm[0] <= 600
            ),
            None,
        )
        if el_wl is not None:
            state["cmb_fund_watchlist_tapped"] = True
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_fund_detail_unselected",
                    action="tap_id",
                    target_id=el_wl.id,
                    confidence=1.0,
                    reason=f"L0 加自选闭环：在基金详情页底栏直点 [{el_wl.id}] {el_wl.text}",
                ),
                "l0_cmb_fund_add_watchlist",
            )

    # 9.3. CMB fund detail page -> '添加自选成功' (tolerant of toast OCR overlap) or newly toggled '取消自选' -> auto-back!
    watchlist_toast = any(k in ocr_full for k in ("添加自选成", "已添加自选", "已加自选", "加入自选成"))
    watchlist_done_after_tap = (
        state.get("cmb_fund_watchlist_tapped")
        and is_fund_detail
        and ("取消自选" in ocr_full or "已自选" in ocr_full or "已添加" in ocr_full)
    )
    if watchlist_toast or watchlist_done_after_tap:
        state["cmb_fund_watchlist_tapped"] = False
        state["cmb_fund_retoggled"] = False
        state["cmb_accordion_expanded"] = False
        state["cmb_egg_tapped"] = False
        state["cmb_scroll_top_tries"] = 0
        return (
            StepDecision(
                domain="cmb",
                page_state="cmb_fund_detail_selected",
                action="back",
                confidence=1.0,
                reason="L0 加自选闭环：确认加自选成功，零 Token 自动返回招行活动页",
            ),
            "l0_cmb_back_after_watchlist",
        )

    # 9.5. CMB collapsible multi-choice task group ('累计完成 0/1 ⌄') -> tap right expand arrow
    if (
        not state.get("cmb_accordion_expanded")
        and "累计完成" in ocr_full
        and any(k in ocr_full for k in ("0/1", "0/2", "0/3"))
        and not any(
            (e.text or "").strip() in ("加自选", "去加自选", "去添加") and e.center_norm[0] >= 650
            for e in frame.elements
        )
    ):
        el_acc = next((e for e in frame.elements if "累计完成" in e.text), None)
        if el_acc is not None:
            state["cmb_accordion_expanded"] = True
            tap_x = min(945, el_acc.center_norm[0] + 95)
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_task_pending",
                    action="tap_norm",
                    norm_xy=[tap_x, el_acc.center_norm[1]],
                    confidence=1.0,
                    reason="L0 任务展开：点击「累计完成 0/1 ⌄」展开二选一子任务列表",
                ),
                "l0_cmb_expand_accordion",
            )

    # 9.8. CMB activity page -> deterministic zero-token tap on right-column pending task button!
    is_activity_page = (
        any(
            k in ocr_full
            for k in (
                "完成任务",
                "完成指定任务",
                "完成下方任务",
                "完成以下任务",
                "做任务抽",
                "参与抽奖",
                "瓜分",
                "基金有风险",
                "参与记录",
                "领取记录",
                "抽至高",
                "活动规则",
            )
        )
        or ("参与" in ocr_full and "记录" in ocr_full)
    )
    is_subpage = any(k in ocr_full for k in ("最新净值", "业绩走势", "购买费率", "说说你的当前感想", "分享海报", "添加话题", "同步到动态", "我也来说两句"))
    has_terminal = any(k in ocr_full for k in ("已参与", "已抢光", "已领完", "活动已结束"))

    if is_activity_page and not is_subpage and not has_terminal:
        priority_groups = (
            ("follow", ("去关注", "立即关注"), ("关注",)),
            ("watchlist", ("加自选", "去加自选", "去添加"), ("自选",)),
            ("visit", ("去阅读", "去浏览", "去访问", "去看看"), ("阅读", "浏览", "访问")),
            ("livestream", ("去预约", "预约直播", "去观看", "去回看"), ("预约", "观看", "回看")),
            ("share", ("去分享",), ("分享",)),
            ("comment", ("去留言", "去评论", "去讨论", "去发帖", "去发表", "去聊聊", "点我聊聊"), ("留言", "评论", "发帖", "发表", "讨论")),
            ("generic", ("去完成", "去打卡"), ("打卡", "完成")),
        )
        for kind, exact_grp, fuzzy_suffixes in priority_groups:
            cand = next(
                (
                    e
                    for e in frame.elements
                    if not e.is_grayed_out
                    and e.center_norm[0] >= 650
                    and e.center_norm[1] >= 120
                    and re.sub(r"[\s()（）【】\[\]<>《》·•]+", "", e.text or "") in exact_grp
                ),
                None,
            ) or next(
                (
                    e
                    for e in frame.elements
                    if not e.is_grayed_out
                    and e.center_norm[0] >= 650
                    and e.center_norm[1] >= 120
                    and (
                        lambda t: 2 <= len(t) <= 4
                        and "已" not in t
                        and "取消" not in t
                        and any(t.endswith(s) for s in fuzzy_suffixes)
                    )(re.sub(r"[\s()（）【】\[\]<>《》·•]+", "", e.text or ""))
                ),
                None,
            )
            if cand is not None:
                # Reset per-subpage flags and record exact task intent before entering subpage
                state["cmb_active_task_kind"] = kind
                state["cmb_fund_watchlist_tapped"] = False
                state["cmb_share_opened"] = False
                state["cmb_share_clicked_homepage"] = False
                state["cmb_article_visited"] = False
                state["cmb_live_reserved"] = False
                state["cmb_live_waited"] = False
                state["cmb_comment_typed"] = False
                state["cmb_comment_type_tries"] = 0
                state["cmb_comment_focused"] = False
                state["cmb_comment_clip_tapped"] = False
                state["cmb_comment_sync_unchecked"] = False
                state["cmb_comment_published"] = False
                state["cmb_egg_tapped"] = False
                state["cmb_scroll_top_tries"] = 0
                return (
                    StepDecision(
                        domain="cmb",
                        page_state="cmb_task_pending",
                        action="tap_id",
                        target_id=cand.id,
                        confidence=1.0,
                        reason=f"L0 任务直击({kind})：精准点击右侧未完成任务按钮 [{cand.id}] {cand.text}",
                    ),
                    "l0_cmb_tap_pending_task",
                )

    # 10. Unlocked CMB draw page -> tap explicit text draw CTA first, else scroll to top / tap center golden egg
    has_completed_row = ("已完成" in ocr_full) or any(k in ocr_full for k in ("1/1", "2/2", "3/3"))
    has_pending = _cmb_has_pending_task(frame, ocr_full)
    text_draw_el = _cmb_find_text_draw_button(frame)

    if is_activity_page and not is_subpage and not has_pending and not has_terminal:
        if text_draw_el is not None:
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_draw_unlocked",
                    action="tap_id",
                    target_id=text_draw_el.id,
                    confidence=1.0,
                    reason=f"L0 抽奖闭环：全部任务已完成，直点亮色抽奖按钮 [{text_draw_el.id}] {text_draw_el.text}",
                ),
                "l0_cmb_tap_text_draw",
            )
        if has_completed_row and not state.get("cmb_egg_tapped"):
            at_bottom_rules = "活动规则" in ocr_full or "更多活动" in ocr_full
            top_visible = (
                any(k in ocr_full for k in ("抽至高", "参与记录", "领取记录"))
                or ("参与" in ocr_full and "记录" in ocr_full)
            )
            if (at_bottom_rules or not top_visible) and state.get("cmb_scroll_top_tries", 0) < 2:
                state["cmb_scroll_top_tries"] = state.get("cmb_scroll_top_tries", 0) + 1
                return (
                    StepDecision(
                        domain="cmb",
                        page_state="cmb_draw_unlocked",
                        action="swipe",
                        swipe_dir="down",
                        confidence=0.95,
                        reason="L0 抽奖闭环：全部任务已完成且当前偏底部，先下滑回到顶部露出主抽奖区",
                    ),
                    "l0_cmb_scroll_to_draw",
                )
            state["cmb_egg_tapped"] = True
            return (
                StepDecision(
                    domain="cmb",
                    page_state="cmb_draw_unlocked",
                    action="tap_norm",
                    norm_xy=[500, 540],
                    confidence=0.95,
                    reason="L0 抽奖闭环：全部任务已完成且无文字抽奖钮，点击中间金蛋抽奖",
                ),
                "l0_cmb_tap_golden_egg",
            )

    return None, None


@dataclass
class TaskSummary:
    domain: str
    status: str  # "completed" | "skipped" | "hard_stop" | "stalled" | "max_steps" | "dry_run" | "interrupted"
    steps_taken: int = 0
    model_calls: int = 0
    zero_token_hits: int = 0
    prompt_tokens: int = 0
    generation_tokens: int = 0
    model_elapsed_sec: float = 0.0
    task_label: str = ""
    model_id: str = ""
    run_dir: str = ""
    quiz_answers: list[str] = field(default_factory=list)
    claimed_amount: float = 0.0
    blocked_reason: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.generation_tokens


class LocalPilotRunner:
    def __init__(
        self,
        student_client: Any,
        teacher_client: Optional[Any] = None,
        safety_gate: Optional[SafetyGate] = None,
        tracker: Optional[ProgressTracker] = None,
        runtime_dir: str | Path = Path(__file__).resolve().parent.parent.parent / "runtime",
        escalate_confidence_threshold: float = 0.55,
    ):
        self.student = student_client
        self.teacher = teacher_client
        self.safety = safety_gate or SafetyGate()
        self.runtime_dir = Path(runtime_dir)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.tracker = tracker or ProgressTracker(runtime_dir=self.runtime_dir)
        self.escalate_threshold = escalate_confidence_threshold

    def run_single_frame_offline(
        self,
        image_path: str | Path,
        domain: str,
        goal: str,
        subtask: Optional[str] = None,
        activity_name: str = "",
        som_dir: Optional[Path] = None,
    ) -> tuple[StepDecision, str, dict[str, Any]]:
        """Run complete L0 -> SafetyGate -> VLM -> SafetyGate pipeline on 1 image without ADB."""
        img_p = Path(image_path)
        som_out = (som_dir or (self.runtime_dir / "som_preview")) / f"{img_p.stem}_som.jpg"
        frame = perceive_screenshot(img_p, som_out, activity_name=activity_name)

        pre = self.safety.pre_screen_check(frame, domain=domain, subtask=subtask)
        if pre.verdict in ("hard_stop", "terminal_skip") and pre.override_decision is not None:
            return pre.override_decision, f"l0_{pre.verdict}", {
                "ocr_ms": frame.ocr_elapsed_ms,
                "model_sec": 0.0,
                "prompt_tokens": 0,
                "generation_tokens": 0,
                "total_tokens": 0,
                "zero_token": True,
                "som_path": frame.som_image_path,
            }

        inf: InferenceResult = self.student.decide(frame=frame, domain=domain, goal=goal, subtask=subtask)
        used_source = "student"
        total_prompt = int(getattr(inf, "prompt_tokens", 0) or 0)
        total_gen = int(getattr(inf, "generation_tokens", 0) or 0)
        total_sec = float(getattr(inf, "elapsed_sec", 0.0) or 0.0)
        if inf.decision is None or (
            (inf.decision.action == "escalate_teacher" or inf.decision.confidence < self.escalate_threshold)
            and self.teacher is not None
        ):
            if self.teacher is not None:
                inf = self.teacher.decide(frame=frame, domain=domain, goal=goal, subtask=subtask)
                used_source = "teacher_fallback"
                total_prompt += int(getattr(inf, "prompt_tokens", 0) or 0)
                total_gen += int(getattr(inf, "generation_tokens", 0) or 0)
                total_sec += float(getattr(inf, "elapsed_sec", 0.0) or 0.0)

        if inf.decision is None:
            fallback = StepDecision(
                domain=domain,
                page_state="parse_error",
                action="hard_stop",
                safety_flags=[f"parse_error:{inf.parse_error}"],
                confidence=0.0,
                reason=f"模型输出无法解析: {inf.parse_error}",
            )
            return fallback, f"{used_source}_parse_error", {
                "ocr_ms": frame.ocr_elapsed_ms,
                "model_sec": round(total_sec, 3),
                "prompt_tokens": total_prompt,
                "generation_tokens": total_gen,
                "total_tokens": total_prompt + total_gen,
                "raw_text": inf.raw_text[:300],
                "som_path": frame.som_image_path,
            }

        post = self.safety.validate_decision(inf.decision, frame, domain=domain)
        if post.verdict != "allow" and post.override_decision is not None:
            return post.override_decision, f"safety_override_{post.verdict}", {
                "ocr_ms": frame.ocr_elapsed_ms,
                "model_sec": round(total_sec, 3),
                "prompt_tokens": total_prompt,
                "generation_tokens": total_gen,
                "total_tokens": total_prompt + total_gen,
                "original_action": inf.decision.to_dict(),
                "som_path": frame.som_image_path,
            }

        return inf.decision, used_source, {
            "ocr_ms": frame.ocr_elapsed_ms,
            "model_sec": round(total_sec, 3),
            "prompt_tokens": total_prompt,
            "generation_tokens": total_gen,
            "total_tokens": total_prompt + total_gen,
            "som_path": frame.som_image_path,
        }

    def run_domain_live(
        self,
        device: AdbDevice,
        domain: str,
        goal: str,
        subtask: Optional[str] = None,
        task_label: Optional[str] = None,
        max_steps: Optional[int] = None,
        dry_run: bool = False,
        launch_app: bool = True,
    ) -> TaskSummary:
        """Execute a single domain task on a live ADB-connected phone."""
        pb = load_playbook(domain)
        limit = max_steps or int(pb.get("max_steps", 25))
        pkg = pb.get("package")
        if launch_app and pkg:
            device.launch_app(pkg)

        run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        step_dir = self.runtime_dir / "runs" / f"{run_id}_{domain}"
        step_dir.mkdir(parents=True, exist_ok=True)
        trace_log = step_dir / "trace.jsonl"
        summary_path = step_dir / "summary.json"
        resolved_label = task_label or (f"{domain}:{subtask}" if subtask else domain)

        summary = TaskSummary(
            domain=domain,
            status="max_steps",
            task_label=resolved_label,
            run_dir=str(step_dir),
        )
        recent_steps: list[str] = []
        recent_phashes: list[str] = []
        last_phash = ""
        stall_count = 0
        cmb_state: dict = {
            "cmb_share_opened": False,
            "cmb_share_clicked_homepage": False,
            "cmb_comment_typed": False,
            "cmb_comment_sync_unchecked": False,
            "cmb_comment_published": False,
            "cmb_scroll_top_tries": 0,
            "cmb_egg_tapped": False,
        }

        try:
            for step_idx in range(1, limit + 1):
                raw_img = step_dir / f"step_{step_idx:03d}_raw.png"
                som_img = step_dir / f"step_{step_idx:03d}_som.jpg"
                for _blank_try in range(3):
                    device.screencap(raw_img)
                    ui_xml = device.dump_ui_xml()
                    activity = device.current_activity()
                    frame = perceive_screenshot(raw_img, som_img, ui_xml=ui_xml, activity_name=activity)
                    if len(frame.elements) >= 3 or len(frame.full_ocr_text.strip()) >= 12:
                        break
                    time.sleep(2.0)

                if last_phash and hamming_distance_hex(last_phash, frame.phash) <= 2:
                    stall_count += 1
                else:
                    stall_count = 0
                last_phash = frame.phash

                # Detect multi-step cycles (e.g. A->B->C->A->B->C repeating 3 times)
                cycle_hits = sum(1 for h in recent_phashes[-10:] if hamming_distance_hex(h, frame.phash) <= 2)
                recent_phashes.append(frame.phash)

                if stall_count >= 2 or cycle_hits >= 3:
                    summary.status = "stalled"
                    summary.blocked_reason = f"第{step_idx}步画面重复停滞(stall={stall_count}/cycle={cycle_hits})，防死循环停止"
                    break

                step_prompt_tokens = 0
                step_generation_tokens = 0
                step_model_sec = 0.0
                step_model_calls = 0
                step_model_id = ""
                parse_failed = False

                # 1. Pre-screen deterministic safety & fast-skip check
                pre = self.safety.pre_screen_check(frame, domain=domain, subtask=subtask)
                ocr_full = frame.full_ocr_text or ""
                cmb_l0_dec, cmb_l0_src = (
                    detect_cmb_l0_decision(frame, recent_steps, cmb_state)
                    if domain == "cmb" and pre.verdict != "hard_stop"
                    else (None, None)
                )
                if pre.verdict == "hard_stop" and pre.override_decision is not None:
                    decision = pre.override_decision
                    source = f"l0_{pre.verdict}"
                    summary.zero_token_hits += 1
                elif cmb_l0_dec is not None and cmb_l0_src is not None:
                    decision = cmb_l0_dec
                    source = cmb_l0_src
                    summary.zero_token_hits += 1
                elif pre.verdict == "terminal_skip" and pre.override_decision is not None:
                    decision = pre.override_decision
                    source = f"l0_{pre.verdict}"
                    summary.zero_token_hits += 1
                elif (
                    domain == "xueqiu"
                    and "刮奖区" in ocr_full
                    and not any(k in ocr_full for k in ("恭喜", "获得奖金", "添财奖", "未中奖", "谢谢参与", "明日再来"))
                ):
                    decision = StepDecision(
                        domain="xueqiu",
                        page_state="scratch_card",
                        action="swipe",
                        swipe_dir="scratch",
                        confidence=1.0,
                        reason="L0 确定性刮奖规则：检测到未刮开的刮奖区，执行多道滑动刮开涂层",
                    )
                    source = "l0_deterministic_scratch"
                    summary.zero_token_hits += 1
                else:
                    inf = self.student.decide(
                        frame=frame,
                        domain=domain,
                        goal=goal,
                        subtask=subtask,
                        recent_steps=recent_steps,
                    )
                    summary.model_calls += 1
                    step_model_calls += 1
                    step_prompt_tokens += int(getattr(inf, "prompt_tokens", 0) or 0)
                    step_generation_tokens += int(getattr(inf, "generation_tokens", 0) or 0)
                    step_model_sec += float(getattr(inf, "elapsed_sec", 0.0) or 0.0)
                    step_model_id = getattr(inf, "model_id", "") or step_model_id
                    source = "student"
                    if inf.decision is None and hasattr(self.student, "decide"):
                        # Retry once with thinking disabled in case CoT ran long
                        try:
                            inf = self.student.decide(
                                frame=frame,
                                domain=domain,
                                goal=goal,
                                subtask=subtask,
                                recent_steps=recent_steps,
                                force_thinking=False,
                            )
                            summary.model_calls += 1
                            step_model_calls += 1
                            step_prompt_tokens += int(getattr(inf, "prompt_tokens", 0) or 0)
                            step_generation_tokens += int(getattr(inf, "generation_tokens", 0) or 0)
                            step_model_sec += float(getattr(inf, "elapsed_sec", 0.0) or 0.0)
                            step_model_id = getattr(inf, "model_id", "") or step_model_id
                            source = "student_retry_nothink"
                        except TypeError:
                            pass
                    if inf.decision is None:
                        parse_failed = True
                        decision = StepDecision(
                            domain=domain,
                            page_state="parse_error",
                            action="hard_stop",
                            safety_flags=[f"parse_error:{inf.parse_error}"],
                            confidence=0.0,
                            reason=f"模型JSON解析失败: {inf.parse_error}",
                        )
                        source = f"{source}_parse_error"
                    else:
                        post = self.safety.validate_decision(inf.decision, frame, domain=domain)
                        if post.verdict != "allow" and post.override_decision is not None:
                            decision = post.override_decision
                            source = f"safety_{post.verdict}"
                        else:
                            decision = inf.decision

                        # Deterministic button mapping for Xueqiu 划划看 pure-icon ✓ / × buttons
                        if (
                            domain == "xueqiu"
                            and "ETF划划看" in (frame.full_ocr_text or "")
                            and "/6" in (frame.full_ocr_text or "")
                            and decision.quiz_answer in ("对", "错")
                            and decision.action in ("tap_id", "tap_norm")
                        ):
                            decision.action = "tap_norm"
                            decision.target_id = None
                            decision.norm_xy = [760, 825] if decision.quiz_answer == "对" else [240, 825]

                        # Deterministic CMB guard: never finish_subtask on fund/article subpages before returning to draw!
                        if domain == "cmb":
                            ocr_now = frame.full_ocr_text or ""
                            has_reward_proof = any(
                                k in ocr_now
                                for k in ("恭喜您", "恭喜你", "中奖啦", "已获得现金红包", "获得现金红包", "未中奖", "谢谢参与", "很遗憾", "明日再来")
                            )
                            if "添加自选成功" in ocr_now and not has_reward_proof:
                                cmb_state["cmb_egg_tapped"] = False
                                cmb_state["cmb_scroll_top_tries"] = 0
                                decision.action = "back"
                                decision.target_id = None
                                decision.reason = "L0 护栏：添加自选成功，自动返回招行活动页继续/抽奖"
                                source = "l0_cmb_back_after_watchlist"
                            elif decision.action == "finish_subtask" and not has_reward_proof:
                                is_subpage = any(k in ocr_now for k in ("最新净值", "取消自选", "业绩走势", "购买费率", "讨论区", "招财号"))
                                if is_subpage:
                                    cmb_state["cmb_egg_tapped"] = False
                                    cmb_state["cmb_scroll_top_tries"] = 0
                                    decision.action = "back"
                                    decision.target_id = None
                                    decision.reason = "L0 护栏：仍在基金/文章子页，自动返回活动页完成抽奖"
                                    source = "l0_cmb_back_from_subpage"
                            elif (
                                decision.action == "swipe"
                                and decision.swipe_dir == "up"
                                and ("活动规则" in ocr_now or "更多活动" in ocr_now)
                                and not _cmb_has_pending_task(frame, ocr_now)
                                and "已完成" in ocr_now
                            ):
                                cmb_state["cmb_egg_tapped"] = False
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

                summary.prompt_tokens += step_prompt_tokens
                summary.generation_tokens += step_generation_tokens
                summary.model_elapsed_sec = round(summary.model_elapsed_sec + step_model_sec, 3)
                if step_model_id:
                    summary.model_id = step_model_id

                summary.steps_taken = step_idx
                if decision.quiz_answer:
                    summary.quiz_answers.append(decision.quiz_answer)
                if decision.claimed_amount:
                    summary.claimed_amount = round(summary.claimed_amount + decision.claimed_amount, 2)
                    self.tracker.append_ledger(f"{domain}:{run_id}:{step_idx}", decision.claimed_amount, decision.reason)

                step_total_tokens = step_prompt_tokens + step_generation_tokens
                rec = {
                    "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                    "step": step_idx,
                    "domain": domain,
                    "subtask": subtask,
                    "task_label": resolved_label,
                    "source": source,
                    "model_id": step_model_id,
                    "model_calls": step_model_calls,
                    "prompt_tokens": step_prompt_tokens,
                    "generation_tokens": step_generation_tokens,
                    "total_tokens": step_total_tokens,
                    "model_sec": round(step_model_sec, 3),
                    "activity": activity,
                    "raw_img": str(raw_img),
                    "som_img": str(som_img),
                    "decision": decision.to_dict(),
                }
                with open(trace_log, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

                recent_steps.append(f"step{step_idx}: {decision.page_state} -> {decision.action}({decision.target_id or decision.swipe_dir or ''}) | {decision.reason}")
                tok_part = (
                    f"tok={step_prompt_tokens}+{step_generation_tokens}={step_total_tokens} {step_model_sec:.1f}s"
                    if step_model_calls > 0
                    else "tok=0"
                )
                print(
                    f"  [{resolved_label} step {step_idx:02d}/{limit}] ({source} {tok_part}) state={decision.page_state} "
                    f"action={decision.action} target={decision.target_id or decision.norm_xy or decision.swipe_dir} "
                    f"| {decision.reason}",
                    flush=True,
                )

                if parse_failed:
                    summary.status = "hard_stop"
                    summary.blocked_reason = decision.reason
                    break

                if dry_run:
                    summary.status = "dry_run"
                    summary.notes.append(f"dry_run planned: {decision.to_json()}")
                    break

                # Handle terminal/control actions
                if decision.action == "finish_subtask":
                    summary.status = "completed"
                    summary.notes.append(decision.reason)
                    break
                if decision.action == "skip_item":
                    summary.status = "skipped"
                    summary.notes.append(decision.reason)
                    break
                if decision.action == "hard_stop":
                    summary.status = "hard_stop"
                    summary.blocked_reason = decision.reason
                    break
                if decision.action == "escalate_teacher":
                    summary.status = "stalled"
                    summary.blocked_reason = f"需二线专家介入: {decision.reason}"
                    break

                # Execute whitelisted ADB action
                is_cmb_draw_tap = False
                if decision.action == "tap_id":
                    el = frame.get_element(decision.target_id)
                    if el is not None:
                        device.tap(el.center_px[0], el.center_px[1])
                        if domain == "cmb" and (
                            decision.page_state == "cmb_draw_unlocked"
                            or any(k in el.text for k in ("抽奖", "抽红包", "开红包", "翻牌"))
                        ):
                            is_cmb_draw_tap = True
                elif decision.action == "tap_norm" and decision.norm_xy:
                    tx = int(round(decision.norm_xy[0] * frame.width / 1000.0))
                    ty = int(round(decision.norm_xy[1] * frame.height / 1000.0))
                    device.tap(tx, ty)
                    if domain == "cmb" and (source == "l0_cmb_tap_golden_egg" or decision.page_state == "cmb_draw_unlocked"):
                        is_cmb_draw_tap = True
                elif decision.action == "swipe":
                    device.swipe_direction(decision.swipe_dir or "up", frame.width, frame.height)
                elif decision.action == "back":
                    device.back()
                elif decision.action == "input_text" and decision.input_text:
                    device.input_text(decision.input_text)
                elif decision.action == "wait":
                    time.sleep(2.0)

                if is_cmb_draw_tap:
                    # Wait for egg-smashing / wheel / card-flip animation to finish and show reward modal
                    time.sleep(2.8)
        except BaseException:
            if summary.status == "max_steps":
                summary.status = "interrupted"
            raise
        finally:
            summary_payload = {
                "run_id": run_id,
                "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                "domain": domain,
                "subtask": subtask,
                "task_label": resolved_label,
                "model_id": summary.model_id,
                "status": summary.status,
                "steps_taken": summary.steps_taken,
                "model_calls": summary.model_calls,
                "zero_token_hits": summary.zero_token_hits,
                "prompt_tokens": summary.prompt_tokens,
                "generation_tokens": summary.generation_tokens,
                "total_tokens": summary.total_tokens,
                "model_elapsed_sec": summary.model_elapsed_sec,
                "claimed_amount": summary.claimed_amount,
                "blocked_reason": summary.blocked_reason,
            }
            summary_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        return summary

    def record_daily_progress(self, summaries: list[TaskSummary], serial: str) -> None:
        done_parts = [f"设备 {serial}"]
        blocked_parts = []
        quiz_map: dict[str, list[str]] = {}
        tot_prompt = 0
        tot_gen = 0
        for s in summaries:
            label = s.task_label or s.domain
            tot_prompt += s.prompt_tokens
            tot_gen += s.generation_tokens
            done_parts.append(
                f"{label}={s.status}(步数{s.steps_taken}/模型{s.model_calls}/零token{s.zero_token_hits}/"
                f"tokens {s.total_tokens:,}[in {s.prompt_tokens:,}+out {s.generation_tokens:,}])"
            )
            if s.claimed_amount > 0:
                done_parts.append(f"到账{s.claimed_amount:.2f}元")
            if s.quiz_answers:
                quiz_map[label] = s.quiz_answers
            if s.blocked_reason:
                blocked_parts.append(f"{label}:{s.blocked_reason}")
        if summaries:
            done_parts.append(f"总tokens {tot_prompt + tot_gen:,}(in {tot_prompt:,}+out {tot_gen:,})")
        if quiz_map:
            done_parts.append("答案[" + format_xueqiu_group_message(quiz_map).replace("\n", " ; ") + "]")
        self.tracker.prepend_progress_entry(
            done="；".join(done_parts) + "。输入法已自动恢复。",
            next_step="按需继续未完成目录或复核停机断点。",
            blocked="；".join(blocked_parts) if blocked_parts else "无阻断。",
        )
