"""Core unit & safety tests for Local Pilot (runs offline with zero ADB/phone risk)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from local_pilot.llm_client import InferenceResult
from local_pilot.perception import compute_dhash, hamming_distance_hex, perceive_screenshot
from local_pilot.progress import ProgressTracker, format_xueqiu_group_message
from local_pilot.runner import LocalPilotRunner, detect_cmb_l0_decision, extract_cmb_reward_amount
from local_pilot.safety import SafetyGate
from local_pilot.schemas import PerceptionFrame, StepDecision, UIElement, parse_step_decision
from local_pilot.token_stats import aggregate_records, format_token_table, load_run_records, summary_to_record


def _make_dummy_frame(elements: list[UIElement], activity: str = "") -> PerceptionFrame:
    return PerceptionFrame(
        image_path="/tmp/dummy.png",
        som_image_path="/tmp/dummy_som.jpg",
        width=1080,
        height=2400,
        elements=elements,
        full_ocr_text="\n".join(e.text for e in elements),
        activity_name=activity,
    )


def test_parse_step_decision_strips_think_and_prize_pool():
    raw = """<think>先看看是不是188奖池，不是中奖金额</think>
```json
{
  "domain": "cmb",
  "page_state": "cmb_reward_claimed",
  "action": "finish_subtask",
  "target_id": null,
  "claimed_amount": 188,
  "confidence": 0.94,
  "reason": "误把188奖池当金额时应被清洗掉"
}
```"""
    dec, err = parse_step_decision(raw, default_domain="cmb")
    assert err is None and dec is not None
    assert dec.action == "finish_subtask"
    assert dec.claimed_amount is None  # 188 prize pool filtered out!

    raw_real = '{"domain":"cmb","page_state":"cmb_reward_claimed","action":"finish_subtask","claimed_amount":0.88,"reason":"添财奖0.88元"}'
    dec2, err2 = parse_step_decision(raw_real, default_domain="cmb")
    assert err2 is None and dec2 is not None and dec2.claimed_amount == 0.88


def test_safety_gate_hard_stops_login_and_payment():
    gate = SafetyGate()

    # 1. PBLoginActivity -> hard_stop
    f_login = _make_dummy_frame(
        [UIElement(1, "小魔尊哈 晚上好", (100, 300, 600, 380), (350, 340), (324, 141))],
        activity="cmb.pb/.PBLoginActivity",
    )
    v = gate.pre_screen_check(f_login, domain="cmb")
    assert v.verdict == "hard_stop" and v.override_decision.action == "hard_stop"

    # 2. '登录后参与' -> hard_stop
    f_wall = _make_dummy_frame(
        [UIElement(1, "中欧制造精选新发有礼", (100, 200, 800, 280), (450, 240), (416, 100)),
         UIElement(2, "登录后参与", (300, 1200, 780, 1300), (540, 1250), (500, 520))]
    )
    v2 = gate.pre_screen_check(f_wall, domain="cmb")
    assert v2.verdict == "hard_stop"

    # 3. '一网通登录' + same-row '已完成' -> ALLOWED!
    f_logged = _make_dummy_frame(
        [UIElement(1, "一网通登录", (100, 900, 400, 960), (250, 930), (231, 387)),
         UIElement(2, "已完成", (780, 905, 950, 960), (865, 932), (800, 388))]
    )
    v3 = gate.pre_screen_check(f_logged, domain="cmb")
    assert v3.verdict == "allow"


def test_safety_gate_blocks_dangerous_taps_and_allows_abandon_inflate():
    gate = SafetyGate()
    f = _make_dummy_frame(
        [
            UIElement(1, "我要膨胀红包", (200, 1400, 880, 1500), (540, 1450), (500, 604)),
            UIElement(2, "放弃膨胀领取0.1元基础现金红包", (200, 1550, 880, 1650), (540, 1600), (500, 667)),
            UIElement(3, "分享重猜", (200, 1700, 880, 1800), (540, 1750), (500, 729)),
            UIElement(4, "领饭补", (200, 1850, 880, 1950), (540, 1900), (500, 792)),
        ]
    )

    # Blocking '我要膨胀红包'
    v_bad = gate.validate_decision(StepDecision("cmb", "cmb_inflate_choice", "tap_id", target_id=1), f, "cmb")
    assert v_bad.verdict == "block_action"

    # Allowing '放弃膨胀领取0.1元基础现金红包'
    v_ok = gate.validate_decision(StepDecision("cmb", "cmb_inflate_choice", "tap_id", target_id=2), f, "cmb")
    assert v_ok.verdict == "allow"

    # Blocking Xueqiu '分享重猜'
    v_xq = gate.validate_decision(StepDecision("xueqiu", "guess_up_down", "tap_id", target_id=3), f, "xueqiu")
    assert v_xq.verdict == "block_action"

    # Blocking Kuaishou '领饭补'
    v_ks = gate.validate_decision(StepDecision("kuaishou", "ad_popup", "tap_id", target_id=4), f, "kuaishou")
    assert v_ks.verdict == "block_action"


def test_cmb_zero_token_terminal_skip():
    gate = SafetyGate()
    f = _make_dummy_frame(
        [UIElement(1, "恒生科技回血包", (100, 300, 700, 380), (400, 340), (370, 141)),
         UIElement(2, "奖品已抢光", (300, 1500, 780, 1600), (540, 1550), (500, 645), is_grayed_out=True)]
    )
    v = gate.pre_screen_check(f, domain="cmb")
    assert v.verdict == "terminal_skip" and v.override_decision.action == "skip_item"


def test_progress_and_xueqiu_formatter(tmp_path):
    msg = format_xueqiu_group_message({"闯关 581050": ["A", "B", "C", "D", "C"], "刮刮乐 581030": ["B", "C", "A"]})
    assert msg == "闯关 581050：A、B、C、D、C\n刮刮乐 581030：B、C、A"

    tr = ProgressTracker(runtime_dir=tmp_path, progress_md_path=tmp_path / "progress.md")
    ok1, tot1 = tr.append_ledger("utzb_36", 0.10, "资产配置新思路")
    ok2, tot2 = tr.append_ledger("utzb_36", 0.10, "重复不入账")
    assert ok1 is True and ok2 is False and tot1 == 0.10 and tot2 == 0.10


def test_perception_ocrmac_and_som_end_to_end(tmp_path):
    img_p = tmp_path / "test_phone.png"
    som_p = tmp_path / "test_som.jpg"
    im = Image.new("RGB", (720, 1280), color=(255, 255, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([80, 200, 640, 320], fill=(220, 40, 40))
    d.text((140, 240), "CHECKIN NOW 1/1", fill=(255, 255, 255))
    im.save(img_p)

    frame = perceive_screenshot(img_p, som_p)
    assert Path(frame.som_image_path).exists()
    assert frame.width == 720 and frame.height == 1280
    assert hamming_distance_hex(frame.phash, compute_dhash(im)) == 0
    assert frame.ocr_elapsed_ms > 0


def test_runner_live_token_tracking_and_retry_accounting(tmp_path):
    class FakeDevice:
        def __init__(self):
            self.step_no = 0
            self.taps = []

        def launch_app(self, pkg: str):
            return None

        def screencap(self, out_path: Path):
            self.step_no += 1
            im = Image.new("RGB", (720, 1280), color=(255, 255, 255))
            d = ImageDraw.Draw(im)
            # Draw distinct visual blocks so dhash changes between steps
            if self.step_no == 1:
                d.rectangle([80, 200, 640, 360], fill=(220, 40, 40))
                d.text((140, 250), "SIGN IN TASK STEP ONE", fill=(255, 255, 255))
            else:
                d.rectangle([80, 700, 640, 960], fill=(30, 160, 70))
                d.text((140, 800), "TASK COMPLETED TODAY", fill=(255, 255, 255))
            im.save(out_path)

        def dump_ui_xml(self) -> str:
            return ""

        def current_activity(self) -> str:
            return "com.smile.gifmaker/.HomeActivity"

        def tap(self, x: int, y: int):
            self.taps.append((x, y))

        def swipe_direction(self, direction: str, w: int, h: int):
            return None

        def back(self):
            return None

    class FakeClient:
        def __init__(self):
            self.calls = 0

        def decide(self, frame, domain, goal, subtask=None, recent_steps=None, force_thinking=None):
            self.calls += 1
            if self.calls == 1:
                # First attempt fails JSON parsing (should still count its tokens!)
                return InferenceResult(
                    raw_text="broken json",
                    decision=None,
                    parse_error="invalid_json",
                    elapsed_sec=1.5,
                    prompt_tokens=1200,
                    generation_tokens=150,
                    model_id="fake-qwen",
                )
            if self.calls == 2:
                assert force_thinking is False
                return InferenceResult(
                    raw_text="{}",
                    decision=StepDecision(domain=domain, page_state="step1", action="wait", reason="重试成功"),
                    parse_error=None,
                    elapsed_sec=0.8,
                    prompt_tokens=1100,
                    generation_tokens=90,
                    model_id="fake-qwen",
                )
            return InferenceResult(
                raw_text="{}",
                decision=StepDecision(domain=domain, page_state="done", action="finish_subtask", reason="已完成"),
                parse_error=None,
                elapsed_sec=0.7,
                prompt_tokens=1000,
                generation_tokens=60,
                model_id="fake-qwen",
            )

    tracker = ProgressTracker(runtime_dir=tmp_path, progress_md_path=tmp_path / "progress.md")
    runner = LocalPilotRunner(student_client=FakeClient(), tracker=tracker, runtime_dir=tmp_path)
    summary = runner.run_domain_live(
        device=FakeDevice(),
        domain="kuaishou",
        goal="测试快手",
        task_label="kuaishou:签到",
        max_steps=5,
        dry_run=False,
        launch_app=False,
    )

    assert summary.status == "completed"
    assert summary.steps_taken == 2
    assert summary.model_calls == 3
    assert summary.prompt_tokens == 3300
    assert summary.generation_tokens == 300
    assert summary.total_tokens == 3600
    assert summary.model_elapsed_sec == 3.0
    assert summary.task_label == "kuaishou:签到"

    run_dir = Path(summary.run_dir)
    trace_lines = [json.loads(l) for l in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(trace_lines) == 2
    assert trace_lines[0]["model_calls"] == 2
    assert trace_lines[0]["prompt_tokens"] == 2300
    assert trace_lines[0]["generation_tokens"] == 240
    assert trace_lines[0]["total_tokens"] == 2540
    assert trace_lines[1]["total_tokens"] == 1060

    summary_json = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_json["total_tokens"] == 3600
    assert summary_json["task_label"] == "kuaishou:签到"

    runner.record_daily_progress([summary], serial="FAKE123")
    progress_txt = (tmp_path / "progress.md").read_text(encoding="utf-8")
    assert "tokens 3,600[in 3,300+out 300]" in progress_txt
    assert "总tokens 3,600(in 3,300+out 300)" in progress_txt


def test_token_stats_aggregates_new_and_legacy_runs(tmp_path):
    runs_dir = tmp_path / "runs"
    # New run with summary.json
    r1 = runs_dir / "20261127_100000_xueqiu"
    r1.mkdir(parents=True)
    (r1 / "summary.json").write_text(
        json.dumps(
            {
                "run_id": "20261127_100000",
                "ts": "2026-11-27T10:00:00",
                "domain": "xueqiu",
                "subtask": "chuangguan",
                "task_label": "xueqiu:闯关",
                "status": "completed",
                "steps_taken": 5,
                "model_calls": 6,
                "zero_token_hits": 0,
                "prompt_tokens": 7000,
                "generation_tokens": 500,
                "total_tokens": 7500,
                "model_elapsed_sec": 12.4,
            }
        ),
        encoding="utf-8",
    )

    # Legacy run with trace.jsonl only (no token fields)
    r2 = runs_dir / "20261127_090000_cmb"
    r2.mkdir(parents=True)
    (r2 / "trace.jsonl").write_text(
        json.dumps({"step": 1, "source": "student", "decision": {"action": "tap_id"}})
        + "\n"
        + json.dumps({"step": 2, "source": "l0_terminal_skip", "decision": {"action": "skip_item"}})
        + "\n",
        encoding="utf-8",
    )

    recs = load_run_records(runs_dir=runs_dir, date_filter="2026-11-27")
    assert len(recs) == 2

    by_task = aggregate_records(recs, group_by="task")
    assert by_task[0]["task_label"] == "xueqiu:闯关"
    assert by_task[0]["total_tokens"] == 7500
    assert by_task[1]["task_label"] == "cmb"
    assert by_task[1]["has_token_data"] is False
    assert by_task[1]["model_calls"] == 1
    assert by_task[1]["zero_token_hits"] == 1

    tbl = format_token_table(by_task, mode="summary")
    assert "xueqiu:闯关" in tbl
    assert "7,500" in tbl
    assert "cmb (旧)" in tbl

    live_tbl = format_token_table([summary_to_record(type("S", (), {"domain": "kuaishou", "task_label": "kuaishou", "status": "completed", "steps_taken": 2, "model_calls": 2, "zero_token_hits": 0, "prompt_tokens": 2000, "generation_tokens": 150, "model_elapsed_sec": 4.2})())], mode="live")
    assert "2,150" in live_tbl


def test_cmb_l0_reward_share_and_golden_egg():
    # 1. Extract real cash reward while ignoring promo 188 prize pool
    ocr = "关注利率债长期配置机会\n抽至高188元现金红包\n恭喜您，中奖啦！\n0.1元现金红包\n立即查看\n已参与"
    assert extract_cmb_reward_amount(ocr) == 0.1

    f_reward = _make_dummy_frame(
        [
            UIElement(1, "抽至高188元现金红包", (100, 300, 700, 380), (400, 340), (370, 141)),
            UIElement(2, "恭喜您，中奖啦！", (200, 900, 800, 980), (500, 940), (462, 391)),
            UIElement(3, "0.1元现金红包", (300, 1020, 760, 1100), (530, 1060), (490, 441)),
            UIElement(4, "立即查看", (600, 1400, 860, 1480), (730, 1440), (675, 600)),
        ]
    )
    dec, src = detect_cmb_l0_decision(f_reward, [], {})
    assert src == "l0_cmb_reward_claimed"
    assert dec.action == "finish_subtask" and dec.claimed_amount == 0.1

    # 2. Share sheet -> prefers OCR '个人主页' and taps blue icon 75px above label, then auto-backs
    state = {"cmb_share_opened": True, "cmb_share_clicked_homepage": False, "cmb_egg_tapped": False}
    f_share = _make_dummy_frame(
        [
            UIElement(1, "分享海报", (100, 1800, 260, 1860), (180, 1830), (166, 762), source="ocr"),
            UIElement(2, "个人主页", (400, 1600, 700, 2000), (550, 1800), (509, 750), source="xml"),
            UIElement(3, "个人主页", (460, 1920, 620, 1970), (540, 1945), (500, 810), source="ocr"),
        ]
    )
    dec2, src2 = detect_cmb_l0_decision(f_share, [], state)
    assert src2 == "l0_cmb_share_homepage"
    assert dec2.action == "tap_norm" and dec2.norm_xy == [500, int(round((1920 - int(round(2400 * 0.031))) * 1000 / 2400))]
    assert state["cmb_share_clicked_homepage"] is True

    f_article_back = _make_dummy_frame(
        [UIElement(1, "说说你的当前感想~", (80, 2250, 500, 2320), (290, 2285), (268, 952), source="ocr")]
    )
    dec3, src3 = detect_cmb_l0_decision(f_article_back, [], state)
    assert src3 == "l0_cmb_share_post_back" and dec3.action == "back"
    assert state["cmb_share_clicked_homepage"] is False

    # 3. Unlocked 3-golden-egg page -> taps center egg; locked page does NOT tap egg
    f_locked = _make_dummy_frame(
        [
            UIElement(1, "抽至高188元现金红包", (100, 300, 700, 380), (400, 340), (370, 141)),
            UIElement(2, "请先完成下方任务", (300, 1500, 780, 1580), (540, 1540), (500, 641)),
            UIElement(3, "已完成", (800, 1800, 960, 1860), (880, 1830), (814, 762)),
        ]
    )
    assert detect_cmb_l0_decision(f_locked, [], {"cmb_egg_tapped": False}) == (None, None)

    f_unlocked = _make_dummy_frame(
        [
            UIElement(1, "抽至高188元现金红包", (100, 300, 700, 380), (400, 340), (370, 141)),
            UIElement(2, "完成任务抽红包福利", (60, 1800, 500, 1860), (280, 1830), (259, 762)),
            UIElement(3, "已完成", (800, 1950, 960, 2010), (880, 1980), (814, 825)),
        ]
    )
    st_egg = {"cmb_egg_tapped": False}
    dec4, src4 = detect_cmb_l0_decision(f_unlocked, [], st_egg)
    assert src4 == "l0_cmb_tap_golden_egg" and dec4.action == "tap_norm" and dec4.norm_xy == [500, 540]
    assert st_egg["cmb_egg_tapped"] is True

    # 4. Explicit text draw CTA ('我要抽奖') -> direct zero-token tap_id
    f_text_draw = _make_dummy_frame(
        [
            UIElement(1, "我要抽奖", (340, 1100, 740, 1200), (540, 1150), (500, 479)),
            UIElement(2, "完成任务抽福利", (60, 1800, 500, 1860), (280, 1830), (259, 762)),
            UIElement(3, "加广发景秀C为自选产品", (60, 1950, 620, 2010), (340, 1980), (314, 825)),
            UIElement(4, "已完成", (800, 1950, 960, 2010), (880, 1980), (814, 825)),
        ]
    )
    dec5, src5 = detect_cmb_l0_decision(f_text_draw, [], {"cmb_egg_tapped": False})
    assert src5 == "l0_cmb_tap_text_draw" and dec5.action == "tap_id" and dec5.target_id == 1

    # 5. Task title containing '加自选' + '已完成' + at '活动规则' -> scroll down back to top!
    f_bottom_done = _make_dummy_frame(
        [
            UIElement(1, "完成以下任务，即可参与抽奖", (60, 300, 660, 360), (360, 330), (333, 137)),
            UIElement(2, "华安中证有色金属ETF联接C加自选", (60, 520, 700, 580), (380, 550), (351, 229)),
            UIElement(3, "已完成", (800, 520, 960, 580), (880, 550), (814, 229)),
            UIElement(4, "活动规则", (60, 900, 260, 960), (160, 930), (148, 387)),
        ]
    )
    st_bot = {"cmb_egg_tapped": False, "cmb_scroll_top_tries": 0}
    dec6, src6 = detect_cmb_l0_decision(f_bottom_done, [], st_bot)
    assert src6 == "l0_cmb_scroll_to_draw" and dec6.action == "swipe" and dec6.swipe_dir == "down"

    # 6. Discussion composer -> type -> (placeholder disappears) -> publish -> auto back
    st_cmt = {"cmb_comment_typed": False, "cmb_comment_published": False}
    f_composer = _make_dummy_frame(
        [
            UIElement(1, "讨论", (460, 140, 620, 200), (540, 170), (500, 70)),
            UIElement(2, "发布", (860, 140, 990, 200), (925, 170), (856, 70)),
            UIElement(3, "分享你的看法吧…", (60, 300, 500, 360), (280, 330), (259, 137)),
            UIElement(4, "添加话题", (60, 1400, 260, 1460), (160, 1430), (148, 595)),
        ]
    )
    f_composer_typed = _make_dummy_frame(
        [
            UIElement(1, "讨论", (460, 140, 620, 200), (540, 170), (500, 70)),
            UIElement(2, "发布", (860, 140, 990, 200), (925, 170), (856, 70)),
            UIElement(3, "已关注该基金并认真阅读了产品介绍，坚持理性定投！", (60, 300, 860, 380), (460, 340), (426, 141)),
            UIElement(4, "添加话题", (60, 1400, 260, 1460), (160, 1430), (148, 595)),
        ]
    )
    d_type, s_type = detect_cmb_l0_decision(f_composer, [], st_cmt)
    assert s_type == "l0_cmb_comment_type" and d_type.action == "input_text" and d_type.input_text
    d_pub, s_pub = detect_cmb_l0_decision(f_composer_typed, [], st_cmt)
    assert s_pub == "l0_cmb_comment_publish" and d_pub.action == "tap_id" and d_pub.target_id == 2
    f_after_pub = _make_dummy_frame([UIElement(1, "银华中证创新药讨论区", (100, 200, 700, 260), (400, 230), (370, 95))])
    d_back, s_back = detect_cmb_l0_decision(f_after_pub, [], st_cmt)
    assert s_back == "l0_cmb_comment_back" and d_back.action == "back"


def test_cmb_l0_uncheck_sync_to_feed_and_adaptive_share_bar(tmp_path):
    # 1. Discussion composer with checked '同步到动态' -> type -> uncheck checkbox -> publish -> back
    checked_img = tmp_path / "checked.png"
    im_checked = Image.new("RGB", (720, 1592), color=(255, 255, 255))
    d = ImageDraw.Draw(im_checked)
    # Dark filled checkbox square at (29, 903, 58, 932) matching live CMB UI
    d.rectangle([29, 903, 58, 932], fill=(80, 80, 80))
    im_checked.save(checked_img)

    f_sync_checked = PerceptionFrame(
        image_path=str(checked_img),
        som_image_path="/tmp/dummy_som.jpg",
        width=720,
        height=1592,
        elements=[
            UIElement(1, "讨论", (326, 201, 394, 236), (360, 218), (500, 137), source="ocr"),
            UIElement(2, "发布", (593, 199, 655, 231), (624, 215), (867, 135), source="ocr"),
            UIElement(3, "分享你的看法吧~", (30, 287, 273, 319), (151, 303), (210, 190), source="ocr"),
            UIElement(4, "v 同步到动态", (30, 902, 197, 935), (113, 918), (157, 577), source="ocr"),
        ],
        full_ocr_text="讨论\n发布\n分享你的看法吧~\nv 同步到动态",
    )
    f_sync_checked_typed = PerceptionFrame(
        image_path=str(checked_img),
        som_image_path="/tmp/dummy_som.jpg",
        width=720,
        height=1592,
        elements=[
            UIElement(1, "讨论", (326, 201, 394, 236), (360, 218), (500, 137), source="ocr"),
            UIElement(2, "发布", (593, 199, 655, 231), (624, 215), (867, 135), source="ocr"),
            UIElement(3, "已关注该基金并认真阅读了产品介绍，坚持理性配置！", (30, 287, 650, 340), (340, 313), (472, 196), source="ocr"),
            UIElement(4, "v 同步到动态", (30, 902, 197, 935), (113, 918), (157, 577), source="ocr"),
        ],
        full_ocr_text="讨论\n发布\n已关注该基金并认真阅读了产品介绍，坚持理性配置！\nv 同步到动态",
    )
    st = {"cmb_comment_typed": False, "cmb_comment_sync_unchecked": False, "cmb_comment_published": False}
    d1, s1 = detect_cmb_l0_decision(f_sync_checked, [], st)
    assert s1 == "l0_cmb_comment_type" and d1.action == "input_text"

    d2, s2 = detect_cmb_l0_decision(f_sync_checked_typed, [], st)
    assert s2 == "l0_cmb_comment_uncheck_sync" and d2.action == "tap_norm"
    assert d2.norm_xy is not None and 45 <= d2.norm_xy[0] <= 75 and abs(d2.norm_xy[1] - 577) <= 5

    d3, s3 = detect_cmb_l0_decision(f_sync_checked_typed, [], st)
    assert s3 == "l0_cmb_comment_publish" and d3.action == "tap_id" and d3.target_id == 2

    # 2. If '同步到动态' is already unchecked (hollow white box), skip tapping checkbox and publish directly!
    unchecked_img = tmp_path / "unchecked.png"
    im_unchecked = Image.new("RGB", (720, 1592), color=(255, 255, 255))
    d_un = ImageDraw.Draw(im_unchecked)
    d_un.rectangle([29, 903, 58, 932], outline=(180, 180, 180), width=1)
    im_unchecked.save(unchecked_img)

    f_sync_unchecked = PerceptionFrame(
        image_path=str(unchecked_img),
        som_image_path="/tmp/dummy_som.jpg",
        width=720,
        height=1592,
        elements=f_sync_checked_typed.elements,
        full_ocr_text=f_sync_checked_typed.full_ocr_text,
    )
    st_un = {"cmb_comment_typed": True, "cmb_comment_sync_unchecked": False, "cmb_comment_published": False}
    d_pub_direct, s_pub_direct = detect_cmb_l0_decision(f_sync_unchecked, [], st_un)
    assert s_pub_direct == "l0_cmb_comment_publish" and d_pub_direct.action == "tap_id" and d_pub_direct.target_id == 2

    # 3. Article share icon adapts to 3-button nav bar (y=926) instead of hitting Android Back key (y=954+)
    f_3btn_article = PerceptionFrame(
        image_path="/tmp/dummy.png",
        som_image_path="/tmp/dummy_som.jpg",
        width=720,
        height=1592,
        elements=[
            UIElement(1, "说说你的当前感想~", (118, 1460, 326, 1488), (222, 1474), (308, 926), source="ocr"),
            UIElement(2, "", (456, 1438, 538, 1510), (497, 1474), (690, 926), source="ui"),
        ],
        full_ocr_text="换基准，不等于换基金\n说说你的当前感想~",
    )
    st_share = {"cmb_share_opened": False, "cmb_share_clicked_homepage": False}
    d_sh1, s_sh1 = detect_cmb_l0_decision(f_3btn_article, [], st_share)
    assert s_sh1 == "l0_cmb_tap_share_icon" and d_sh1.action == "tap_norm"
    assert d_sh1.norm_xy == [690, 926]

    # 4. Article share icon adapts to gesture-nav phone (y=973, OCR-only)
    f_gesture_article = PerceptionFrame(
        image_path="/tmp/dummy.png",
        som_image_path="/tmp/dummy_som.jpg",
        width=720,
        height=1583,
        elements=[
            UIElement(1, "说说你的当前感想~", (117, 1528, 347, 1553), (232, 1540), (322, 973), source="ocr"),
        ],
        full_ocr_text="热点直击\n说说你的当前感想~",
    )
    st_share2 = {"cmb_share_opened": False, "cmb_share_clicked_homepage": False}
    d_sh2, s_sh2 = detect_cmb_l0_decision(f_gesture_article, [], st_share2)
    assert s_sh2 == "l0_cmb_tap_share_icon" and d_sh2.action == "tap_norm"
    assert d_sh2.norm_xy == [690, 973]


def test_cmb_l0_article_comment_cursor_placeholder_livestream_read_and_home_guard():
    # 1. '去评论' records comment intent -> on article page taps '说说你的当前感想' instead of Share!
    st = {}
    f_act_comment = _make_dummy_frame(
        [
            UIElement(1, "完成任务抽福利", (60, 400, 480, 460), (270, 430), (250, 180)),
            UIElement(2, "评论指定文章≥10字", (60, 620, 500, 680), (280, 650), (260, 270)),
            UIElement(3, "去评论", (780, 620, 960, 680), (870, 650), (805, 270)),
        ]
    )
    d1, s1 = detect_cmb_l0_decision(f_act_comment, [], st)
    assert s1 == "l0_cmb_tap_pending_task" and d1.target_id == 3
    assert st["cmb_active_task_kind"] == "comment"

    f_article = _make_dummy_frame(
        [
            UIElement(1, "叮！11月福利已上新", (80, 300, 600, 360), (340, 330), (315, 138)),
            UIElement(2, "说说你的当前感想~", (140, 2200, 520, 2280), (330, 2240), (305, 933)),
        ]
    )
    d2, s2 = detect_cmb_l0_decision(f_article, [], st)
    assert s2 == "l0_cmb_article_open_comment" and d2.action == "tap_id" and d2.target_id == 2

    # 2. Cursor clips '分' -> OCR reads '享你的看法吧…' -> input_text -> focus placeholder -> tap IME clipboard chip -> publish!
    f_cursor_clipped = _make_dummy_frame(
        [
            UIElement(1, "讨论", (460, 260, 600, 320), (530, 290), (490, 120)),
            UIElement(2, "发布", (840, 260, 980, 320), (910, 290), (842, 120)),
            UIElement(3, "享你的看法吧…", (80, 420, 460, 480), (270, 450), (250, 188)),
            UIElement(4, "同步到动态", (120, 1200, 360, 1260), (240, 1230), (222, 512)),
        ]
    )
    st_post = {}
    d3, s3 = detect_cmb_l0_decision(f_cursor_clipped, [], st_post)
    assert s3 == "l0_cmb_comment_type" and d3.action == "input_text"
    # If placeholder STILL appears after 1st attempt, taps placeholder to focus editor & open keyboard
    d4, s4 = detect_cmb_l0_decision(f_cursor_clipped, [], st_post)
    assert s4 == "l0_cmb_comment_focus" and d4.action == "tap_id" and d4.target_id == 3
    # If IME clipboard suggestion bar appears after focusing, taps it to paste!
    f_with_clip = _make_dummy_frame(
        [
            UIElement(1, "讨论", (460, 260, 600, 320), (530, 290), (490, 120)),
            UIElement(2, "发布", (840, 260, 980, 320), (910, 290), (842, 120)),
            UIElement(3, "享你的看法吧…", (80, 420, 460, 480), (270, 450), (250, 188)),
            UIElement(4, "同步到动态", (120, 1200, 360, 1260), (240, 1230), (222, 512)),
            UIElement(5, "已关注该基金并认真阅读了产品介绍", (80, 1520, 820, 1580), (450, 1550), (416, 645)),
        ]
    )
    d4b, s4b = detect_cmb_l0_decision(f_with_clip, [], st_post)
    assert s4b == "l0_cmb_comment_tap_clip" and d4b.action == "tap_id" and d4b.target_id == 5
    # If still empty after clipboard tap, retries input_text once more before aborting cleanly with back
    d5, s5 = detect_cmb_l0_decision(f_cursor_clipped, [], st_post)
    assert s5 == "l0_cmb_comment_type" and d5.action == "input_text"
    d6, s6 = detect_cmb_l0_decision(f_cursor_clipped, [], st_post)
    assert s6 == "l0_cmb_comment_input_abort" and d6.action == "back"

    # 2b. Inline article comment composer (no 同步到动态/添加话题) -> type -> placeholder disappears -> taps 发送 -> back!
    st_inline = {"cmb_active_task_kind": "comment"}
    f_inline_empty = _make_dummy_frame(
        [
            UIElement(1, "发表评论", (80, 1300, 400, 1360), (240, 1330), (222, 554)),
            UIElement(2, "发送", (860, 1300, 980, 1360), (920, 1330), (852, 554)),
        ]
    )
    di1, si1 = detect_cmb_l0_decision(f_inline_empty, [], st_inline)
    assert si1 == "l0_cmb_comment_type" and di1.action == "input_text"
    f_inline_typed = _make_dummy_frame(
        [
            UIElement(1, "已关注该基金并认真阅读了产品介绍", (80, 1300, 760, 1360), (420, 1330), (388, 554)),
            UIElement(2, "发送", (860, 1300, 980, 1360), (920, 1330), (852, 554)),
        ]
    )
    di2, si2 = detect_cmb_l0_decision(f_inline_typed, [], st_inline)
    assert si2 == "l0_cmb_comment_publish" and di2.action == "tap_id" and di2.target_id == 2
    di3, si3 = detect_cmb_l0_decision(f_article, [], st_inline)
    assert si3 == "l0_cmb_comment_back" and di3.action == "back"

    # 2c. Watchlist full toast ('TDJA038 - 满啦满啦！您的关注基金已到上限...') -> immediate safe skip_item
    f_wl_full = _make_dummy_frame(
        [
            UIElement(1, "TDJA038 - 满啦满啦！", (260, 1000, 760, 1060), (510, 1030), (472, 429)),
            UIElement(2, "您的关注基金已到上限，如需添加请先删减已关注基金！", (260, 1070, 820, 1180), (540, 1125), (500, 468)),
        ]
    )
    dwf, swf = detect_cmb_l0_decision(f_wl_full, [], {})
    assert swf == "l0_cmb_watchlist_full" and dwf.action == "skip_item"

    # 3. '去预约' livestream task -> taps '去预约' -> taps '立即预约' -> '已预约' backs out!
    st_live = {}
    f_live_act = _make_dummy_frame(
        [
            UIElement(1, "完成任务，参与抽奖", (60, 1800, 520, 1860), (290, 1830), (268, 762)),
            UIElement(2, "预约/观看/回看精彩直播", (60, 1980, 520, 2040), (290, 2010), (268, 837)),
            UIElement(3, "去预约", (800, 1980, 980, 2040), (890, 2010), (824, 837)),
        ]
    )
    dl1, sl1 = detect_cmb_l0_decision(f_live_act, [], st_live)
    assert sl1 == "l0_cmb_tap_pending_task" and dl1.target_id == 3 and st_live["cmb_active_task_kind"] == "livestream"

    f_live_room = _make_dummy_frame(
        [
            UIElement(1, "定投聚财有招 直播预告", (100, 400, 760, 480), (430, 440), (398, 183)),
            UIElement(2, "立即预约", (360, 1850, 720, 1940), (540, 1895), (500, 790)),
        ]
    )
    dl2, sl2 = detect_cmb_l0_decision(f_live_room, [], st_live)
    assert sl2 == "l0_cmb_live_reserve" and dl2.action == "tap_id" and dl2.target_id == 2

    f_live_done = _make_dummy_frame(
        [
            UIElement(1, "定投聚财有招 直播预告", (100, 400, 760, 480), (430, 440), (398, 183)),
            UIElement(2, "已预约", (360, 1850, 720, 1940), (540, 1895), (500, 790)),
        ]
    )
    dl3, sl3 = detect_cmb_l0_decision(f_live_done, [], st_live)
    assert sl3 == "l0_cmb_live_back" and dl3.action == "back"

    # 4. '去阅读' & OCR-mangled '法分享' right-column buttons are recognized and tapped!
    f_read = _make_dummy_frame(
        [
            UIElement(1, "完成任务抽福利", (60, 400, 480, 460), (270, 430), (250, 180)),
            UIElement(2, "阅读指定文章", (60, 720, 440, 780), (250, 750), (231, 312)),
            UIElement(3, "去阅读", (790, 720, 970, 780), (880, 750), (815, 312)),
        ]
    )
    dr1, sr1 = detect_cmb_l0_decision(f_read, [], {})
    assert sr1 == "l0_cmb_tap_pending_task" and dr1.target_id == 3

    f_mangled_share = _make_dummy_frame(
        [
            UIElement(1, "完成任务抽福利", (60, 400, 480, 460), (270, 430), (250, 180)),
            UIElement(2, "分享指定文章", (60, 720, 440, 780), (250, 750), (231, 312)),
            UIElement(3, "法分享", (790, 720, 970, 780), (880, 750), (815, 312)),
        ]
    )
    ds1, ss1 = detect_cmb_l0_decision(f_mangled_share, [], {})
    assert ss1 == "l0_cmb_tap_pending_task" and ds1.target_id == 3

    # 5. Exited back to CMB main 5-tab home screen -> immediate safe skip_item
    f_home = _make_dummy_frame(
        [
            UIElement(1, "账户总览", (80, 600, 300, 660), (190, 630), (175, 262)),
            UIElement(2, "首页", (60, 2280, 160, 2340), (110, 2310), (102, 962)),
            UIElement(3, "社区", (260, 2280, 360, 2340), (310, 2310), (287, 962)),
            UIElement(4, "财富", (480, 2280, 580, 2340), (530, 2310), (490, 962)),
            UIElement(5, "生活", (700, 2280, 800, 2340), (750, 2310), (694, 962)),
            UIElement(6, "我的", (920, 2280, 1020, 2340), (970, 2310), (898, 962)),
        ]
    )
    dh, sh = detect_cmb_l0_decision(f_home, [], {})
    assert sh == "l0_cmb_exited_to_home" and dh.action == "skip_item"
