#!/opt/homebrew/Caskroom/miniforge/base/bin/python3
"""CLI entrypoint for Local Pilot daily execution (Kuaishou + Xueqiu 5-suite + CMB book + claim-desk).

Usage examples:
  # Offline single-frame test (zero phone risk):
  python3 scripts/run_daily.py --offline-image /path/to/screen.png --domain cmb

  # Live dry-run (observe only, zero taps):
  python3 scripts/run_daily.py --profile fast_moe --tasks kuaishou,xueqiu,cmb --dry-run

  # Full daily live run (zero cloud tokens, auto-restores IME):
  python3 scripts/run_daily.py --profile fast_moe --tasks kuaishou,xueqiu_suite,cmb_book --live
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from local_pilot.adb_device import AdbDevice, AdbDeviceError
from local_pilot.llm_client import LocalMLXClient, LocalOpenAIClient
from local_pilot.progress import format_xueqiu_group_message
from local_pilot.runner import LocalPilotRunner, TaskSummary
from local_pilot.token_stats import format_token_table, summary_to_record

DEFAULT_GOALS = {
    "kuaishou": "依次完成快手每日签到与365天打卡（今日打卡任务 1/1），关闭饭补等广告弹窗，不点广告正文。",
    "xueqiu": "完成雪球每日互动任务并记录答案，严禁点击炫耀/分享/加关注/报名。",
    "cmb": "巡检招行红包活动页：已抢光/已参与直接跳过，遇登录/密码/购买/额度硬停机，仅执行低风险任务或领基础红包。",
}

XUEQIU_FULI_URI = "xueqiu://u/6230394736"
XUEQIU_SUBTASKS = [
    (
        "guess_direction",
        "猜涨跌",
        XUEQIU_FULI_URI,
        "当前已进入雪球『球友福利』主页，上滑(swipe_dir='up')找到并点进『ETF猜涨跌』帖子及其中的活动链接：若页面已显示『您已竞猜』或未开盘/最新为空/过14:30则 finish_subtask/skip_item，否则根据实时涨跌竞猜一次并记录看涨/看跌，绝不点分享重猜。",
        16,
    ),
    (
        "chuangguan",
        "闯关",
        XUEQIU_FULI_URI,
        "当前已进入雪球『球友福利』官方主页，寻找标题明确含『答题闯关赛』或『581050』的帖子（严禁点置顶招募/划划看/猜涨跌/刮刮乐），当前屏没看到就 swipe_dir='up' 往下翻。看到后必须点击帖子『标题文字』（严禁点下方配图！若不小心打开全屏图片预览立即输出 action='back'）。进入帖子正文后只点蓝色链接『>>>答题赢奖金<<<』或『立即参与』（严禁点底部『回答问题...』），进入答题页后点击『开始答题/立即闯关』完成 5 道单选题并记录 A/B/C/D，出现闯关成功/100分即 finish_subtask。",
        26,
    ),
    (
        "huahuakan",
        "划划看",
        XUEQIU_FULI_URI,
        "当前已进入雪球『球友福利』官方主页，先 swipe_dir='up' 跳过置顶招募帖，只点标题明确含『ETF 划划看』的帖子标题（严禁点任何报名/招募帖），进帖后只点『立即参与』或蓝色链接（严禁点『回答问题...』）。答题页判断事实（quiz_answer='对', tap_norm=[760,825]）或误区（quiz_answer='错', tap_norm=[240,825]），6题完成或显示已完成即 finish_subtask。",
        24,
    ),
    (
        "guaguale",
        "刮刮乐",
        XUEQIU_FULI_URI,
        "当前已进入雪球『球友福利』官方主页，找到并进入『财富刮刮乐』（如 581030），完成 3 道单选题并刮开刮奖区涂层，记录选项字母与中奖金额后 finish_subtask，绝不点炫耀/分享/加关注/报名。",
        20,
    ),
    (
        "kaijinnang",
        "开锦囊",
        XUEQIU_FULI_URI,
        f"当前已进入雪球『球友福利』官方主页，检查置顶及最新帖子日期（今天是 {datetime.date.today().strftime('%m-%d')}）：若无今天的『开锦囊』新活动帖，直接 skip_item 说明最新帖日期；若有今日新帖则进入答题完成。",
        10,
    ),
]

PROFILE_MODELS = {
    "fast_moe": "mlx-community/Qwen3.6-35B-A3B-4bit",
    "light_9b": "mlx-community/Qwen3.5-9B-MLX-4bit",
}


def build_client(args: argparse.Namespace):
    model_id = args.model or PROFILE_MODELS[args.profile]
    if args.server_url:
        return LocalOpenAIClient(base_url=args.server_url, model=model_id)
    adapter = args.adapter
    if adapter is None and args.profile == "light_9b":
        default_active = ROOT / "data/adapters/active"
        if default_active.exists():
            adapter = str(default_active)
    return LocalMLXClient(
        model_path=model_id,
        adapter_path=adapter,
        max_tokens=384,
        temperature=0.0,
        enable_thinking=False,
    )


def load_available_cmb_links(limit: int = 5, cmb_code: str = "SsqN") -> list[dict]:
    """Load fresh unsettled CMB links from synced queue (runtime/cmb_<code_>_queue.json) or live 3.ke33.cn API."""
    done_path = ROOT / "runtime" / f"cmb_{cmb_code}_settled.json"
    local_settled: set[str] = set()
    if done_path.exists():
        try:
            local_settled = set(json.loads(done_path.read_text(encoding="utf-8")).keys())
        except Exception:
            pass

    q_path = ROOT / "runtime" / f"cmb_{cmb_code}_queue.json"
    if q_path.exists():
        try:
            qdata = json.loads(q_path.read_text(encoding="utf-8"))
            items = [it for it in qdata.get("items", []) if it.get("activity_id") not in local_settled and it.get("url")]
            if items:
                return items[:limit]
        except Exception:
            pass

    # Fallback: sync directly from 3.ke33.cn API
    try:
        import requests
        from urllib.parse import parse_qs, urljoin, urlparse

        data = requests.get(f"https://3.ke33.cn/api.php?action=config&code={cmb_code}", timeout=15).json()
        today_str = datetime.date.today().isoformat()
        ab_path = Path(os.path.expanduser("~/.local/share/cmb-redpacket/runtime/activity_book.json"))
        old_settled: set[str] = set(local_settled)
        if ab_path.exists():
            ab = json.loads(ab_path.read_text(encoding="utf-8"))
            for v in ab.get("links", {}).values():
                if v.get("status") in ("claim_verified", "already_participated", "sold_out") and v.get("activity_id"):
                    old_settled.add(v["activity_id"])

        tokens = data.get("tokens") or []
        tokens.sort(
            key=lambda t: str(t.get("importDate") or t.get("createdAt") or "")[:10],
            reverse=True,
        )
        items = []
        seen: set[str] = set()
        for t in tokens:
            exp = str(t.get("expiresAt") or "")[:10]
            if exp and exp < today_str:
                continue
            url = str(t.get("url") or "").strip()
            cur, aid, final_url = url, None, url
            if "cmbt.cn" in cur:
                aid = (parse_qs(urlparse(cur).query).get("activityId") or [None])[0]
            elif "ke33.cn" in cur:
                for _ in range(4):
                    resp = requests.get(cur, timeout=10, allow_redirects=False)
                    if resp.status_code in (301, 302, 303, 307, 308):
                        cur = urljoin(cur, resp.headers.get("location", ""))
                        if "cmbt.cn" in cur:
                            aid = (parse_qs(urlparse(cur).query).get("activityId") or [None])[0]
                            final_url = cur
                            break
                    else:
                        break
            if aid and aid not in seen and aid not in old_settled:
                seen.add(aid)
                items.append({"activity_id": aid, "url": final_url, "import_date": str(t.get("importDate") or "")[:10]})
            if len(items) >= max(limit, 40):
                break
        q_path.parent.mkdir(parents=True, exist_ok=True)
        q_path.write_text(json.dumps({"code": cmb_code, "items": items}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return items[:limit]
    except Exception:
        return []


def mark_cmb_settled(cmb_code: str, activity_id: str, status: str, amount: float = 0.0) -> None:
    done_path = ROOT / "runtime" / f"cmb_{cmb_code}_settled.json"
    data = {}
    if done_path.exists():
        try:
            data = json.loads(done_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data[activity_id] = {
        "status": status,
        "amount": amount,
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    done_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Local Pilot (Kuaishou + Xueqiu + CMB).")
    parser.add_argument(
        "--tasks",
        default="kuaishou,xueqiu_suite,cmb_book",
        help="Comma-separated: kuaishou,xueqiu,xueqiu_suite,cmb,cmb_book,claim_desk",
    )
    parser.add_argument(
        "--profile",
        choices=("fast_moe", "light_9b"),
        default="fast_moe",
        help="fast_moe=Qwen3.6-35B-A3B-4bit (~20GB, ~3.7s/step); light_9b=Qwen3.5-9B-MLX-4bit+LoRA (~6.5GB)",
    )
    parser.add_argument("--model", default=None, help="Explicit model repo/path override")
    parser.add_argument("--adapter", default=None, help="Path to distilled LoRA adapter")
    parser.add_argument("--server-url", default=None, help="Optional local OpenAI server URL")
    parser.add_argument("--serial", default=None, help="ADB device serial (auto-detects USB first)")
    parser.add_argument("--offline-image", default=None, help="Test pipeline on a single local screenshot without ADB")
    parser.add_argument("--domain", default="cmb", help="Domain for --offline-image")
    parser.add_argument("--skip-subtasks", default="", help="Comma-separated Xueqiu subtasks to skip (e.g. guaguale)")
    parser.add_argument("--cmb-code", default="SsqN", help="4-char 3.ke33.cn CMB directory code (default: SsqN)")
    parser.add_argument("--cmb-limit", type=int, default=20, help="Max available CMB links to scan in cmb_book")
    parser.add_argument("--dry-run", action="store_true", help="Observe live phone and plan 1 step without tapping")
    parser.add_argument("--live", action="store_true", help="Execute live ADB actions with SafetyGate active")
    parser.add_argument("--no-launch", action="store_true", help="Do not launch target app package before running")
    args = parser.parse_args()

    client = build_client(args)
    runner = LocalPilotRunner(student_client=client)

    if args.offline_image:
        dec, src, meta = runner.run_single_frame_offline(
            image_path=args.offline_image,
            domain=args.domain,
            goal=DEFAULT_GOALS.get(args.domain, "安全操作当前页面"),
        )
        print(json.dumps({"source": src, "decision": dec.to_dict(), "meta": meta}, ensure_ascii=False, indent=2))
        return 0

    if not args.dry_run and not args.live:
        print("请明确传入 --dry-run（只看不点）或 --live（真机执行），或使用 --offline-image 离线测试。", file=sys.stderr)
        return 2

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    skip_subs = {s.strip() for s in args.skip_subtasks.split(",") if s.strip()}

    try:
        device = AdbDevice(serial=args.serial)
    except AdbDeviceError as exc:
        print(f"[ADB ERROR] {exc}", file=sys.stderr)
        return 1

    summaries: list[TaskSummary] = []
    xueqiu_answers_report: dict[str, list[str]] = {}

    with device.session_guard() as serial:
        print(f"[LocalPilot] Locked Redmi {serial}, profile={args.profile}, tasks={tasks}, mode={'LIVE' if args.live else 'DRY_RUN'}", flush=True)
        device.wake()

        for t in tasks:
            if t == "claim_desk":
                claim_bin = os.environ.get("CLAIM_DESK_BIN", "").strip()
                if args.live and claim_bin and Path(claim_bin).exists():
                    print(f"[LocalPilot] Handing off to {claim_bin} ...", flush=True)
                    subprocess.run(
                        [claim_bin, "run", "--pipeline", "hongguo,douyin", "--minutes", "12,20", "--no-watch"],
                        check=False,
                    )
                continue

            if t == "xueqiu_suite":
                for sub_id, sub_label, deep_uri, sub_goal, sub_max in XUEQIU_SUBTASKS:
                    if sub_id in skip_subs:
                        print(f"  [xueqiu_suite] Skipping {sub_label} ({sub_id})", flush=True)
                        continue
                    print(f"\n[LocalPilot] >>> 雪球子任务: {sub_label} ({sub_id})", flush=True)
                    if deep_uri:
                        device.open_deep_link(deep_uri, wait_sec=4.5)
                        launch_flag = False
                    else:
                        launch_flag = not args.no_launch
                    label = f"xueqiu:{sub_label}"
                    s = runner.run_domain_live(
                        device=device,
                        domain="xueqiu",
                        goal=sub_goal,
                        subtask=sub_id,
                        task_label=label,
                        max_steps=sub_max,
                        dry_run=not args.live,
                        launch_app=launch_flag,
                    )
                    s.domain = label
                    summaries.append(s)
                    if s.quiz_answers:
                        xueqiu_answers_report[sub_label] = s.quiz_answers
                    print(
                        f"  -> {s.domain}: status={s.status} steps={s.steps_taken} "
                        f"tokens={s.total_tokens:,}(in={s.prompt_tokens:,}/out={s.generation_tokens:,}) "
                        f"answers={s.quiz_answers} amt={s.claimed_amount} blocked={s.blocked_reason}",
                        flush=True,
                    )
                continue

            if t == "cmb_book":
                links = load_available_cmb_links(limit=args.cmb_limit, cmb_code=args.cmb_code)
                if not links:
                    print(f"[LocalPilot] No remaining unsettled links in CMB directory {args.cmb_code}.", flush=True)
                    continue
                cmb_report: list[dict] = []
                rep_path = ROOT / "runtime" / f"cmb_{args.cmb_code}_report.json"
                for idx, item in enumerate(links, start=1):
                    aid = item.get("activity_id", f"item_{idx}")
                    url = item["url"]
                    print(f"\n[LocalPilot] >>> 招行活动 ({args.cmb_code}) [{idx}/{len(links)}] {aid}", flush=True)
                    device.open_deep_link(url, component="cmb.pb/.ui.SchemeEntryActivity", wait_sec=5.5)
                    label = f"cmb:{aid[-8:]}"
                    s = runner.run_domain_live(
                        device=device,
                        domain="cmb",
                        goal=DEFAULT_GOALS["cmb"],
                        task_label=label,
                        max_steps=18,
                        dry_run=not args.live,
                        launch_app=False,
                    )
                    s.domain = label
                    summaries.append(s)
                    cmb_report.append(
                        {
                            "activity_id": aid,
                            "import_date": item.get("import_date", ""),
                            "status": s.status,
                            "steps": s.steps_taken,
                            "model_calls": s.model_calls,
                            "zero_token_hits": s.zero_token_hits,
                            "prompt_tokens": s.prompt_tokens,
                            "generation_tokens": s.generation_tokens,
                            "total_tokens": s.total_tokens,
                            "model_elapsed_sec": s.model_elapsed_sec,
                            "claimed_amount": s.claimed_amount,
                            "blocked_reason": s.blocked_reason,
                            "run_dir": s.run_dir,
                            "notes": s.notes[-2:],
                        }
                    )
                    rep_path.write_text(json.dumps(cmb_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    print(
                        f"  -> {s.domain}: status={s.status} steps={s.steps_taken} "
                        f"tokens={s.total_tokens:,}(in={s.prompt_tokens:,}/out={s.generation_tokens:,}) "
                        f"amt={s.claimed_amount} blocked={s.blocked_reason}",
                        flush=True,
                    )
                    if args.live and s.status in ("completed", "skipped"):
                        mark_cmb_settled(args.cmb_code, aid, s.status, s.claimed_amount)
                    if s.status == "hard_stop":
                        is_login = any(k in (s.blocked_reason or "") for k in ("login_wall", "PBLoginActivity", "登录", "密码"))
                        if is_login:
                            print("[LocalPilot] CMB hit login wall; stopping batch so user can log in.", flush=True)
                            break
                        else:
                            print("[LocalPilot] Single-activity risk block; marking risk_skipped and continuing next item.", flush=True)
                            if args.live:
                                mark_cmb_settled(args.cmb_code, aid, "risk_skipped", 0.0)
                print(f"[LocalPilot] Supervisor report written -> {rep_path}", flush=True)
                continue

            if t not in DEFAULT_GOALS:
                print(f"[LocalPilot] Unknown task: {t}", file=sys.stderr)
                continue

            s = runner.run_domain_live(
                device=device,
                domain=t,
                goal=DEFAULT_GOALS[t],
                task_label=t,
                dry_run=not args.live,
                launch_app=not args.no_launch,
            )
            summaries.append(s)
            print(
                f"  -> {t}: status={s.status} steps={s.steps_taken} calls={s.model_calls} zero={s.zero_token_hits} "
                f"tokens={s.total_tokens:,}(in={s.prompt_tokens:,}/out={s.generation_tokens:,}) blocked={s.blocked_reason}",
                flush=True,
            )

        runner.record_daily_progress(summaries, serial=serial)

    if summaries:
        print("\n=== 各任务 Token 消耗汇总 ===")
        print(format_token_table([summary_to_record(s) for s in summaries], mode="live"))

    if xueqiu_answers_report:
        print("\n=== 雪球群发格式摘要（活动名称：答案）===")
        print(format_xueqiu_group_message(xueqiu_answers_report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
