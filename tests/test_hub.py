"""Offline unit & API tests for the Mac/VPS CMB Pilot Hub server."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from local_pilot.hub_server import HubEngine, create_app
from local_pilot.llm_client import InferenceResult
from local_pilot.schemas import StepDecision


def _img_to_b64(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_hub_health_queue_probe_decide_and_report(tmp_path):
    # Prepare sample queue & fake apk
    q_file = tmp_path / "cmb_SsqN_queue.json"
    q_file.write_text(
        json.dumps(
            {
                "code": "SsqN",
                "items": [
                    {"activity_id": "AGP_TEST_01", "url": "https://cmbt.cn/a/htREAc?activityId=AGP_TEST_01", "import_date": "2026-11-28"},
                    {"activity_id": "AGP_TEST_02", "url": "https://cmbt.cn/a/htREAc?activityId=AGP_TEST_02", "import_date": "2026-11-28"},
                ],
            }
        ),
        encoding="utf-8",
    )
    fake_apk = tmp_path / "fake.apk"
    fake_apk.write_bytes(b"PK\x03\x04fakeapk")

    class FakeClient:
        def decide(self, frame, domain, goal, subtask=None, recent_steps=None, force_thinking=None):
            return InferenceResult(
                raw_text="{}",
                decision=StepDecision(
                    domain="cmb",
                    page_state="cmb_task_pending",
                    action="tap_id",
                    target_id=1,
                    confidence=0.95,
                    reason="模型点击第一个按钮",
                ),
                parse_error=None,
                elapsed_sec=0.5,
                prompt_tokens=1200,
                generation_tokens=80,
                model_id="fake-fast-moe",
            )

    eng = HubEngine(
        profile="fast_moe",
        runtime_dir=tmp_path,
        apk_path=fake_apk,
        client_factory=lambda: FakeClient(),
    )
    client = TestClient(create_app(eng))

    # 1. Health & APK download
    r_h = client.get("/health")
    assert r_h.status_code == 200 and r_h.json()["ok"] is True and r_h.json()["apk_ready"] is True
    r_apk = client.get("/download/app.apk")
    assert r_apk.status_code == 200 and r_apk.content.startswith(b"PK")

    # 2. Queue endpoint
    r_q = client.get("/api/v1/cmb/queue?code=SsqN&limit=10")
    assert r_q.status_code == 200
    qd = r_q.json()
    assert qd["total_count"] == 2 and qd["remaining_count"] == 2

    # 3. Black secure frame -> hard_stop (FLAG_SECURE safety)
    black_im = Image.new("RGB", (720, 1600), color=(0, 0, 0))
    r_sec = client.post(
        "/api/v1/cmb/decide",
        json={
            "session_id": "sess_sec",
            "activity_id": "AGP_TEST_01",
            "step_idx": 1,
            "screen_width": 1080,
            "screen_height": 2400,
            "activity_name": "cmb.pb/.PBLoginActivity",
            "image_b64": _img_to_b64(black_im),
        },
    )
    assert r_sec.status_code == 200
    sd = r_sec.json()
    assert sd["action"] == "hard_stop" and sd["is_login_stop"] is True

    # 4. Probe endpoint on non-black frame with UI node
    bright_im = Image.new("RGB", (720, 1600), color=(250, 250, 250))
    d = ImageDraw.Draw(bright_im)
    d.rectangle([60, 200, 660, 320], fill=(220, 50, 50))
    d.text((160, 240), "CMB ACTIVITY TEST", fill=(255, 255, 255))
    r_probe = client.post(
        "/api/v1/cmb/probe",
        json={
            "screen_width": 1080,
            "screen_height": 2400,
            "activity_name": "cmb.pb/.PBWebContainerActivity",
            "image_b64": _img_to_b64(bright_im),
            "ui_nodes": [{"text": "我要抽奖", "bounds": [340, 1200, 740, 1320], "clickable": True}],
        },
    )
    assert r_probe.status_code == 200 and r_probe.json()["ok"] is True

    # 5. Decide scales 720x1600 UI node back to phone 1080x2400 pixel coordinates!
    r_dec = client.post(
        "/api/v1/cmb/decide",
        json={
            "session_id": "sess_draw",
            "activity_id": "AGP_TEST_01",
            "step_idx": 1,
            "screen_width": 1080,
            "screen_height": 2400,
            "activity_name": "cmb.pb/.PBWebContainerActivity",
            "image_b64": _img_to_b64(bright_im),
            "ui_nodes": [
                {"text": "完成任务抽福利", "bounds": [60, 1800, 500, 1880], "clickable": False},
                {"text": "我要抽奖", "bounds": [340, 1100, 740, 1220], "clickable": True},
                {"text": "已完成", "bounds": [800, 1950, 960, 2020], "clickable": False},
            ],
        },
    )
    assert r_dec.status_code == 200
    dec_j = r_dec.json()
    assert dec_j["action"] == "tap_id" and dec_j["source"] == "l0_cmb_tap_text_draw"
    assert dec_j["tap_px"] is not None
    # Center of [340, 1100, 740, 1220] is (540, 1160) on 1080x2400 phone
    assert abs(dec_j["tap_px"][0] - 540) <= 6
    assert abs(dec_j["tap_px"][1] - 1160) <= 6
    assert dec_j["post_sleep_ms"] >= 3000

    # 6. Report settles activity & updates ledger
    r_rep = client.post(
        "/api/v1/cmb/report",
        json={
            "cmb_code": "SsqN",
            "activity_id": "AGP_TEST_01",
            "status": "completed",
            "claimed_amount": 0.18,
            "steps": 4,
            "note": "中奖0.18元",
        },
    )
    assert r_rep.status_code == 200
    assert r_rep.json()["settled_count"] == 1
    assert r_rep.json()["ledger_total"] == 0.18

    # Remaining queue drops to 1 for default device, while a second phone (phone_B) STILL sees all 2!
    r_q2 = client.get("/api/v1/cmb/queue?code=auto&device_id=default&limit=10")
    assert r_q2.json()["remaining_count"] == 1

    r_qb = client.get("/api/v1/cmb/queue?code=auto&device_id=phone_B&device_name=备用机B&limit=10")
    assert r_qb.status_code == 200 and r_qb.json()["remaining_count"] == 2

    # Phone B settles AGP_TEST_02 independently without affecting default ledger
    r_rep_b = client.post(
        "/api/v1/cmb/report",
        json={
            "device_id": "phone_B",
            "device_name": "备用机B",
            "cmb_code": "auto",
            "activity_id": "AGP_TEST_02",
            "status": "completed",
            "claimed_amount": 0.25,
            "steps": 3,
        },
    )
    assert r_rep_b.status_code == 200 and r_rep_b.json()["ledger_total"] == 0.25
    assert client.get("/api/v1/cmb/queue?code=auto&device_id=phone_B&limit=10").json()["remaining_count"] == 1
    assert client.get("/api/v1/cmb/queue?code=auto&device_id=default&limit=10").json()["remaining_count"] == 1
    assert client.get("/health?device_id=default").json()["ledger_total"] == 0.18
    assert client.get("/health?device_id=phone_B").json()["ledger_total"] == 0.25
