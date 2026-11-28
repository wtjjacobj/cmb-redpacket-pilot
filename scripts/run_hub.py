#!/usr/bin/env python3
"""Launch the Local / VPS CMB Pilot Hub HTTP Server."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from local_pilot.hub_server import HubEngine, create_app, get_lan_ip


def main() -> int:
    parser = argparse.ArgumentParser(description="Start CMB Redpacket Pilot Hub Server (Mac / VPS).")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--profile",
        choices=("fast_moe", "light_9b", "l0_only"),
        default="fast_moe",
        help="Model backend: fast_moe (Qwen3.6-35B-A3B), light_9b (distilled 9B), or l0_only (rules only)",
    )
    parser.add_argument("--token", default="", help="Optional X-Pilot-Token for VPS public deployment")
    args = parser.parse_args()

    engine = HubEngine(profile=args.profile, api_token=args.token or None)
    app = create_app(engine)
    lan = get_lan_ip()
    print(f"[PilotHub] Starting on http://{args.host}:{args.port} (LAN: http://{lan}:{args.port})", flush=True)
    print(f"[PilotHub] Profile={args.profile} | APK download: http://{lan}:{args.port}/download/app.apk", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
