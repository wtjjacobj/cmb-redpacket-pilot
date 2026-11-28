#!/usr/bin/env python3
"""Resumable Hugging Face downloader for the local Teacher + Student MLX VLM pair.

Default pair for Apple M5 Pro (48 GB unified memory):
  - Student (always-on execution & LoRA distillation target):
      mlx-community/Qwen3.5-9B-MLX-4bit (~5.57 GB)
  - Teacher (open-source local labeler & hard-case fallback):
      mlx-community/Qwen3.6-35B-A3B-4bit (~19.03 GB)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_MODELS = {
    "student": "mlx-community/Qwen3.5-9B-MLX-4bit",
    "teacher": "mlx-community/Qwen3.6-35B-A3B-4bit",
}


def download_one(role: str, repo_id: str, max_workers: int = 4) -> dict:
    t0 = time.time()
    print(f"[{role}] Downloading {repo_id} ...", flush=True)
    local_path = snapshot_download(
        repo_id=repo_id,
        max_workers=max_workers,
    )
    elapsed = time.time() - t0
    print(f"[{role}] Done in {elapsed:.1f}s -> {local_path}", flush=True)
    return {
        "role": role,
        "repo_id": repo_id,
        "local_path": local_path,
        "elapsed_sec": round(elapsed, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download MLX VLM student/teacher models.")
    parser.add_argument(
        "--roles",
        default="student,teacher",
        help="Comma-separated roles to download: student,teacher",
    )
    parser.add_argument(
        "--manifest",
        default=str(Path(__file__).resolve().parent.parent / "data" / "models_manifest.json"),
        help="Path to write resolved local paths.",
    )
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    roles = [r.strip() for r in args.roles.split(",") if r.strip()]
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest: dict = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    for role in roles:
        if role not in DEFAULT_MODELS:
            print(f"Unknown role: {role}", file=sys.stderr)
            return 2
        info = download_one(role, DEFAULT_MODELS[role], max_workers=args.max_workers)
        manifest[role] = info
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print("Manifest written:", manifest_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
