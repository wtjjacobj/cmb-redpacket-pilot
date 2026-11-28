"""Step 3 of Distillation: Run MLX-VLM LoRA fine-tuning on mlx-community/Qwen3.5-9B-MLX-4bit
using the verified Kuaishou + Xueqiu + CMB dataset (Apple M5 Pro 48GB optimized)."""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path


def train_student_lora(
    model_path: str = "mlx-community/Qwen3.5-9B-MLX-4bit",
    dataset_dir: str | Path = Path(__file__).resolve().parent.parent.parent.parent / "data/distill_v1/lora_dataset",
    output_dir: str | Path | None = None,
    resume_adapter: str | Path | None = None,
    epochs: int = 2,
    iters: int | None = None,
    learning_rate: float = 1e-4,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    max_seq_length: int = 4096,
    image_size: int = 448,
    grad_accum: int = 2,
    steps_per_save: int = 40,
    python_bin: str = "/opt/homebrew/Caskroom/miniforge/base/bin/python3",
) -> dict:
    ds_dir = Path(dataset_dir)
    if not (ds_dir / "train.jsonl").exists():
        raise FileNotFoundError(f"Missing train.jsonl in {ds_dir}")

    run_id = datetime.datetime.now().strftime("qwen35_9b_lora_%Y%m%d_%H%M%S")
    out_path = Path(output_dir) if output_dir else Path(__file__).resolve().parent.parent.parent.parent / "data/adapters" / run_id
    out_path.mkdir(parents=True, exist_ok=True)
    adapter_file = out_path / "adapters.safetensors"

    cmd = [
        python_bin,
        "-m",
        "mlx_vlm.lora",
        "--model-path",
        model_path,
        "--dataset",
        str(ds_dir),
        "--split",
        "train",
        "--output-path",
        str(adapter_file),
        "--learning-rate",
        str(learning_rate),
        "--batch-size",
        "1",
        "--gradient-accumulation-steps",
        str(grad_accum),
        "--lora-rank",
        str(lora_rank),
        "--lora-alpha",
        str(lora_alpha),
        "--lora-dropout",
        str(lora_dropout),
        "--max-seq-length",
        str(max_seq_length),
        "--image-resize-shape",
        str(image_size),
        str(image_size),
        "--grad-checkpoint",
        "--train-on-completions",
        "--steps-per-report",
        "5",
        "--steps-per-save",
        str(steps_per_save),
    ]
    if resume_adapter:
        cmd += ["--adapter-path", str(resume_adapter)]
    if iters is not None:
        cmd += ["--iters", str(iters)]
    else:
        cmd += ["--epochs", str(epochs)]

    print("[train_lora] Launching:", " ".join(cmd), flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, text=True)
    elapsed = round(time.time() - t0, 1)

    meta = {
        "run_id": run_id,
        "model_path": model_path,
        "dataset_dir": str(ds_dir),
        "output_path": str(out_path),
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "cmd": cmd,
    }
    (out_path / "train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"mlx_vlm.lora exited with code {proc.returncode}")
    print(f"[train_lora] Finished in {elapsed}s -> {out_path}", flush=True)
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MLX-VLM LoRA distillation on Qwen3.5-9B-MLX-4bit.")
    parser.add_argument("--model-path", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    parser.add_argument("--dataset-dir", default=str(Path(__file__).resolve().parent.parent.parent.parent / "data/distill_v1/lora_dataset"))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume-adapter", default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--steps-per-save", type=int, default=40)
    args = parser.parse_args()

    train_student_lora(
        model_path=args.model_path,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        resume_adapter=args.resume_adapter,
        epochs=args.epochs,
        iters=args.iters,
        learning_rate=args.lr,
        lora_rank=args.rank,
        lora_alpha=args.alpha,
        image_size=args.image_size,
        grad_accum=args.grad_accum,
        steps_per_save=args.steps_per_save,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
