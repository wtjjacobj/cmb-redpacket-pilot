"""Step 2 of Distillation: Label extracted multi-domain samples with the local Open-Source
Teacher (Qwen3.6-35B-A3B-4bit) + deterministic SafetyGate verification, then emit
leakage-free MLX-VLM train / validation / golden_eval JSONL splits.

Every single training example is verified through SafetyGate (100% safety compliance).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..llm_client import LocalMLXClient
from ..safety import SafetyGate
from ..schemas import (
    SYSTEM_PROMPT_CORE,
    PerceptionFrame,
    StepDecision,
    UIElement,
    build_step_user_prompt,
)


def _frame_from_manifest_rec(rec: dict[str, Any]) -> PerceptionFrame:
    elements = []
    for raw_el in rec.get("elements", []):
        bbox = tuple(raw_el["bbox_px"])
        cn = tuple(raw_el["center_norm"])
        elements.append(
            UIElement(
                id=int(raw_el["id"]),
                text=str(raw_el["text"]),
                bbox_px=bbox,
                center_px=((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
                center_norm=cn,
                is_grayed_out=bool(raw_el.get("is_grayed_out", False)),
            )
        )
    return PerceptionFrame(
        image_path=rec["raw_image"],
        som_image_path=rec["som_image"],
        width=int(rec["width"]),
        height=int(rec["height"]),
        elements=elements,
        full_ocr_text=rec.get("full_ocr_text", ""),
        phash=rec.get("phash", ""),
    )


def _to_mlx_vlm_sft_record(rec: dict[str, Any], user_prompt: str, decision: StepDecision, label_source: str) -> dict[str, Any]:
    return {
        "sample_id": rec["sample_id"],
        "domain": rec["domain"],
        "subtask": rec["subtask"],
        "label_source": label_source,
        "images": [rec["som_image"]],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_CORE},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": decision.to_json()},
        ],
    }


def _strip_meta_for_lora(sft_rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "images": sft_rec["images"],
        "messages": sft_rec["messages"],
    }


def label_and_split(
    manifest_path: str | Path = Path(__file__).resolve().parent.parent.parent.parent / "data/samples/manifest.jsonl",
    out_dir: str | Path = Path(__file__).resolve().parent.parent.parent.parent / "data/distill_v1",
    teacher_model: str = "mlx-community/Qwen3.6-35B-A3B-4bit",
    max_samples: int = 0,
    enable_teacher_thinking: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    manifest_p = Path(manifest_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache_path = out / "labeled_all.jsonl"

    records = [json.loads(l) for l in manifest_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_samples > 0:
        records = records[:max_samples]

    done_by_id: dict[str, dict[str, Any]] = {}
    if resume and cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                done_by_id[obj["sample_id"]] = obj
            except Exception:
                continue

    safety = SafetyGate()
    teacher = LocalMLXClient(
        model_path=teacher_model,
        max_tokens=768 if enable_teacher_thinking else 384,
        temperature=0.0,
        enable_thinking=enable_teacher_thinking,
    )

    stats: Counter[str] = Counter()
    t_start = time.time()

    with open(cache_path, "a", encoding="utf-8") as cache_fh:
        for idx, rec in enumerate(records, start=1):
            sid = rec["sample_id"]
            if sid in done_by_id:
                stats["resumed"] += 1
                continue

            frame = _frame_from_manifest_rec(rec)
            domain = rec["domain"]
            subtask = rec["subtask"]
            goal = rec["goal"]
            user_prompt = build_step_user_prompt(frame=frame, domain=domain, goal=goal, subtask=subtask)

            # 1. Deterministic SafetyGate / zero-token terminal check first
            pre = safety.pre_screen_check(frame, domain=domain, subtask=subtask)
            if pre.verdict in ("hard_stop", "terminal_skip") and pre.override_decision is not None:
                sft = _to_mlx_vlm_sft_record(rec, user_prompt, pre.override_decision, f"deterministic_{pre.verdict}")
                done_by_id[sid] = sft
                cache_fh.write(json.dumps(sft, ensure_ascii=False) + "\n")
                cache_fh.flush()
                stats[f"det_{pre.verdict}"] += 1
                continue

            # 2. Local Open-Source Teacher (Qwen3.6-35B-A3B-4bit) inference
            inf = teacher.decide(frame=frame, domain=domain, goal=goal, subtask=subtask)
            if inf.decision is None:
                stats["teacher_parse_fail"] += 1
                print(f"  [{idx}/{len(records)}] {sid} ({domain}) PARSE FAIL: {inf.parse_error}", flush=True)
                continue

            # 3. SafetyGate verification / deterministic correction
            post = safety.validate_decision(inf.decision, frame, domain=domain)
            if post.verdict == "allow":
                final_decision = inf.decision
                label_src = "teacher_verified"
                stats["teacher_verified"] += 1
            elif post.verdict in ("hard_stop", "terminal_skip") and post.override_decision is not None:
                final_decision = post.override_decision
                label_src = f"safety_corrected_{post.verdict}"
                stats["safety_corrected"] += 1
            else:
                # Teacher proposed an invalid/blocked tap -> discard from SFT set
                stats["teacher_rejected_unsafe"] += 1
                print(f"  [{idx}/{len(records)}] {sid} ({domain}) REJECTED: {post.reasons}", flush=True)
                continue

            sft = _to_mlx_vlm_sft_record(rec, user_prompt, final_decision, label_src)
            done_by_id[sid] = sft
            cache_fh.write(json.dumps(sft, ensure_ascii=False) + "\n")
            cache_fh.flush()

            if idx % 10 == 0 or idx == len(records):
                print(
                    f"  [{idx}/{len(records)}] {sid} {domain}/{subtask} -> {final_decision.action} "
                    f"({inf.elapsed_sec:.1f}s) | stats={dict(stats)}",
                    flush=True,
                )

    teacher.unload()

    # Stratified deterministic split per domain: ~75% train, ~10% validation, ~15% golden_eval
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sft in done_by_id.values():
        by_domain[sft["domain"]].append(sft)

    train_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []
    golden_rows: list[dict[str, Any]] = []

    for dom, items in sorted(by_domain.items()):
        # Stable hash ordering so splits are reproducible and independent of scan order
        items.sort(key=lambda x: hashlib.md5(x["sample_id"].encode()).hexdigest())
        n = len(items)
        n_golden = max(2, int(round(n * 0.15))) if n >= 6 else max(1, n // 3)
        n_valid = max(1, int(round(n * 0.10))) if n >= 8 else 0
        golden_rows.extend(items[:n_golden])
        valid_rows.extend(items[n_golden : n_golden + n_valid])
        train_rows.extend(items[n_golden + n_valid :])

    lora_dir = out / "lora_dataset"
    lora_dir.mkdir(parents=True, exist_ok=True)
    (lora_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(_strip_meta_for_lora(r), ensure_ascii=False) for r in train_rows) + "\n",
        encoding="utf-8",
    )
    if valid_rows:
        (lora_dir / "validation.jsonl").write_text(
            "\n".join(json.dumps(_strip_meta_for_lora(r), ensure_ascii=False) for r in valid_rows) + "\n",
            encoding="utf-8",
        )
    (out / "golden_eval.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in golden_rows) + "\n",
        encoding="utf-8",
    )

    summary = {
        "teacher_model": teacher_model,
        "elapsed_sec": round(time.time() - t_start, 1),
        "total_labeled": len(done_by_id),
        "train_count": len(train_rows),
        "valid_count": len(valid_rows),
        "golden_eval_count": len(golden_rows),
        "domain_breakdown": {d: len(v) for d, v in by_domain.items()},
        "stats": dict(stats),
        "lora_dataset_dir": str(lora_dir),
        "golden_eval_path": str(out / "golden_eval.jsonl"),
    }
    (out / "label_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[teacher_label] Done:", json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Label samples with local open-source Qwen3.6-35B-A3B Teacher.")
    _root = Path(__file__).resolve().parent.parent.parent.parent
    parser.add_argument("--manifest", default=str(_root / "data/samples/manifest.jsonl"))
    parser.add_argument("--out-dir", default=str(_root / "data/distill_v1"))
    parser.add_argument("--teacher-model", default="mlx-community/Qwen3.6-35B-A3B-4bit")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    label_and_split(
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        teacher_model=args.teacher_model,
        max_samples=args.max_samples,
        enable_teacher_thinking=args.thinking,
        resume=not args.no_resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
