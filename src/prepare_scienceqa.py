"""Prepare ScienceQA into fixed, reproducible train/valid/test JSONL splits.

Outputs (under data/):
  processed/train.jsonl, valid.jsonl, test.jsonl   processed records
  processed/images/<id>.png                        locally saved images
  sample_ids/{quick,full}_{split}_ids.json         fixed IDs for reproducibility
  processed/dataset_summary.json                   counts / distributions

Each record keeps the gold answer + explanation so evaluation can score later.
IMPORTANT: prompt construction (infer_vlm.py) must NOT feed gold answer or
explanation into validation/test prompts -- that is enforced there.

Usage:
  python src/prepare_scienceqa.py --config configs/quick.yaml
  python src/prepare_scienceqa.py --config configs/quick.yaml --synthetic   # offline smoke test
"""
from __future__ import annotations

import argparse
import base64
import os
import random
from collections import Counter
from typing import Any, Dict, List

from utils import (
    cfg_get,
    ensure_dir,
    index_to_letter,
    load_config,
    save_json,
    set_seed,
    write_jsonl,
)

SPLITS = ["train", "valid", "test"]
# HF split name differs from our internal name for validation.
HF_SPLIT = {"train": "train", "valid": "validation", "test": "test"}


def _record(ex: Dict[str, Any], rid: str, split: str, image_path: str) -> Dict[str, Any]:
    """Normalise one ScienceQA example into our flat schema."""
    choices = list(ex.get("choices") or [])
    answer = ex.get("answer", -1)
    answer = int(answer) if answer is not None else -1
    return {
        "id": rid,
        "split": split,
        "question": (ex.get("question") or "").strip(),
        "choices": choices,
        "answer": answer,                       # gold index (for scoring only)
        "answer_letter": index_to_letter(answer),
        "image_path": image_path,               # "" if no image
        "has_image": bool(image_path),
        "subject": ex.get("subject") or "",
        "grade": ex.get("grade") or "",
        "topic": ex.get("topic") or "",
        "lecture": (ex.get("lecture") or "").strip(),
        "hint": (ex.get("hint") or "").strip(),
        "explanation": (ex.get("solution") or ex.get("explanation") or "").strip(),
    }


def _save_image(img, images_dir: str, rid: str) -> str:
    """Persist a PIL image to disk; return the relative path ('' if none)."""
    if img is None:
        return ""
    ensure_dir(images_dir)
    rel = os.path.join(images_dir, f"{rid}.png")
    try:
        img.convert("RGB").save(rel)
        return rel
    except Exception:
        return ""


# --------------------------------------------------------------------------- #
# Real ScienceQA via HuggingFace datasets
# --------------------------------------------------------------------------- #
def build_from_hf(cfg: Dict[str, Any], seed: int) -> Dict[str, List[Dict[str, Any]]]:
    from datasets import load_dataset

    dataset_id = cfg_get(cfg, "data.dataset", "derek-thomas/ScienceQA")
    images_dir = cfg_get(cfg, "paths.images_dir", "data/processed/images")
    sizes = {
        "train": int(cfg_get(cfg, "data.train_size", 500)),
        "valid": int(cfg_get(cfg, "data.valid_size", 100)),
        "test": int(cfg_get(cfg, "data.test_size", 200)),
    }
    keep_no_image = bool(cfg_get(cfg, "data.keep_no_image", True))

    out: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SPLITS}
    for split in SPLITS:
        ds = load_dataset(dataset_id, split=HF_SPLIT[split])
        n_total = len(ds)
        idxs = list(range(n_total))
        random.Random(seed).shuffle(idxs)           # deterministic order

        collected = 0
        for i in idxs:
            if collected >= sizes[split]:
                break
            ex = ds[i]
            has_img = ex.get("image") is not None
            if not has_img and not keep_no_image:
                continue
            rid = f"{split}-{i}"
            image_path = _save_image(ex.get("image"), images_dir, rid) if has_img else ""
            rec = _record(ex, rid, split, image_path)
            if not rec["choices"] or rec["answer"] < 0:
                continue                            # skip malformed rows
            out[split].append(rec)
            collected += 1
    return out


# --------------------------------------------------------------------------- #
# Offline synthetic data (smoke tests, no network / no GPU)
# --------------------------------------------------------------------------- #
def build_synthetic(cfg: Dict[str, Any], seed: int) -> Dict[str, List[Dict[str, Any]]]:
    images_dir = cfg_get(cfg, "paths.images_dir", "data/processed/images")
    ensure_dir(images_dir)
    sizes = {
        "train": int(cfg_get(cfg, "data.train_size", 500)),
        "valid": int(cfg_get(cfg, "data.valid_size", 100)),
        "test": int(cfg_get(cfg, "data.test_size", 200)),
    }
    subjects = ["natural science", "social science", "language science"]
    grades = ["grade2", "grade5", "grade8"]
    rng = random.Random(seed)
    out: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SPLITS}
    for split in SPLITS:
        for k in range(sizes[split]):
            rid = f"{split}-{k}"
            n_opt = rng.choice([2, 3, 4])
            ans = rng.randrange(n_opt)
            has_img = (k % 2 == 0)
            image_path = ""
            if has_img:
                image_path = os.path.join(images_dir, f"{rid}.png")
                # 1x1 transparent PNG. Synthetic smoke tests use the dummy
                # backend, so this only needs to be a valid local image path.
                png = (
                    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAA"
                    "AAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
                )
                with open(image_path, "wb") as f:
                    f.write(base64.b64decode(png))
            ex = {
                "question": f"[synthetic] Which option is correct for item {rid}?",
                "choices": [f"option {index_to_letter(j)}" for j in range(n_opt)],
                "answer": ans,
                "subject": rng.choice(subjects),
                "grade": rng.choice(grades),
                "topic": "synthetic-topic",
                "lecture": "synthetic lecture text.",
                "hint": "synthetic hint.",
                "solution": f"The correct answer is {index_to_letter(ans)} by construction.",
            }
            out[split].append(_record(ex, rid, split, image_path))
    return out


# --------------------------------------------------------------------------- #
def summarise(data: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for split, rows in data.items():
        subj = Counter(r["subject"] for r in rows)
        grade = Counter(r["grade"] for r in rows)
        summary[split] = {
            "n": len(rows),
            "n_with_image": sum(r["has_image"] for r in rows),
            "n_no_image": sum(not r["has_image"] for r in rows),
            "subjects": dict(subj),
            "grades": dict(grade),
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--synthetic", action="store_true",
                    help="force offline synthetic data (no datasets/network)")
    ap.add_argument("--allow-synthetic-fallback", action="store_true",
                    help="allow synthetic fallback if real ScienceQA loading fails")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg_get(cfg, "seed", 2026))
    set_seed(seed)

    processed_dir = ensure_dir(cfg_get(cfg, "paths.processed_dir", "data/processed"))
    sample_ids_dir = ensure_dir(cfg_get(cfg, "paths.sample_ids_dir", "data/sample_ids"))
    mode = cfg_get(cfg, "mode", "quick")

    allow_fallback = args.allow_synthetic_fallback or mode == "smoke"
    use_synth = args.synthetic
    if not use_synth:
        try:
            data = build_from_hf(cfg, seed)
        except Exception as e:  # network / datasets missing -> fall back
            if not allow_fallback:
                raise SystemExit(
                    f"[prepare] real ScienceQA load failed in mode={mode}: {e!r}. "
                    "Refusing synthetic fallback for non-smoke runs."
                )
            print(f"[prepare] HF load failed ({e!r}); falling back to synthetic data.")
            use_synth = True
    if use_synth:
        data = build_synthetic(cfg, seed)

    for split in SPLITS:
        rows = data[split]
        write_jsonl(os.path.join(processed_dir, f"{split}.jsonl"), rows)
        ids = [r["id"] for r in rows]
        save_json(os.path.join(sample_ids_dir, f"{mode}_{split}_ids.json"), ids)
        print(f"[prepare] {split}: {len(rows)} samples")

    summary = summarise(data)
    summary["_meta"] = {"mode": mode, "seed": seed, "synthetic": use_synth}
    save_json(os.path.join(processed_dir, "dataset_summary.json"), summary)
    print(f"[prepare] wrote dataset_summary.json (synthetic={use_synth})")


if __name__ == "__main__":
    main()
