"""Build LoRA SFT data from processed ScienceQA train/valid splits.

Produces two formats:
  1. messages JSONL  (data/processed/sft_{train,valid}.jsonl)      -> src/train_lora.py
  2. ShareGPT JSON   (data/processed/sft_{train,valid}_llamafactory.json) -> LLaMA-Factory

Target text teaches the strict answer format:
    Answer: <letter>
    Reason: <short explanation>
The reason is derived from the ScienceQA `explanation`/`solution` (training split
only). Validation/test prompts never receive gold answers or explanations.

Usage:
  python src/build_sft_data.py --config configs/lora.yaml --processed data/processed
"""
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, List

from prompts import build_prompt
from utils import cfg_get, ensure_dir, load_config, read_jsonl, write_jsonl


def short_reason(rec: Dict) -> str:
    """First sentence of the explanation, capped; fall back to a generic line."""
    expl = (rec.get("explanation") or rec.get("lecture") or "").strip()
    if not expl:
        return f"Option {rec.get('answer_letter','')} is best supported by the question."
    first = re.split(r"(?<=[.!?。！？])\s+", expl)[0]
    return (first[:200] + " ...") if len(first) > 200 else first


def target_text(rec: Dict) -> str:
    return f"Answer: {rec['answer_letter']}\nReason: {short_reason(rec)}"


def build(records: List[Dict]):
    messages_rows, sharegpt_rows = [], []
    for rec in records:
        if not rec.get("answer_letter"):
            continue
        prompt = build_prompt(rec, "direct")     # no gold leakage (direct prompt)
        tgt = target_text(rec)
        img = rec.get("image_path") or ""

        # format 1: messages JSONL for the custom trainer
        messages_rows.append({
            "id": rec["id"],
            "image": img or None,
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": tgt},
            ],
        })

        # format 2: ShareGPT for LLaMA-Factory (<image> tag when an image exists)
        human = ("<image>\n" + prompt) if img else prompt
        row = {
            "conversations": [
                {"from": "human", "value": human},
                {"from": "gpt", "value": tgt},
            ]
        }
        if img:
            row["images"] = [img]
        sharegpt_rows.append(row)
    return messages_rows, sharegpt_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lora.yaml")
    ap.add_argument("--processed", default="data/processed")
    args = ap.parse_args()
    load_config(args.config)  # validate config exists

    out_dir = ensure_dir(args.processed)
    for split in ("train", "valid"):
        recs = read_jsonl(os.path.join(args.processed, f"{split}.jsonl"))
        if not recs:
            print(f"[sft] no {split}.jsonl found, skipping")
            continue
        messages_rows, sharegpt_rows = build(recs)

        write_jsonl(os.path.join(out_dir, f"sft_{split}.jsonl"), messages_rows)
        lf_path = os.path.join(out_dir, f"sft_{split}_llamafactory.json")
        with open(lf_path, "w", encoding="utf-8") as f:
            json.dump(sharegpt_rows, f, ensure_ascii=False, indent=2)
        print(f"[sft] {split}: {len(messages_rows)} examples "
              f"-> sft_{split}.jsonl + sft_{split}_llamafactory.json")


if __name__ == "__main__":
    main()
