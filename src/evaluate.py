"""Compute metrics from raw predictions and write result CSVs.

Outputs (results/):
  summary_metrics.csv      one row per run (accuracy, F1, valid rate, ECE, Brier, timing)
  ablation_metrics.csv     USC ablations with deltas vs the full USC-VLM run
  group_metrics.csv        accuracy broken down by image / subject / grade
  calibration_metrics.csv  ECE, Brier, selective accuracy, uncertainty-error corr

Usage:
  python src/evaluate.py --config configs/quick.yaml
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
from collections import defaultdict
from typing import Dict, List

import metrics as M
from utils import cfg_get, ensure_dir, load_config, read_jsonl

# Preferred display order in summary table
ORDER = ["text_only_base", "direct_base", "caption_base", "sc_base",
         "direct_lora", "sc_lora", "usc_base", "usc_lora",
         "usc_lora_no_image", "usc_lora_no_caption", "usc_lora_no_sc",
         "usc_lora_no_verifier", "usc_lora_no_trigger"]


def load_runs(raw_dir: str) -> Dict[str, List[Dict]]:
    """Load every test-split run file (skip *.valid.jsonl)."""
    runs: Dict[str, List[Dict]] = {}
    for path in sorted(glob.glob(os.path.join(raw_dir, "*.jsonl"))):
        base = os.path.basename(path)
        if base.endswith(".valid.jsonl"):
            continue
        run_id = base[: -len(".jsonl")]
        runs[run_id] = read_jsonl(path)
    return runs


def order_key(run_id: str) -> int:
    return ORDER.index(run_id) if run_id in ORDER else len(ORDER)


def build_summary(runs: Dict[str, List[Dict]]) -> List[Dict]:
    rows = [M.summary_row(rid, r) for rid, r in runs.items()]
    rows.sort(key=lambda d: order_key(d["run_id"]))
    return rows


def build_ablation(runs: Dict[str, List[Dict]]) -> List[Dict]:
    main_id = "usc_lora" if "usc_lora" in runs else (
        "usc_base" if "usc_base" in runs else None)
    abl_ids = [r for r in runs if r == "usc_lora" or r.startswith("usc_lora_no_")]
    if not abl_ids:
        return []
    main_acc = M.accuracy(runs[main_id]) if main_id else 0.0
    main_f1 = M.macro_f1(runs[main_id]) if main_id else 0.0
    rows = []
    for rid in sorted(abl_ids, key=order_key):
        r = runs[rid]
        acc, f1 = M.accuracy(r), M.macro_f1(r)
        rows.append({
            "method": M.RUN_LABELS.get(rid, rid),
            "run_id": rid,
            "accuracy": round(acc, 4),
            "macro_f1": round(f1, 4),
            "ece": M.ece(r),
            "brier": M.brier(r),
            "delta_acc_vs_main": round(acc - main_acc, 4),
            "delta_f1_vs_main": round(f1 - main_f1, 4),
        })
    return rows


def build_groups(runs: Dict[str, List[Dict]]) -> List[Dict]:
    focus = [rid for rid in ("usc_lora", "direct_base", "direct_lora") if rid in runs]
    rows = []
    for rid in focus:
        r = runs[rid]
        # by image presence
        for has_img, label in [(True, "image"), (False, "no_image")]:
            sub = [x for x in r if bool(x.get("has_image")) == has_img]
            if sub:
                rows.append({"run_id": rid, "group_type": "image",
                             "group_value": label, "n": len(sub),
                             "accuracy": round(M.accuracy(sub), 4)})
        # by subject and grade
        for gtype in ("subject", "grade"):
            buckets = defaultdict(list)
            for x in r:
                buckets[x.get(gtype, "") or "unknown"].append(x)
            for val, sub in sorted(buckets.items()):
                rows.append({"run_id": rid, "group_type": gtype,
                             "group_value": val, "n": len(sub),
                             "accuracy": round(M.accuracy(sub), 4)})
    return rows


def build_calibration(runs: Dict[str, List[Dict]]) -> List[Dict]:
    rows = []
    for rid in sorted(runs, key=order_key):
        r = runs[rid]
        rows.append({
            "run_id": rid,
            "model_label": M.RUN_LABELS.get(rid, rid),
            "ece": M.ece(r),
            "brier": M.brier(r),
            "sel_acc@50": M.selective_accuracy(r, 0.5),
            "sel_acc@70": M.selective_accuracy(r, 0.7),
            "sel_acc@90": M.selective_accuracy(r, 0.9),
            "unc_err_corr": M.uncertainty_error_corr(r),
        })
    return rows


HEADERS = {
    "summary_metrics.csv": [
        "run_id", "model_label", "model_name", "backend_is_dummy", "n", "accuracy",
        "macro_f1", "valid_answer_rate", "ece", "brier", "avg_seconds", "avg_tokens",
    ],
    "ablation_metrics.csv": [
        "method", "run_id", "accuracy", "macro_f1", "ece", "brier",
        "delta_acc_vs_main", "delta_f1_vs_main",
    ],
    "group_metrics.csv": ["run_id", "group_type", "group_value", "n", "accuracy"],
    "calibration_metrics.csv": [
        "run_id", "model_label", "ece", "brier", "sel_acc@50", "sel_acc@70",
        "sel_acc@90", "unc_err_corr",
    ],
}


def write_csv(path: str, rows: List[Dict], fieldnames: List[str]) -> None:
    if rows:
        fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def rows_to_table(rows: List[Dict]) -> str:
    if not rows:
        return ""
    cols = list(rows[0].keys())
    widths = {c: max(len(str(c)), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    out = [" ".join(str(c).ljust(widths[c]) for c in cols)]
    for r in rows:
        out.append(" ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols))
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    raw_dir = cfg_get(cfg, "paths.raw_pred_dir", "results/raw_predictions")
    results_dir = ensure_dir(cfg_get(cfg, "paths.results_dir", "results"))
    runs = load_runs(raw_dir)
    if not runs:
        raise SystemExit(f"No prediction files in {raw_dir}; run infer_vlm.py first.")

    outputs = {
        "summary_metrics.csv": build_summary(runs),
        "ablation_metrics.csv": build_ablation(runs),
        "group_metrics.csv": build_groups(runs),
        "calibration_metrics.csv": build_calibration(runs),
    }
    for fname, rows in outputs.items():
        path = os.path.join(results_dir, fname)
        write_csv(path, rows, HEADERS[fname])
        print(f"[eval] wrote {path} ({len(rows)} rows)")
        if fname == "summary_metrics.csv":
            print(rows_to_table(rows))


if __name__ == "__main__":
    main()
