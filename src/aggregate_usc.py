"""USC aggregation step: fit the confidence calibrator and apply it.

For every USC/SC run that has both a validation and a test prediction file, this
trains the calibrator on the validation rows and rewrites the test rows so that
`confidence` becomes the calibrated P(correct) (the raw top-vote ratio is kept as
`confidence_raw`). Pure Python + scikit-learn, so it runs on CPU after the GPU
inference is finished.

Run AFTER infer_vlm.py and BEFORE evaluate.py.

Usage:
  python src/aggregate_usc.py --config configs/quick.yaml
"""
from __future__ import annotations

import argparse
import glob
import os
from typing import Dict, List

import train_calibrator as C
from utils import (
    cfg_get,
    ensure_dir,
    load_config,
    read_jsonl,
    save_json,
    write_jsonl,
)


def _ece(rows: List[Dict], key: str = "confidence", n_bins: int = 10) -> float:
    items = []
    for r in rows:
        pred = (r.get("parsed_answer") or "").strip().upper()
        gold = (r.get("gold_answer") or "").strip().upper()
        items.append((float(r.get(key, 0.0)), bool(pred and gold and pred == gold)))
    if not items:
        return 0.0
    n, total = len(items), 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        bucket = [(c, ok) for c, ok in items if (lo < c <= hi) or (b == 0 and c == 0.0)]
        if bucket:
            conf = sum(c for c, _ in bucket) / len(bucket)
            acc = sum(1 for _, ok in bucket if ok) / len(bucket)
            total += (len(bucket) / n) * abs(acc - conf)
    return round(total, 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    if cfg_get(cfg, "usc.calibrator", "logistic") == "none":
        print("[usc] calibrator disabled in config; nothing to do.")
        return

    raw_dir = cfg_get(cfg, "paths.raw_pred_dir", "results/raw_predictions")
    results_dir = ensure_dir(cfg_get(cfg, "paths.results_dir", "results"))
    cal_dir = ensure_dir(os.path.join(results_dir, "calibrator"))

    report: Dict[str, Dict] = {}
    # any test run that has uncertainty + a matching valid file is calibratable
    for test_path in sorted(glob.glob(os.path.join(raw_dir, "*.jsonl"))):
        base = os.path.basename(test_path)
        if base.endswith(".valid.jsonl"):
            continue
        run_id = base[: -len(".jsonl")]
        if not (run_id.startswith("usc") or run_id.startswith("sc")):
            continue
        valid_path = os.path.join(raw_dir, f"{run_id}.valid.jsonl")
        if not os.path.exists(valid_path):
            continue

        valid_rows = read_jsonl(valid_path)
        test_rows = read_jsonl(test_path)
        model = C.fit(valid_rows)
        if model is None:
            report[run_id] = {"calibrated": False, "reason": "insufficient or single-class valid data"}
            continue

        ece_before = _ece(test_rows, "confidence")
        new_conf = C.predict_confidence(model, test_rows)
        for r, c in zip(test_rows, new_conf):
            r["confidence_raw"] = r.get("confidence")
            r["confidence"] = round(float(c), 4)
            r["calibrated"] = True
        write_jsonl(test_path, test_rows)
        C.save(model, os.path.join(cal_dir, f"{run_id}.pkl"))
        ece_after = _ece(test_rows, "confidence")
        report[run_id] = {
            "calibrated": True,
            "n_valid": len(valid_rows),
            "n_test": len(test_rows),
            "ece_before": ece_before,
            "ece_after": ece_after,
        }
        print(f"[usc] {run_id}: calibrated (ECE {ece_before} -> {ece_after})")

    save_json(os.path.join(results_dir, "calibration_report.json"), report)
    if not report:
        print("[usc] no calibratable runs found (need usc*/sc* with a .valid.jsonl).")


if __name__ == "__main__":
    main()
