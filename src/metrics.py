"""Metric functions shared by evaluate.py.

All metrics operate on a list of raw-prediction dicts (see infer_vlm.py schema):
each row has at least: parsed_answer, parse_ok, gold_answer, is_correct, confidence.
"""
from __future__ import annotations

from typing import Dict, List

# Readable labels for the report / figures
RUN_LABELS = {
    "text_only_base": "Text-only (base)",
    "direct_base": "Direct VLM (base)",
    "caption_base": "Caption+Answer (base)",
    "sc_base": "Self-Consistency (base)",
    "direct_lora": "Direct VLM (LoRA)",
    "sc_lora": "Self-Consistency (LoRA)",
    "usc_base": "USC (base)",
    "usc_lora": "USC-VLM (LoRA, full)",
    "usc_lora_no_verifier": "USC w/o verifier",
    "usc_lora_no_trigger": "USC w/o trigger (always verify)",
    "usc_lora_no_caption": "USC w/o caption",
    "usc_lora_no_image": "USC w/o image",
    "usc_lora_no_sc": "USC w/o self-consistency",
}


def accuracy(rows: List[Dict]) -> float:
    if not rows:
        return 0.0
    return sum(1 for r in rows if is_correct(r)) / len(rows)


def is_correct(row: Dict) -> bool:
    """Compute correctness from answers instead of trusting serialized flags."""
    pred = (row.get("parsed_answer") or "").strip().upper()
    gold = (row.get("gold_answer") or "").strip().upper()
    return bool(pred and gold and pred == gold)


def valid_answer_rate(rows: List[Dict]) -> float:
    if not rows:
        return 0.0
    return sum(1 for r in rows if r.get("parse_ok")) / len(rows)


def macro_f1(rows: List[Dict]) -> float:
    """Macro-averaged F1 over the gold label set (pure python, no sklearn dep)."""
    if not rows:
        return 0.0
    y_true = [r.get("gold_answer", "") for r in rows]
    y_pred = [r.get("parsed_answer", "") or "NA" for r in rows]
    labels = sorted(set(y_true))
    if not labels:
        return 0.0
    f1s = []
    for lab in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p != lab)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return float(sum(f1s) / len(f1s))


def ece(rows: List[Dict], n_bins: int = 10) -> float:
    """Expected Calibration Error using confidence vs correctness."""
    items = [(float(r.get("confidence", 0.0)), is_correct(r)) for r in rows]
    if not items:
        return 0.0
    n = len(items)
    total = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        bucket = [(c, ok) for c, ok in items if (c > lo and c <= hi) or (b == 0 and c == 0.0)]
        if not bucket:
            continue
        conf = sum(c for c, _ in bucket) / len(bucket)
        acc = sum(1 for _, ok in bucket if ok) / len(bucket)
        total += (len(bucket) / n) * abs(acc - conf)
    return round(total, 4)


def brier(rows: List[Dict]) -> float:
    """Binary (confidence vs correctness) Brier score."""
    if not rows:
        return 0.0
    return round(sum((float(r.get("confidence", 0.0)) - (1.0 if is_correct(r) else 0.0)) ** 2
                     for r in rows) / len(rows), 4)


def selective_accuracy(rows: List[Dict], coverage: float) -> float:
    """Accuracy on the most-confident `coverage` fraction of samples."""
    if not rows:
        return 0.0
    ordered = sorted(rows, key=lambda r: float(r.get("confidence", 0.0)), reverse=True)
    k = max(1, int(round(coverage * len(ordered))))
    top = ordered[:k]
    return round(sum(1 for r in top if is_correct(r)) / len(top), 4)


def uncertainty_error_corr(rows: List[Dict]) -> float:
    """Correlation between (1 - confidence) and error indicator."""
    try:
        import numpy as np
    except Exception:
        return 0.0
    if len(rows) < 3:
        return 0.0
    unc = np.array([1.0 - float(r.get("confidence", 0.0)) for r in rows])
    err = np.array([0.0 if is_correct(r) else 1.0 for r in rows])
    if unc.std() == 0 or err.std() == 0:
        return 0.0
    return round(float(np.corrcoef(unc, err)[0, 1]), 4)


def avg_timing(rows: List[Dict]) -> Dict[str, float]:
    if not rows:
        return {"avg_seconds": 0.0, "avg_tokens": 0.0}
    s = sum(float(r.get("timing", {}).get("seconds", 0.0)) for r in rows) / len(rows)
    t = sum(float(r.get("timing", {}).get("generated_tokens", 0.0)) for r in rows) / len(rows)
    return {"avg_seconds": round(s, 4), "avg_tokens": round(t, 2)}


def summary_row(run_id: str, rows: List[Dict]) -> Dict:
    timing = avg_timing(rows)
    model_names = sorted({str(r.get("model_name", "")) for r in rows if r.get("model_name")})
    return {
        "run_id": run_id,
        "model_label": RUN_LABELS.get(run_id, run_id),
        "model_name": ";".join(model_names),
        "backend_is_dummy": any("dummy" in name.lower() for name in model_names),
        "n": len(rows),
        "accuracy": round(accuracy(rows), 4),
        "macro_f1": round(macro_f1(rows), 4),
        "valid_answer_rate": round(valid_answer_rate(rows), 4),
        "ece": ece(rows),
        "brier": brier(rows),
        "avg_seconds": timing["avg_seconds"],
        "avg_tokens": timing["avg_tokens"],
    }
