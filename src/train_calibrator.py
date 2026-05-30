"""Lightweight confidence calibrator (logistic regression).

Maps per-sample uncertainty features -> P(correct). Trained on the VALIDATION
USC predictions, applied to TEST. Used to (a) replace the raw top-vote-ratio
confidence with a calibrated probability for ECE / selective-prediction metrics,
and (b) optionally serve as the verifier trigger signal.
"""
from __future__ import annotations

import pickle
from typing import List, Optional

# Order matters: keep consistent between fit and predict.
FEATURES = ["vote_entropy", "top1_ratio", "vote_margin", "direct_sc_agree",
            "caption_direct_agree", "parse_fail_rate", "has_image"]


def row_features(row: dict) -> List[float]:
    unc = row.get("uncertainty", {}) or {}
    return [
        float(unc.get("vote_entropy", 0.0)),
        float(unc.get("top1_ratio", 1.0)),
        float(unc.get("vote_margin", 1.0)),
        float(int(bool(unc.get("direct_sc_agree")))),
        float(int(bool(unc.get("caption_direct_agree")))),
        float(unc.get("parse_fail_rate", 0.0)),
        float(int(bool(row.get("has_image")))),
    ]


def row_correct(row: dict) -> int:
    pred = (row.get("parsed_answer") or "").strip().upper()
    gold = (row.get("gold_answer") or "").strip().upper()
    return int(bool(pred and gold and pred == gold))


class LogRegNP:
    """Minimal numpy logistic regression (fallback when sklearn is unavailable).

    Standardises features, then runs gradient descent on the L2-regularised
    logistic loss. Picklable so it can be saved like an sklearn estimator.
    """

    def __init__(self, lr: float = 0.5, iters: int = 800, l2: float = 1e-3):
        self.lr, self.iters, self.l2 = lr, iters, l2
        self.w = None
        self.b = 0.0
        self.mean = None
        self.std = None

    def fit(self, X, y):
        import numpy as np

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-8
        Xs = (X - self.mean) / self.std
        n, d = Xs.shape
        self.w = np.zeros(d)
        for _ in range(self.iters):
            z = Xs @ self.w + self.b
            p = 1.0 / (1.0 + np.exp(-z))
            grad_w = Xs.T @ (p - y) / n + self.l2 * self.w
            grad_b = float((p - y).mean())
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
        return self

    def predict_proba(self, X):
        import numpy as np

        X = np.asarray(X, dtype=float)
        Xs = (X - self.mean) / self.std
        p = 1.0 / (1.0 + np.exp(-(Xs @ self.w + self.b)))
        return np.column_stack([1 - p, p])


class ConstantCalibrator:
    """Dependency-free fallback: every sample gets validation accuracy."""

    def __init__(self, p: float):
        self.p = float(p)

    def predict_proba(self, X):
        return [[1.0 - self.p, self.p] for _ in X]


def fit(valid_rows: List[dict]):
    """Fit a logistic-regression calibrator. Returns None if not trainable.

    Prefers scikit-learn; falls back to a numpy implementation if sklearn is
    not installed so the pipeline still runs (e.g. CPU smoke tests).
    """
    rows = [r for r in valid_rows if r.get("uncertainty")]
    if len(rows) < 10:
        return None
    X = [row_features(r) for r in rows]
    y = [row_correct(r) for r in rows]
    if len(set(y)) < 2:           # need both correct and incorrect examples
        return None
    try:
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(max_iter=1000, C=1.0)
        model.fit(X, y)
        return model
    except Exception:
        try:
            return LogRegNP().fit(X, y)
        except Exception:
            return ConstantCalibrator(sum(y) / len(y))


def predict_confidence(model, rows: List[dict]) -> List[float]:
    """Calibrated P(correct) per row; falls back to existing confidence."""
    if model is None:
        return [float(r.get("confidence", 0.0)) for r in rows]
    X = [row_features(r) for r in rows]
    proba = model.predict_proba(X)
    return [float(p[1]) for p in proba]


def save(model, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump({"model": model, "features": FEATURES}, f)


def load(path: str) -> Optional[object]:
    with open(path, "rb") as f:
        return pickle.load(f)["model"]
