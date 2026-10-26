"""Evaluation metrics: per-class P/R/F1, macro-F1, confusion matrix, per-event macro-F1, calibration error."""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from data import CLASS_NAMES

LABELS = list(range(len(CLASS_NAMES)))


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def evaluate(probs: np.ndarray, y: np.ndarray, events: np.ndarray | None = None) -> dict:
    pred = probs.argmax(1)
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    out = {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f.mean()),
        # xView2-style damage score: harmonic mean of the per-class F1 values
        "harmonic_f1": float(len(f) / np.sum(1 / np.maximum(f, 1e-6))),
        "ece": ece(probs, y),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(n[i])}
                      for i, c in enumerate(CLASS_NAMES)},
        "confusion": confusion_matrix(y, pred, labels=LABELS).tolist(),
    }
    if events is not None:
        # macro over the classes actually present in each event (some events have no minor damage at all)
        out["per_event"] = {}
        for e in np.unique(events):
            m = events == e
            present = sorted(set(y[m].tolist()))
            out["per_event"][str(e)] = {
                "n": int(m.sum()),
                "macro_f1_present": float(f1_score(y[m], pred[m], labels=present, average="macro", zero_division=0)),
                "accuracy": float((pred[m] == y[m]).mean()),
            }
    return out
