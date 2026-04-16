"""
evaluate.py — Evaluation metrics and per-model reporting.

Computes:
  - AUROC
  - Average Precision (area under PR curve)
  - F1, Precision, Recall at optimal threshold (maximise F1)
  - Confusion matrix
"""
import numpy as np
import json
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_curve, f1_score,
    precision_score, recall_score, confusion_matrix,
)
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import OUTPUT_DIR


def optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find probability threshold that maximises F1 on the given split."""
    prec, rec, thresh = precision_recall_curve(y_true, y_prob)
    f1s = np.where((prec + rec) == 0, 0, 2 * prec * rec / (prec + rec + 1e-9))
    best = np.argmax(f1s[:-1])         # last element has no threshold
    return float(thresh[best])


def evaluate_model(name: str, y_true: np.ndarray,
                   y_prob: np.ndarray) -> dict:
    """
    Compute all metrics for a single model.

    Args:
        name   : Human-readable model name.
        y_true : Ground-truth labels (0/1).
        y_prob : Predicted fraud probabilities.

    Returns:
        dict of metric name → value
    """
    auroc  = roc_auc_score(y_true, y_prob)
    ap     = average_precision_score(y_true, y_prob)
    thresh = optimal_threshold(y_true, y_prob)
    y_pred = (y_prob >= thresh).astype(int)

    f1    = f1_score(y_true, y_pred, zero_division=0)
    prec  = precision_score(y_true, y_pred, zero_division=0)
    rec   = recall_score(y_true, y_pred, zero_division=0)
    cm    = confusion_matrix(y_true, y_pred).tolist()
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]

    results = {
        "model":         name,
        "auroc":         round(auroc, 4),
        "avg_precision": round(ap,    4),
        "f1":            round(f1,    4),
        "precision":     round(prec,  4),
        "recall":        round(rec,   4),
        "threshold":     round(thresh,4),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "confusion_matrix": cm,
    }

    _print_report(results)
    return results


def _print_report(r: dict):
    print(f"\n{'─'*45}")
    print(f"  Model     : {r['model']}")
    print(f"  AUROC     : {r['auroc']:.4f}")
    print(f"  Avg Prec  : {r['avg_precision']:.4f}")
    print(f"  F1        : {r['f1']:.4f}   (thresh={r['threshold']:.3f})")
    print(f"  Precision : {r['precision']:.4f}")
    print(f"  Recall    : {r['recall']:.4f}")
    print(f"  TP={r['TP']}  FP={r['FP']}  TN={r['TN']}  FN={r['FN']}")
    print(f"{'─'*45}")


def save_metrics(all_results: list):
    """Persist all model results to outputs/metrics.json."""
    out = OUTPUT_DIR / "metrics.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n✓ Metrics → {out}")
