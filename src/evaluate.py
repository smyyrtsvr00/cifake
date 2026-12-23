"""Ortak değerlendirme: tüm modeller (SVM, CNN-RGB, CNN-Laplacian) aynı metrikleri
aynı CSV formatında (results/metrics.csv) kaydeder. FAKE (1) pozitif sınıftır.
"""
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = PROJECT_ROOT / "results" / "metrics.csv"

FIELDS = ["model", "condition", "accuracy", "precision", "recall", "f1",
          "tn", "fp", "fn", "tp", "train_time_s", "infer_time_ms_per_img", "n"]


def compute_metrics(y_true, y_pred, model, condition,
                    train_time_s=None, infer_time_s=None):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    n = len(y_true)
    return {
        "model": model,
        "condition": condition,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "train_time_s": None if train_time_s is None else round(train_time_s, 2),
        "infer_time_ms_per_img": None if infer_time_s is None else round(1000 * infer_time_s / n, 4),
        "n": n,
    }


def save_metrics(rows, path=RESULTS_CSV):
    """Aynı (model, condition) satırlarının üzerine yazar, diğerlerini korur."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if path.exists():
        with open(path) as f:
            existing = list(csv.DictReader(f))
    keys = {(r["model"], r["condition"]) for r in rows}
    existing = [r for r in existing if (r["model"], r["condition"]) not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(existing + list(rows))


def print_table(rows):
    print(f"{'model':16s} {'condition':10s} {'acc':>6s} {'prec':>6s} {'rec':>6s} {'f1':>6s}")
    for r in rows:
        print(f"{r['model']:16s} {r['condition']:10s} {r['accuracy']:6.4f} "
              f"{r['precision']:6.4f} {r['recall']:6.4f} {r['f1']:6.4f}")
