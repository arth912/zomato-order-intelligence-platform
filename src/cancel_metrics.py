"""Cancellation-model metrics: hand-computed scores, Gini, and the business-cost sweep."""
from __future__ import annotations

import numpy as np
import pandas as pd

FN_COST, FP_COST = 120.0, 15.0


def confusion(y, pred):
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    return tn, fp, fn, tp


def hand_metrics(y, pred) -> dict:
    tn, fp, fn, tp = confusion(y, pred)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def gini_impurity(y) -> float:
    y = np.asarray(y)
    _, counts = np.unique(y, return_counts=True)
    return float(1 - ((counts / counts.sum()) ** 2).sum())


def cost_per_1000(y, pred, fn_cost: float = FN_COST, fp_cost: float = FP_COST) -> float:
    _, fp, fn, _ = confusion(y, pred)
    return (fn_cost * fn + fp_cost * fp) / len(y) * 1000.0


def cost_sweep(y, proba, fn_cost: float = FN_COST, fp_cost: float = FP_COST) -> pd.DataFrame:
    y, proba = np.asarray(y), np.asarray(proba)
    rows = []
    for t in np.round(np.arange(0.05, 0.9501, 0.01), 2):
        pred = (proba >= t).astype(int)
        rows.append((float(t), cost_per_1000(y, pred, fn_cost, fp_cost)))
    return pd.DataFrame(rows, columns=["threshold", "cost_per_1000"])
