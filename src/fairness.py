"""Group fairness metrics for the served models (spec E v1, REQ-E-12, REQ-E-13).

Reports aggregates per group only; never rows or identifiers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_POSITIVES = 20


def _rates(y: np.ndarray, yhat: np.ndarray) -> dict:
    tp = int(((yhat == 1) & (y == 1)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())
    return {
        "n": len(y), "positives": tp + fn, "flag_rate": (tp + fp) / len(y) if len(y) else np.nan,
        "tpr": tp / (tp + fn) if tp + fn else np.nan, "fpr": fp / (fp + tn) if fp + tn else np.nan,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
    }


def group_metrics(y, yhat, groups, min_positives: int = MIN_POSITIVES) -> pd.DataFrame:
    y, yhat, groups = np.asarray(y).astype(int), np.asarray(yhat).astype(int), np.asarray(groups)
    rows = {}
    for g in sorted(pd.unique(groups)):
        m = groups == g
        r = _rates(y[m], yhat[m])
        r["insufficient"] = r["positives"] < min_positives
        rows[g] = r
    return pd.DataFrame.from_dict(rows, orient="index")


def _gap_values(y, yhat, groups, min_positives) -> dict:
    t = group_metrics(y, yhat, groups, min_positives)
    ok = t[~t["insufficient"]]
    out = {}
    for m in ["tpr", "fpr", "flag_rate"]:
        src = ok if m == "tpr" else t
        vals = src[m].dropna()
        out[m] = (float(vals.max() - vals.min()) if len(vals) >= 2 else np.nan, list(src.index))
    return out


def gaps(y, yhat, groups, min_positives: int = MIN_POSITIVES, n_boot: int = 1000, seed: int = 42) -> dict:
    """Max - min gap per metric, with a 95% percentile bootstrap interval (resampling orders)."""
    y, yhat, groups = np.asarray(y).astype(int), np.asarray(yhat).astype(int), np.asarray(groups)
    point = _gap_values(y, yhat, groups, min_positives)
    rng = np.random.default_rng(seed)
    boots: dict[str, list[float]] = {m: [] for m in point}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        b = _gap_values(y[i], yhat[i], groups[i], min_positives)
        for m in point:
            if not np.isnan(b[m][0]):
                boots[m].append(b[m][0])
    out = {}
    for m, (gap, used) in point.items():
        ci = (float(np.percentile(boots[m], 2.5)), float(np.percentile(boots[m], 97.5))) if boots[m] else (np.nan, np.nan)
        out[m] = {"gap": gap, "ci": ci, "groups_used": [str(g) for g in used]}
    return out


def regression_group_metrics(y, pred, groups) -> pd.DataFrame:
    y, pred, groups = np.asarray(y, float), np.asarray(pred, float), np.asarray(groups)
    rows = {}
    for g in sorted(pd.unique(groups)):
        m = groups == g
        err = pred[m] - y[m]
        rows[g] = {"n": int(m.sum()), "rmse": float(np.sqrt(np.mean(err ** 2))), "mean_signed_error": float(err.mean())}
    return pd.DataFrame.from_dict(rows, orient="index")


def group_thresholds(prob, y, groups, target_fpr: float, grid=None) -> dict:
    """Per group, the grid threshold whose FPR (on the data given: training OOF) is closest to target_fpr."""
    prob, y, groups = np.asarray(prob, float), np.asarray(y).astype(int), np.asarray(groups)
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2) if grid is None else np.asarray(grid)
    out = {}
    for g in sorted(pd.unique(groups)):
        neg = prob[(groups == g) & (y == 0)]
        diffs = [abs(float((neg >= t).mean()) - target_fpr) if len(neg) else np.inf for t in grid]
        out[str(g)] = float(grid[int(np.argmin(diffs))])
    return out
