"""Part C Stage 2: abnormal-basket detectors. Statistics are learned on the training set only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

SEED = 42
ANOM_FEATURES = ["items", "order_value_inr", "value_per_item"]


def anomaly_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[["items", "order_value_inr"]].astype(float).copy()
    X["value_per_item"] = X["order_value_inr"] / X["items"].where(X["items"] > 0)
    return X[ANOM_FEATURES]


class RobustZ:
    """Flag a row if |0.6745 (x - median) / MAD| > threshold on any feature (median/MAD from fit data)."""

    def __init__(self, threshold: float = 3.5):
        self.threshold = threshold

    def fit(self, df: pd.DataFrame) -> "RobustZ":
        X = anomaly_features(df)
        self.median_ = X.median(); self.mad_ = (X - self.median_).abs().median().replace(0, np.nan)
        return self

    def score(self, df: pd.DataFrame) -> pd.Series:
        z = (0.6745 * (anomaly_features(df) - self.median_) / self.mad_).abs()
        return z.max(axis=1).fillna(0)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.score(df) > self.threshold).to_numpy()


def make_isolation_forest() -> IsolationForest:
    return IsolationForest(n_estimators=200, contamination=0.01, random_state=SEED)


def prf(y, pred) -> dict:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}
