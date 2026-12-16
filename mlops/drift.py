"""Population stability index, KS test and drift scenarios (spec E v1, REQ-E-10, REQ-E-11).

Bins are fixed on the training reference only. PSI = sum((cur - ref) * ln(cur / ref)), shares floored at 1e-4.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

EPS = 1e-4
WATCH, ALERT = 0.1, 0.2
NUMERIC = ["items", "order_value_inr", "distance_km", "rider_load"]
CATEGORICAL = ["city", "weather", "payment_mode", "promo_used"]
SEED = 42
SCENARIOS = {
    "S0": "test set as is",
    "S1": "monsoon: heavy_rain resampled to 40% of orders",
    "S2": "long-haul: orders over 5 km resampled to twice their share",
    "S3": "price inflation: order_value_inr x 1.25",
}


def _numeric_edges(ref: pd.Series, bins: int = 10) -> np.ndarray:
    edges = np.unique(np.quantile(ref.dropna().astype(float), np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def _shares_numeric(x: pd.Series, edges: np.ndarray) -> np.ndarray:
    x = x.dropna().astype(float)
    counts = np.histogram(x, edges)[0]
    return counts / max(len(x), 1)


def _shares_categorical(x: pd.Series, cats: list) -> np.ndarray:
    x = x.dropna()
    s = [float((x == c).mean()) if len(x) else 0.0 for c in cats]
    return np.array(s + [max(0.0, 1.0 - sum(s))])  # last bucket: "other" (unseen categories)


def psi(ref: pd.Series, cur: pd.Series, kind: str = "numeric") -> float:
    if kind == "numeric":
        edges = _numeric_edges(ref)
        r, c = _shares_numeric(ref, edges), _shares_numeric(cur, edges)
    elif kind == "categorical":
        cats = sorted(ref.dropna().unique().tolist())
        r, c = _shares_categorical(ref, cats), _shares_categorical(cur, cats)
    else:
        raise ValueError(f"unknown kind {kind!r}")
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def status(value: float) -> str:
    return "alert" if value >= ALERT else "watch" if value >= WATCH else "stable"


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame, numeric: list[str] = NUMERIC,
                categorical: list[str] = CATEGORICAL) -> pd.DataFrame:
    rows = []
    for f in numeric:
        v = psi(ref[f], cur[f], "numeric")
        ks = ks_2samp(ref[f].dropna(), cur[f].dropna()).pvalue
        rows.append({"feature": f, "kind": "numeric", "psi": v, "status": status(v), "ks_p": float(ks)})
    for f in categorical:
        v = psi(ref[f].astype(str), cur[f].astype(str), "categorical")
        rows.append({"feature": f, "kind": "categorical", "psi": v, "status": status(v), "ks_p": np.nan})
    return pd.DataFrame(rows)


def _resample_share(df: pd.DataFrame, mask: pd.Series, share: float, seed: int) -> pd.DataFrame:
    """Resample rows with replacement so that `mask` rows make up `share` of a same-size frame (labels kept)."""
    rng = np.random.default_rng(seed)
    n = len(df)
    k = int(round(share * n))
    inside, outside = df[mask.to_numpy()], df[~mask.to_numpy()]
    a = inside.iloc[rng.integers(0, len(inside), k)]
    b = outside.iloc[rng.integers(0, len(outside), n - k)]
    return pd.concat([a, b]).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def make_scenario(test: pd.DataFrame, name: str, seed: int = SEED) -> pd.DataFrame:
    if name == "S0":
        return test.copy()
    if name == "S1":
        return _resample_share(test, test["weather"] == "heavy_rain", 0.40, seed)
    if name == "S2":
        long = test["distance_km"] > 5
        return _resample_share(test, long, 2 * float(long.mean()), seed)
    if name == "S3":
        out = test.copy()
        out["order_value_inr"] = out["order_value_inr"] * 1.25
        return out
    raise ValueError(f"unknown scenario {name!r}")
