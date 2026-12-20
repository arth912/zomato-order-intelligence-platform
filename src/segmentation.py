"""Part C Stage 1: customer segmentation (KMeans on standardised behaviour features)."""
from __future__ import annotations

from itertools import combinations
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
SEG_FEATURES = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]


def make_segment_pipeline(k: int, seed: int = SEED) -> Pipeline:
    """StandardScaler -> KMeans(n_init=10). Fit on `df[SEG_FEATURES]` only (no ids, no city)."""
    return Pipeline([("scale", StandardScaler()), ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=seed))])


def k_sweep(df: pd.DataFrame, ks: Iterable[int]) -> pd.DataFrame:
    X = df[SEG_FEATURES]
    rows = []
    for k in ks:
        pipe = make_segment_pipeline(k).fit(X)
        Xs = pipe.named_steps["scale"].transform(X)
        rows.append({"k": k, "inertia": float(pipe.named_steps["kmeans"].inertia_),
                     "silhouette": float(silhouette_score(Xs, pipe.named_steps["kmeans"].labels_))})
    return pd.DataFrame(rows)


def choose_k(sweep: pd.DataFrame) -> int:
    return int(sweep.loc[sweep.silhouette.idxmax(), "k"])


def stability(df: pd.DataFrame, k: int, seeds: Iterable[int] = range(42, 47)) -> dict:
    X = df[SEG_FEATURES]
    labels = [make_segment_pipeline(k, s).fit_predict(X) for s in seeds]
    aris = [adjusted_rand_score(a, b) for a, b in combinations(labels, 2)]
    Xs = StandardScaler().fit_transform(X)
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xs)
    return {"min_seed_ari": float(min(aris)), "ward_ari": float(adjusted_rand_score(labels[0], ward))}


def _name(row: pd.Series, overall: pd.Series) -> tuple[str, str]:
    """Rule-based business name/action from how a segment deviates from the overall mean."""
    z = (row[SEG_FEATURES] - overall.mean()) / overall.std()
    top = z.abs().idxmax()
    if top == "late_night_share" and z[top] > 0 or top == "avg_order_value_inr" and z[top] > 0:
        return ("Premium late-night", "Late-night premium menus and priority riders after 10 pm; no discounts needed")
    if top in ("monthly_orders", "promo_share") and z[top] > 0:
        return ("Frequent deal-seekers", "Loyalty/subscription offer to replace per-order promos and protect margin")
    return ("Occasional light users", "Re-activation nudges with a small first-order-of-the-month incentive")


def profile(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    d = df[SEG_FEATURES].copy(); d["segment"] = labels
    prof = d.groupby("segment")[SEG_FEATURES].mean()
    prof.insert(0, "size", d.groupby("segment").size())
    prof.insert(1, "share", prof["size"] / len(d))
    names = [_name(r, df[SEG_FEATURES]) for _, r in prof.iterrows()]
    prof["name"] = [n for n, _ in names]; prof["action"] = [a for _, a in names]
    # disambiguate if two segments map to the same rule
    dup = prof["name"].duplicated(keep=False)
    prof.loc[dup, "name"] = prof.loc[dup, "name"] + " (" + prof.index[dup].astype(str) + ")"
    return prof.reset_index()


def segment_city_table(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Customers per segment and city, and each city's share of its segment (spec C v2, REQ-C-12).
    City is only used to size segments afterwards; it is not a clustering feature."""
    t = (pd.DataFrame({"segment": np.asarray(labels), "city": df["city"].to_numpy()})
         .groupby(["segment", "city"]).size().rename("customers").reset_index())
    t["share_of_segment"] = t.customers / t.groupby("segment").customers.transform("sum")
    return t


def segment_city_chi2(df: pd.DataFrame, labels: np.ndarray) -> float:
    """p-value of the chi-square test of independence between segment and city (spec C v2, REQ-C-12)."""
    table = pd.crosstab(np.asarray(labels), df["city"].to_numpy())
    return float(chi2_contingency(table).pvalue)
