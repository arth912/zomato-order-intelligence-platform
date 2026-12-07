"""Shared feature engineering. build_features is the FIRST step of every saved pipeline.

Leakage register decisions (also in the Part B reports):
  - prep_time_min: realised kitchen time, only known after the kitchen starts -> EXCLUDED
    (restaurants.avg_prep_min, a historical average known at order time, is used instead).
  - rider_load: known from the dispatch system when the estimate is computed -> KEPT.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
NUMERIC = ["items", "order_value_inr", "distance_km", "rider_load", "promo_used", "hour_sin", "hour_cos",
           "is_peak", "restaurant_freq", "rating", "avg_prep_min", "price_tier", "dist_x_rain",
           "distance_band", "value_per_item"]
CATEGORICAL = ["weather", "city", "payment_mode", "cuisine"]
FEATURE_COLUMNS = NUMERIC + CATEGORICAL
RAW_NUMERIC = ["items", "order_value_inr", "distance_km", "rider_load", "promo_used", "restaurant_id"]
DISTANCE_EDGES = [0, 2, 5, np.inf]  # short / medium / long
_REST_CACHE: dict = {}


def _restaurants() -> pd.DataFrame:
    if "r" not in _REST_CACHE:
        _REST_CACHE["r"] = pd.read_csv(ROOT / "data/restaurants.csv")
    return _REST_CACHE["r"]


def build_features(df: pd.DataFrame, freq_counts: dict, restaurants: pd.DataFrame | None = None) -> pd.DataFrame:
    """Leak-free order-time features. freq_counts = {restaurant_id: n training orders}; unseen ids get 0."""
    df = pd.DataFrame(df).copy()
    for c in RAW_NUMERIC:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    rest = restaurants if restaurants is not None else _restaurants()
    df = df.merge(rest, on="restaurant_id", how="left")
    ts = pd.to_datetime(df["order_ts"])
    hour = ts.dt.hour + ts.dt.minute / 60.0
    out = pd.DataFrame(index=df.index)
    out["items"], out["order_value_inr"], out["distance_km"] = df["items"], df["order_value_inr"], df["distance_km"]
    out["rider_load"], out["promo_used"] = df["rider_load"], df["promo_used"]
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    out["is_peak"] = ((ts.dt.hour >= 19) & (ts.dt.hour <= 21)).astype(int)
    out["restaurant_freq"] = df["restaurant_id"].map(lambda r: freq_counts.get(int(r), 0)).astype(float)
    out["rating"], out["avg_prep_min"], out["price_tier"] = df["rating"], df["avg_prep_min"], df["price_tier"]
    out["dist_x_rain"] = df["distance_km"] * df["weather"].isin(["rain", "heavy_rain"]).astype(float)
    band = pd.cut(df["distance_km"], bins=DISTANCE_EDGES, labels=False, right=False)
    out["distance_band"] = band.astype(float)
    out["value_per_item"] = df["order_value_inr"] / df["items"].clip(lower=1)
    out["weather"], out["city"], out["payment_mode"], out["cuisine"] = df["weather"], df["city"], df["payment_mode"], df["cuisine"]
    return out[FEATURE_COLUMNS].reset_index(drop=True)


def freq_counts_from(train: pd.DataFrame) -> dict:
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().to_dict().items()}


def make_preprocessor(linear: bool) -> ColumnTransformer:
    """Impute, scale and one-hot. Linear family uses drop='first'; trees keep the full one-hot."""
    drop = "first" if linear else None
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(drop=drop, handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])


def make_pipeline(model, freq_counts: dict, linear: bool) -> Pipeline:
    ft = FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
    return Pipeline([("features", ft), ("prep", make_preprocessor(linear)), ("model", model)])


def eta_split(train: pd.DataFrame):
    """The one ETA validation split: 80/20 random, seed 42, reused everywhere."""
    return train_test_split(train, test_size=0.2, random_state=SEED)
