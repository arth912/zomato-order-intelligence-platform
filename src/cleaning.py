"""Part A cleaning: four ordered steps, split-aware outlier flag and train-only imputation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE = ["distance_km", "prep_time_min", "rider_load"]
TS_MIN, TS_MAX = pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59")
SEED = 42


def load_raw_orders(path="data/orders.csv") -> pd.DataFrame:
    """Keep the text NA as text until cleaning step 2; genuinely empty cells are missing."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _missing(df: pd.DataFrame) -> int:
    return int(df[MISSING_COLS].isna().sum().sum())


def _parse_value(v) -> float:
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    return float(str(v).replace("INR", "").replace(",", "").strip())


def _parse_ts(s: pd.Series) -> pd.Series:
    """Each of the two formats gets its own explicit format string (no automatic format guessing)."""
    s = s.astype(str).str.strip()
    day_first = s.str.contains("/", regex=False)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[~day_first] = pd.to_datetime(s[~day_first], format="%Y-%m-%d %H:%M")
    out[day_first] = pd.to_datetime(s[day_first], format="%d/%m/%Y %H:%M")
    return out


def clean_orders(df: pd.DataFrame, return_log: bool = False):
    """Apply cleaning steps 1-4 in order; optionally return the per-step log."""
    log = [{"step": "raw", "rows": len(df), "missing": _missing(df)}]
    df = df.drop_duplicates(keep="first").reset_index(drop=True)                      # step 1
    log.append({"step": "1 remove duplicates", "rows": len(df), "missing": _missing(df)})

    df = df.copy()                                                                    # step 2
    df["city"] = df["city"].astype(str).str.strip().str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].astype("object").str.strip().replace({"NA": np.nan})
    log.append({"step": "2 standardise strings", "rows": len(df), "missing": _missing(df)})

    df["order_value_inr"] = df["order_value_inr"].map(_parse_value).astype(float)    # step 3
    df["order_ts"] = _parse_ts(df["order_ts"])
    log.append({"step": "3 correct types", "rows": len(df), "missing": _missing(df)})

    bad = (df["items"] == 0) | (df["distance_km"] < 0)                               # step 4
    df = df[~bad].reset_index(drop=True)
    log.append({"step": "4 remove impossible values", "rows": len(df), "missing": _missing(df)})
    return (df, log) if return_log else df


def assert_clean(df: pd.DataFrame) -> None:
    """Fail loudly if the cleaned frame violates any Part A invariant."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == CITIES, f"unexpected cities: {set(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items < 1"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance"
    assert df["order_ts"].notna().all(), "unparsed timestamps"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "timestamp outside window"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"


def split_orders(df: pd.DataFrame):
    """80/20 split, seed 42, stratified on cancelled. Done before any statistic is computed."""
    tr, te = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["cancelled"])
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame):
    """IQR fences from the training set only; flagged rows are kept."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < lo) | (d["order_value_inr"] > hi)).astype(int)
    return train, test


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame):
    """Medians (numeric) and the mode (weather) are learned on train only and applied to both."""
    train, test = train.copy(), test.copy()
    for c in NUMERIC_IMPUTE:
        med = train[c].median()
        train[c] = train[c].fillna(med)
        test[c] = test[c].fillna(med)
    mode = train["weather"].mode().iloc[0]
    train["weather"] = train["weather"].fillna(mode)
    test["weather"] = test["weather"].fillna(mode)
    assert train[MISSING_COLS].isna().sum().sum() == 0 and test[MISSING_COLS].isna().sum().sum() == 0
    return train, test
