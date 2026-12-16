"""Replay data-frame rows through the API and read model inputs back from the prediction log (REQ-E-11)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

REQUEST_FIELDS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
                  "rider_load", "weather", "payment_mode", "promo_used"]
INT_FIELDS = {"restaurant_id", "items", "promo_used"}


def order_payload(row: pd.Series) -> dict:
    """One row as an API request body: model inputs only, no identifiers."""
    out = {}
    for c in REQUEST_FIELDS:
        v = row[c]
        if c == "order_ts":
            out[c] = pd.Timestamp(v).isoformat()
        elif pd.isna(v):
            out[c] = None
        elif c in INT_FIELDS:
            out[c] = int(v)
        elif isinstance(v, (float, np.floating, int, np.integer)):
            out[c] = float(v)
        else:
            out[c] = str(v)
    return out


def replay(client, frame: pd.DataFrame) -> list[float]:
    """POST every row to /predict one at a time; return client-side latencies in ms."""
    lat = []
    for _, row in frame.iterrows():
        t = time.perf_counter()
        r = client.post("/predict", json=order_payload(row))
        lat.append((time.perf_counter() - t) * 1000)
        if r.status_code != 200:
            raise RuntimeError(f"replay request failed with status {r.status_code}")
    return lat


def frame_from_log(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([r["inputs"] for r in records])
