"""Summarise the prediction log and raise alerts (spec E v1, REQ-E-9)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

P95_LIMIT_MS = 150.0
FLAG_BAND = (0.5, 1.5)  # x reference flag rate


def read_log(path: Path | str) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarise(records: list[dict], reference_flag_rate: float) -> dict:
    ok = [r for r in records if isinstance(r.get("outputs"), dict) and "eta_min" in r["outputs"]]
    out: dict = {"count": len(records), "errors": len(records) - len(ok), "alerts": []}
    if not ok:
        out.update(latency_p50=None, latency_p95=None, flag_rate=None, mean_eta=None, missing_rate={})
        out["alerts"].append("volume: no successful predictions in window")
        return out
    lat = np.array([float(r["latency_ms"]) for r in ok])
    flags = np.array([bool(r["outputs"]["cancel_flag"]) for r in ok])
    keys = sorted({k for r in ok for k in r.get("inputs", {})})
    out.update(
        latency_p50=float(np.percentile(lat, 50)), latency_p95=float(np.percentile(lat, 95)),
        flag_rate=float(flags.mean()), mean_eta=float(np.mean([r["outputs"]["eta_min"] for r in ok])),
        missing_rate={k: float(np.mean([r.get("inputs", {}).get(k) is None for r in ok])) for k in keys},
    )
    if out["latency_p95"] > P95_LIMIT_MS:
        out["alerts"].append(f"latency: p95 {out['latency_p95']:.1f} ms > {P95_LIMIT_MS:.0f} ms")
    lo, hi = FLAG_BAND[0] * reference_flag_rate, FLAG_BAND[1] * reference_flag_rate
    if not lo <= out["flag_rate"] <= hi:
        out["alerts"].append(f"flag_rate: {out['flag_rate']:.3f} outside [{lo:.3f}, {hi:.3f}]")
    return out
