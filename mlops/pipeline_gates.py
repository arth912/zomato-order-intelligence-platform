"""Release gates for the served models (spec E v1, REQ-E-8; size gate first since spec E v3, REQ-E-25).

A model set is promoted (models/manifest.json written with SHA-256 hashes) only when every gate passes.
The test set is used here to check fixed limits, never to choose anything.

Usage: PYTHONPATH=. python -m mlops.pipeline_gates
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

from app.model_store import FILES, MANIFEST, MODELS_DIR
from src.cancel_metrics import cost_per_1000

ROOT = Path(__file__).resolve().parents[1]
MAX_MB = 25.0
ETA_RATIO_LIMIT = 0.70
PR_AUC_LIFT = 2.0
ETA_RANGE = (5.0, 180.0)
MAX_IMAGE_MIB = 1024          # serving image limit (spec E v3, REQ-E-27)
SKIPPED = "skipped: size gate failed"


def image_size_ok(size_bytes: int) -> bool:
    """True when a Docker image of `size_bytes` is under the 1,024 MiB serving-image limit (REQ-E-27)."""
    return size_bytes < MAX_IMAGE_MIB * 2**20


def _gate(name: str, passed: bool, value, limit) -> dict:
    return {"name": name, "passed": bool(passed), "value": value, "limit": limit}


def _guarded(name: str, limit, fn) -> dict:
    """Run one gate; any exception (unloadable or incompatible model) is a failure, not a crash."""
    try:
        passed, value = fn()
        return _gate(name, passed, value, limit)
    except Exception as exc:  # noqa: BLE001
        return _gate(name, False, f"error: {type(exc).__name__}", limit)


def run_gates(models_dir: Path | str, train: pd.DataFrame, test: pd.DataFrame) -> list[dict]:
    """Run the five gates in a fixed order. The size gate runs first and uses only stat(): when it fails,
    no model file is opened and every load-based gate is reported failed as skipped (spec E v3, REQ-E-25),
    because loading an oversized or corrupt file is exactly what the size gate is there to prevent."""
    models_dir = Path(models_dir)
    paths = [models_dir / f for f in FILES.values()]

    def files():
        sizes = [p.stat().st_size / 2**20 for p in paths]  # raises if a file is missing
        return max(sizes) < MAX_MB, round(max(sizes), 3)
    results = [_guarded("files_present_and_small", f"< {MAX_MB} MB each", files)]

    def threshold():
        return float(json.loads((models_dir / FILES["threshold"]).read_text())["threshold"])

    loaded: dict = {}

    # Trusted, repo-local model files only (CLAUDE.md section 4); each is loaded at most once per run.
    def load(key):
        if key not in loaded:
            loaded[key] = joblib.load(models_dir / FILES[key])  # nosec B301
        return loaded[key]

    probs: dict = {}

    def proba():
        if "test" not in probs:
            probs["test"] = load("cancel").predict_proba(test)[:, 1]
        return probs["test"]

    def eta_gate():
        y = test["delivery_time_min"].to_numpy()
        base = float(np.sqrt(mean_squared_error(y, np.full_like(y, train["delivery_time_min"].mean()))))
        rmse = float(np.sqrt(mean_squared_error(y, load("eta").predict(test))))
        return rmse <= ETA_RATIO_LIMIT * base, round(rmse / base, 4)

    def pr_auc_gate():
        y = test["cancelled"].to_numpy()
        ap, prev = float(average_precision_score(y, proba())), float(y.mean())
        return ap >= PR_AUC_LIFT * prev, round(ap / prev, 4)

    def cost_gate():
        y, p, t = test["cancelled"].to_numpy(), proba(), threshold()
        at_t, at_half = cost_per_1000(y, (p >= t).astype(int)), cost_per_1000(y, (p >= 0.5).astype(int))
        return at_t <= at_half, {"at_threshold": round(float(at_t), 2), "at_0_5": round(float(at_half), 2)}

    def smoke():
        rows = test.head(5)
        eta, p = load("eta").predict(rows), load("cancel").predict_proba(rows)[:, 1]
        ok = (np.isfinite(eta).all() and np.isfinite(p).all() and ((eta >= ETA_RANGE[0]) & (eta <= ETA_RANGE[1])).all()
              and ((p >= 0) & (p <= 1)).all())
        return bool(ok), [round(float(x), 2) for x in eta]

    load_gates = [("eta_rmse_vs_baseline", f"RMSE / baseline RMSE <= {ETA_RATIO_LIMIT}", eta_gate),
                  ("cancel_pr_auc_vs_prevalence", f"PR-AUC / prevalence >= {PR_AUC_LIFT}", pr_auc_gate),
                  ("cost_at_threshold_vs_0_5", "cost at saved threshold <= cost at 0.5", cost_gate),
                  ("smoke_predictions", f"finite, ETA in {ETA_RANGE} min", smoke)]
    size_ok = results[0]["passed"]
    for name, limit, fn in load_gates:
        results.append(_guarded(name, limit, fn) if size_ok else _gate(name, False, SKIPPED, limit))
    return results


def promote(results: list[dict], models_dir: Path | str, data_version: str) -> bool:
    """Write the hash manifest only if every gate passed; otherwise leave any old manifest untouched."""
    if not results or not all(r["passed"] for r in results):
        return False
    models_dir = Path(models_dir)
    manifest = {"files": {f: hashlib.sha256((models_dir / f).read_bytes()).hexdigest() for f in FILES.values()},
                "gates": results, "data_version": data_version,
                "promoted_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (models_dir / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    return True


def data_version(path: Path = ROOT / "data/train.csv") -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    train = pd.read_csv(ROOT / "data/train_imputed.csv")
    test = pd.read_csv(ROOT / "data/test_imputed.csv")
    results = run_gates(MODELS_DIR, train, test)
    for r in results:
        print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['name']}: {r['value']} (limit {r['limit']})")
    promoted = promote(results, MODELS_DIR, data_version())
    print("gates:", "PASS, manifest written" if promoted else "FAIL, manifest unchanged")
    return 0 if promoted else 1


if __name__ == "__main__":
    sys.exit(main())
