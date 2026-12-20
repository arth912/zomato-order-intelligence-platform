"""Part E Stage 2: release gates, monitoring, drift.

REQ-E-8 REQ-E-9 REQ-E-10 REQ-E-11
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.conftest import require

pytestmark = pytest.mark.part_e
ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = ["eta_pipeline.joblib", "cancel_pipeline.joblib", "cancel_threshold.json"]


def _data():
    return pd.read_csv(ROOT / "data/train_imputed.csv"), pd.read_csv(ROOT / "data/test_imputed.csv")


@pytest.fixture
def model_dir(tmp_path):
    d = tmp_path / "models"
    d.mkdir()
    for f in MODEL_FILES:
        shutil.copy(ROOT / "models" / f, d / f)
    return d


# ---- REQ-E-8: release gates ----------------------------------------------------------------------

GATE_NAMES = {"files_present_and_small", "eta_rmse_vs_baseline", "cancel_pr_auc_vs_prevalence",
              "cost_at_threshold_vs_0_5", "smoke_predictions"}


def test_gates_pass_on_committed_models(model_dir):  # REQ-E-8
    g = require("mlops.pipeline_gates")
    train, test = _data()
    results = g.run_gates(model_dir, train, test)
    assert {r["name"] for r in results} == GATE_NAMES
    assert all(set(r) >= {"name", "passed", "value", "limit"} for r in results)
    assert all(r["passed"] for r in results), results


def test_promote_writes_manifest_only_on_pass(model_dir):  # REQ-E-8
    g = require("mlops.pipeline_gates")
    train, test = _data()
    results = g.run_gates(model_dir, train, test)
    assert g.promote(results, model_dir, data_version="abc") is True
    m = json.loads((model_dir / "manifest.json").read_text())
    for f in MODEL_FILES:
        assert m["files"][f] == hashlib.sha256((model_dir / f).read_bytes()).hexdigest()
    assert m["data_version"] == "abc" and len(m["gates"]) == len(GATE_NAMES)


def test_failing_model_blocks_promotion(model_dir):  # REQ-E-8
    import joblib
    from sklearn.dummy import DummyRegressor
    from sklearn.pipeline import Pipeline
    g = require("mlops.pipeline_gates")
    train, test = _data()
    bad = Pipeline([("model", DummyRegressor(strategy="mean"))])
    bad.fit(train[["items"]], train["delivery_time_min"])
    joblib.dump(bad, model_dir / "eta_pipeline.joblib")
    (model_dir / "manifest.json").write_text('{"files": {}, "marker": "old"}')
    results = g.run_gates(model_dir, train, test)
    failed = {r["name"] for r in results if not r["passed"]}
    assert "eta_rmse_vs_baseline" in failed
    assert g.promote(results, model_dir, data_version="abc") is False
    assert json.loads((model_dir / "manifest.json").read_text())["marker"] == "old"


def test_oversized_model_fails_size_gate(model_dir, monkeypatch):  # REQ-E-8
    g = require("mlops.pipeline_gates")

    def no_load(path, *a, **k):  # the padded file must never be read into memory (REQ-E-25)
        raise AssertionError("model file opened after failed size gate")
    monkeypatch.setattr(g.joblib, "load", no_load)
    train, test = _data()
    with open(model_dir / "cancel_pipeline.joblib", "ab") as fh:
        fh.write(b"\0" * (25 * 1024 * 1024))
    results = g.run_gates(model_dir, train, test)
    assert not next(r for r in results if r["name"] == "files_present_and_small")["passed"]


# ---- REQ-E-9: monitoring -------------------------------------------------------------------------

def _rec(lat, prob, flag, eta, distance=3.0):
    return {"ts": "2026-12-15T10:00:00Z", "request_id": "r", "model_versions": {}, "latency_ms": lat,
            "inputs": {"distance_km": distance, "rider_load": 1.0}, "restaurant_ref": "x",
            "outputs": {"eta_min": eta, "cancel_probability": prob, "cancel_flag": flag}}


def test_monitoring_summary_values():  # REQ-E-9
    m = require("mlops.monitoring")
    recs = [_rec(10, 0.2, True, 40), _rec(20, 0.05, False, 30, distance=None), _rec(30, 0.01, False, 50),
            _rec(40, 0.3, True, 40)]
    s = m.summarise(recs, reference_flag_rate=0.5)
    assert s["count"] == 4 and s["errors"] == 0
    assert s["flag_rate"] == pytest.approx(0.5)
    assert s["mean_eta"] == pytest.approx(40.0)
    assert s["latency_p50"] == pytest.approx(25.0)
    assert s["missing_rate"]["distance_km"] == pytest.approx(0.25)
    assert s["alerts"] == []


def test_monitoring_alerts():  # REQ-E-9
    m = require("mlops.monitoring")
    slow = [_rec(500, 0.01, False, 40) for _ in range(20)]
    s = m.summarise(slow, reference_flag_rate=0.15)
    kinds = " ".join(s["alerts"])
    assert "latency" in kinds and "flag_rate" in kinds


# ---- REQ-E-10: PSI -------------------------------------------------------------------------------

def test_psi_categorical_hand_computed():  # REQ-E-10
    d = require("mlops.drift")
    ref = pd.Series(["a"] * 50 + ["b"] * 50)
    cur = pd.Series(["a"] * 80 + ["b"] * 20)
    expected = (0.8 - 0.5) * math.log(0.8 / 0.5) + (0.2 - 0.5) * math.log(0.2 / 0.5)
    assert d.psi(ref, cur, kind="categorical") == pytest.approx(expected, abs=1e-6)


def test_psi_unseen_category_goes_to_other():  # REQ-E-10
    d = require("mlops.drift")
    ref = pd.Series(["a"] * 50 + ["b"] * 50)
    cur = pd.Series(["a"] * 50 + ["c"] * 50)
    assert d.psi(ref, cur, kind="categorical") > 0.2


def test_psi_numeric_identical_and_shifted():  # REQ-E-10
    d = require("mlops.drift")
    ref = pd.Series(np.arange(1000, dtype=float))
    assert d.psi(ref, ref.copy(), kind="numeric") == pytest.approx(0.0, abs=1e-9)
    assert d.psi(ref, ref + 300, kind="numeric") >= 0.2


def test_status_bands():  # REQ-E-10
    d = require("mlops.drift")
    assert d.status(0.05) == "stable" and d.status(0.1) == "watch" and d.status(0.2) == "alert"


def test_drift_table_columns():  # REQ-E-10
    d = require("mlops.drift")
    train, test = _data()
    t = d.drift_table(train, test)
    assert {"feature", "kind", "psi", "status", "ks_p"} <= set(t.columns)
    assert t.loc[t["kind"] == "categorical", "ks_p"].isna().all()
    assert t.loc[t["kind"] == "numeric", "ks_p"].notna().all()


# ---- REQ-E-11: scenarios -------------------------------------------------------------------------

def test_s0_no_drift():  # REQ-E-11
    d = require("mlops.drift")
    train, test = _data()
    t = d.drift_table(train, d.make_scenario(test, "S0"))
    assert t["psi"].max() < 0.1


@pytest.mark.parametrize("name,feature", [("S1", "weather"), ("S2", "distance_km")])
def test_scenarios_alert_on_shifted_feature(name, feature):  # REQ-E-11
    d = require("mlops.drift")
    train, test = _data()
    t = d.drift_table(train, d.make_scenario(test, name)).set_index("feature")
    assert t.loc[feature, "status"] == "alert"


def test_s3_price_inflation_watch_and_ks():  # REQ-E-11 (S3 acceptance per CHANGELOG 2026-12-16)
    d = require("mlops.drift")
    train, test = _data()
    row = d.drift_table(train, d.make_scenario(test, "S3")).set_index("feature").loc["order_value_inr"]
    assert row["status"] in {"watch", "alert"}
    assert row["ks_p"] < 0.01


def test_scenario_construction():  # REQ-E-11
    d = require("mlops.drift")
    _, test = _data()
    s1 = d.make_scenario(test, "S1")
    assert (s1["weather"] == "heavy_rain").mean() == pytest.approx(0.40, abs=0.01)
    assert len(s1) == len(test)
    assert d.make_scenario(test, "S1").equals(s1)  # seeded
    s2 = d.make_scenario(test, "S2")
    assert (s2["distance_km"] > 5).mean() == pytest.approx(2 * (test["distance_km"] > 5).mean(), abs=0.01)
    s3 = d.make_scenario(test, "S3")
    assert np.allclose(s3["order_value_inr"], test["order_value_inr"] * 1.25)
    assert set(s1["cancelled"].unique()) <= {0, 1}  # labels kept


def test_report_has_drift_and_retrain_rule():  # REQ-E-11
    p = ROOT / "reports/partE_serving_and_responsible_ai.md"
    assert p.exists(), "run scripts/partE_mlops.py"
    t = p.read_text().lower()
    for s in ["s0", "s1", "s2", "s3", "psi", "retrain", "prediction log"]:
        assert s in t
