"""Part E Stage 3: fairness audit, mitigation what-if, responsible use.

REQ-E-12 REQ-E-13 REQ-E-14
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.conftest import require

pytestmark = pytest.mark.part_e
ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/partE_serving_and_responsible_ai.md"


def _fixture():
    # group A: tp=2 fn=1 fp=1 tn=2 ; group B: tp=1 fn=0 fp=0 tn=3
    y = np.array([1, 1, 1, 0, 0, 0, 1, 0, 0, 0])
    yhat = np.array([1, 1, 0, 1, 0, 0, 1, 0, 0, 0])
    g = np.array(["A"] * 6 + ["B"] * 4)
    return y, yhat, g


# ---- REQ-E-12 ------------------------------------------------------------------------------------

def test_group_metrics_hand_computed():  # REQ-E-12
    f = require("src.fairness")
    y, yhat, g = _fixture()
    t = f.group_metrics(y, yhat, g, min_positives=1)
    assert {"n", "positives", "flag_rate", "tpr", "fpr", "precision", "insufficient"} <= set(t.columns)
    assert t.loc["A", "tpr"] == pytest.approx(2 / 3)
    assert t.loc["A", "fpr"] == pytest.approx(1 / 3)
    assert t.loc["A", "precision"] == pytest.approx(2 / 3)
    assert t.loc["A", "flag_rate"] == pytest.approx(3 / 6)
    assert t.loc["B", "tpr"] == pytest.approx(1.0) and t.loc["B", "fpr"] == pytest.approx(0.0)
    assert int(t.loc["A", "n"]) == 6 and int(t.loc["B", "positives"]) == 1


def test_small_groups_marked_insufficient():  # REQ-E-12
    f = require("src.fairness")
    y, yhat, g = _fixture()
    t = f.group_metrics(y, yhat, g, min_positives=2)
    assert bool(t.loc["B", "insufficient"]) and not bool(t.loc["A", "insufficient"])
    gaps = f.gaps(y, yhat, g, min_positives=2, n_boot=50, seed=42)
    assert np.isnan(gaps["tpr"]["gap"]) or gaps["tpr"]["groups_used"] == ["A"]


def test_gap_bootstrap_interval():  # REQ-E-12
    f = require("src.fairness")
    rng = np.random.default_rng(0)
    g = np.array(["A"] * 500 + ["B"] * 500)
    y = rng.integers(0, 2, 1000)
    yhat = np.where(g == "A", rng.random(1000) < 0.6, rng.random(1000) < 0.2).astype(int)
    out = f.gaps(y, yhat, g, min_positives=20, n_boot=200, seed=42)
    for m in ["tpr", "fpr", "flag_rate"]:
        lo, hi = out[m]["ci"]
        assert lo <= out[m]["gap"] <= hi
    assert out["flag_rate"]["gap"] == pytest.approx(0.4, abs=0.08)
    assert f.gaps(y, yhat, g, min_positives=20, n_boot=200, seed=42) == out  # seeded


def test_regression_group_metrics():  # REQ-E-12
    f = require("src.fairness")
    y = np.array([10.0, 20.0, 30.0, 40.0])
    pred = np.array([12.0, 18.0, 30.0, 44.0])
    t = f.regression_group_metrics(y, pred, np.array(["A", "A", "B", "B"]))
    assert t.loc["A", "rmse"] == pytest.approx(2.0)
    assert t.loc["A", "mean_signed_error"] == pytest.approx(0.0)
    assert t.loc["B", "mean_signed_error"] == pytest.approx(2.0)


def test_report_fairness_tables():  # REQ-E-12
    assert REPORT.exists(), "run scripts/partE_mlops.py"
    t = REPORT.read_text().lower()
    for s in ["city", "payment_mode", "tpr", "fpr", "flag rate", "95%", "insufficient", "mean signed error"]:
        assert s in t


# ---- REQ-E-13 ------------------------------------------------------------------------------------

def test_group_thresholds_match_target_fpr():  # REQ-E-13
    f = require("src.fairness")
    # negatives in A score high, in B low: one shared threshold gives unequal FPR
    prob = np.array([0.9, 0.8, 0.7, 0.6, 0.95, 0.3, 0.2, 0.1, 0.05, 0.9])
    y = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
    g = np.array(["A"] * 5 + ["B"] * 5)
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    th = f.group_thresholds(prob, y, g, target_fpr=0.25, grid=grid)
    assert set(th) == {"A", "B"}
    def fpr(t, grp):
        m = (g == grp) & (y == 0)
        return (prob[m] >= t).mean()
    for grp in ["A", "B"]:
        best = min(abs(fpr(t, grp) - 0.25) for t in grid)
        assert abs(fpr(th[grp], grp) - 0.25) == pytest.approx(best)


def test_what_if_uses_training_oof_only():  # REQ-E-13
    src = (ROOT / "scripts/partE_mlops.py").read_text()
    assert "cross_val_predict" in src or "oof" in src.lower()
    t = REPORT.read_text().lower()
    assert "what-if" in t and "before" in t and "after" in t and "cost per 1,000" in t


def test_saved_threshold_unchanged_by_what_if():  # REQ-E-13
    import json
    assert json.loads((ROOT / "models/cancel_threshold.json").read_text())["threshold"] == 0.12


# ---- REQ-E-14 ------------------------------------------------------------------------------------

def test_responsible_use_section():  # REQ-E-14
    t = REPORT.read_text().lower()
    for s in ["responsible use", "intended use", "human oversight", "cash on delivery", "proxy", "synthetic",
              "would not catch"]:
        assert s in t, s


@pytest.mark.parametrize("card", ["model_card_eta.md", "model_card_cancel_risk.md"])
def test_model_cards_link_report(card):  # REQ-E-14
    t = (ROOT / "docs" / card).read_text()
    assert "## Monitoring and fairness" in t
    assert "partE_serving_and_responsible_ai.md" in t
