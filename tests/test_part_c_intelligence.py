"""Part C tests. REQ-C-1 REQ-C-2 REQ-C-3 REQ-C-4 REQ-C-5 REQ-C-6 REQ-C-7 REQ-C-8 REQ-C-9 REQ-C-10 REQ-C-11"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tests.conftest import require

pytestmark = pytest.mark.part_c
ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/partC_customer_intelligence.md"
SEG_FEATURES = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]


def _blobs(n=150, seed=0):
    rng = np.random.default_rng(seed)
    centres = [(3, 280, 0.1, 0.05), (9, 420, 0.45, 0.1), (5, 650, 0.15, 0.4)]
    rows = [np.array(c) + rng.normal(0, [0.3, 10, 0.02, 0.02]) for c in centres for _ in range(n)]
    df = pd.DataFrame(rows, columns=SEG_FEATURES)
    df["customer_id"] = np.arange(len(df)); df["city"] = "Pune"
    return df


def _report():
    assert REPORT.exists(), "run scripts/partC_intelligence.py"
    return REPORT.read_text()


# ---------- Stage 1: segmentation ----------
def test_segment_pipeline_scales_and_excludes_ids():  # REQ-C-1
    seg = require("src.segmentation")
    assert seg.SEG_FEATURES == SEG_FEATURES
    pipe = seg.make_segment_pipeline(3)
    assert pipe.steps[0][0] == "scale" and type(pipe.steps[0][1]).__name__ == "StandardScaler"
    t = _report()
    assert "customer_id" in t and "city" in t


def test_k_sweep_picks_true_k_on_blobs():  # REQ-C-2
    seg = require("src.segmentation")
    sweep = seg.k_sweep(_blobs(), range(2, 9))
    assert list(sweep["k"]) == list(range(2, 9))
    assert {"inertia", "silhouette"} <= set(sweep.columns)
    assert seg.choose_k(sweep) == 3
    assert sweep.inertia.is_monotonic_decreasing


def test_stability_and_ward_agreement():  # REQ-C-3
    seg = require("src.segmentation")
    st = seg.stability(_blobs(), 3, seeds=range(42, 47))
    assert st["min_seed_ari"] >= 0.99 and st["ward_ari"] >= 0.95


def test_profile_and_saved_pipeline_reload():  # REQ-C-4
    import joblib
    seg = require("src.segmentation")
    df = _blobs(); pipe = seg.make_segment_pipeline(3).fit(df[SEG_FEATURES])
    prof = seg.profile(df, pipe.predict(df[SEG_FEATURES]))
    assert len(prof) == 3 and prof["size"].sum() == len(df) and abs(prof["share"].sum() - 1) < 1e-9
    assert {"name", "action"} <= set(prof.columns) and prof["name"].nunique() == 3
    p = ROOT / "models/segment_pipeline.joblib"
    assert p.exists() and p.stat().st_size < 25 * 1024 * 1024
    saved = joblib.load(p)  # trusted, repo-local artefact
    cust = pd.read_csv(ROOT / "data/customers.csv")
    fresh = seg.make_segment_pipeline(saved.named_steps["kmeans"].n_clusters).fit(cust[SEG_FEATURES])
    assert (saved.predict(cust[SEG_FEATURES]) == fresh.predict(cust[SEG_FEATURES])).all()


def test_report_segmentation_sections():  # REQ-C-2 REQ-C-3 REQ-C-4
    t = _report().lower()
    for word in ["silhouette", "inertia", "elbow", "adjusted rand", "ward", "action"]:
        assert word in t


# ---------- Stage 2: anomaly detection ----------
def test_anomaly_features_and_zero_items():  # REQ-C-5
    an = require("src.anomaly")
    df = pd.DataFrame({"items": [2, 0, np.nan], "order_value_inr": [400.0, 300.0, 500.0]})
    X = an.anomaly_features(df)
    assert list(X.columns) == ["items", "order_value_inr", "value_per_item"]
    assert X.loc[0, "value_per_item"] == 200.0 and np.isnan(X.loc[1, "value_per_item"])


def test_detectors_fit_on_train_only():  # REQ-C-5 REQ-C-6
    an = require("src.anomaly")
    rng = np.random.default_rng(1)
    items = rng.integers(1, 7, 500)
    tr = pd.DataFrame({"items": items, "order_value_inr": items * rng.normal(200, 30, 500)})
    tr.loc[:4, ["items", "order_value_inr"]] = [30, 30000]
    te = tr.copy(); te.loc[:, "order_value_inr"] = te.order_value_inr * 100  # all extreme
    rz = an.RobustZ().fit(tr)
    assert rz.predict(tr)[:5].all() and rz.predict(tr)[5:].mean() < 0.05
    assert rz.predict(te).mean() > 0.9  # statistics not re-learned on test
    iso = an.make_isolation_forest().fit(an.anomaly_features(tr).fillna(0))
    assert iso.random_state == 42 and iso.contamination == 0.01


def test_hand_f1_matches_sklearn():  # REQ-C-7
    from sklearn.metrics import f1_score, precision_score, recall_score
    an = require("src.anomaly")
    y = np.array([1, 1, 0, 0, 1, 0, 0, 1]); p = np.array([1, 0, 0, 1, 1, 0, 0, 1])
    m = an.prf(y, p)
    assert m["precision"] == precision_score(y, p) and m["recall"] == recall_score(y, p)
    assert abs(m["f1"] - f1_score(y, p)) < 1e-12


def test_truth_used_only_for_scoring():  # REQ-C-5
    src = (ROOT / "scripts/partC_intelligence.py").read_text()
    assert "anomaly_truth.csv" in src
    assert not re.search(r"\.fit\([^)]*test", src), "no detector may be fitted on test rows"


def test_report_anomaly_table():  # REQ-C-6 REQ-C-7
    t = _report()
    for name in ["IQR", "robust z", "IsolationForest"]:
        assert name in t
    m = re.search(r"anomaly F1 \(test\)[^0-9]*([0-9.]+)", t)
    assert m and float(m.group(1)) >= 0.80


# ---------- Stage 3: recommender ----------
def _tiny_ratings(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, 121):
        g = u % 2
        for i in rng.choice(np.arange(1, 21), 10, replace=False):
            rows.append((u, int(i), 5 if (i % 2) == g else 1))
    return pd.DataFrame(rows, columns=["user_id", "restaurant_id", "rating"])


def test_split_and_sparsity():  # REQ-C-8
    rec = require("src.recommender")
    r = _tiny_ratings()
    assert abs(rec.sparsity(r) - (1 - len(r) / (120 * 20))) < 1e-12
    tr, va, te = rec.three_way_split(r)
    assert len(tr) + len(va) + len(te) == len(r)
    assert abs(len(te) / len(r) - 0.2) < 0.01
    assert not set(map(tuple, te[["user_id", "restaurant_id"]].values)) & set(map(tuple, tr[["user_id", "restaurant_id"]].values))


def test_als_learns_interaction_and_handles_cold_start():  # REQ-C-9
    rec = require("src.recommender")
    r = _tiny_ratings(); tr, va, te = rec.three_way_split(r)
    gm = rec.rmse(te.rating, np.full(len(te), tr.rating.mean()))
    als = rec.ALS(factors=2, reg=0.1).fit(tr)
    pred = als.predict(te)
    assert pred.min() >= 1 and pred.max() <= 5
    assert rec.rmse(te.rating, pred) < 0.5 * gm
    unseen = pd.DataFrame({"user_id": [9999], "restaurant_id": [9999]})
    assert als.predict(unseen)[0] == pytest.approx(np.clip(tr.rating.mean(), 1, 5))
    bias = rec.BiasBaseline(lam=5).fit(tr)
    assert bias.predict(unseen)[0] == pytest.approx(tr.rating.mean())


def test_top_n_excludes_seen_and_hit_rate():  # REQ-C-10
    rec = require("src.recommender")
    r = _tiny_ratings(); tr, _, te = rec.three_way_split(r)
    als = rec.ALS(factors=2, reg=0.1).fit(tr)
    top = als.top_n(1, tr, n=5)
    assert len(top) == 5 and not set(top) & set(tr[tr.user_id == 1].restaurant_id)
    assert rec.hit_at_n(als, tr, te, n=5) >= rec.hit_at_n(rec.Popularity().fit(tr), tr, te, n=5)


def test_report_recommender_results():  # REQ-C-8 REQ-C-9 REQ-C-10
    t = _report()
    assert "sparsity" in t.lower() and "Hit@5" in t and "User 1" in t
    for name in ["global mean", "bias baseline", "ALS"]:
        assert name in t


# ---------- Reporting ----------
def test_report_has_limitations_and_no_raw_ids():  # REQ-C-11
    t = _report()
    assert "## Limitations" in t
    truth = pd.read_csv(ROOT / "data/anomaly_truth.csv").order_id.astype(str)
    assert not any(oid in t for oid in truth)
    assert "user_id=" not in t and "customer_id=" not in t


def test_script_prints_summary_line():  # REQ-C-11
    src = (ROOT / "scripts/partC_intelligence.py").read_text()
    assert "chosen K=" in src and "anomaly F1=" in src and "recommender RMSE=" in src
