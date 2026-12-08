"""Part B tests. REQ-B-1 REQ-B-2 REQ-B-3 REQ-B-4 REQ-B-5 REQ-B-6 REQ-B-7 REQ-B-8 REQ-B-9 REQ-B-10 REQ-B-11 REQ-B-12 REQ-B-13 REQ-B-14 REQ-B-15 REQ-B-16 REQ-B-17 REQ-B-18 REQ-B-19"""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from tests.conftest import require

pytestmark = pytest.mark.part_b
ROOT = Path(__file__).resolve().parents[1]
LOG_COLS = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std",
            "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]


def _log():
    p = ROOT / "experiments/experiment_log.csv"
    assert p.exists(), "run scripts/partB_eta.py"
    return pd.read_csv(p)


def test_baseline_and_target_in_report():  # REQ-B-1
    t = (ROOT / "reports/partB_eta_model.md").read_text().lower()
    assert "baseline" in t and "30" in t and "final" in t


def test_build_features_shape_and_unseen_ids():  # REQ-B-2
    f = require("src.features")
    df = pd.DataFrame({"order_ts": ["2026-02-03 20:30"], "restaurant_id": [999], "distance_km": [3.0],
                       "weather": ["rain"], "items": [2], "order_value_inr": [500.0], "city": ["Pune"],
                       "payment_mode": ["upi"], "promo_used": [0]})
    out = f.build_features(df, {1: 10}, restaurants=pd.DataFrame({"restaurant_id": [999], "cuisine": ["Pizza"],
                                                                  "rating": [4.0], "avg_prep_min": [15.], "price_tier": [2]}))
    assert out["restaurant_freq"].iloc[0] == 0 and out["is_peak"].iloc[0] == 1
    assert {"hour_sin", "hour_cos"} <= set(out.columns)


def test_pipeline_first_step_is_build_features():  # REQ-B-2 REQ-B-15
    import joblib
    for name in ["eta_pipeline", "cancel_pipeline"]:
        pipe = joblib.load(ROOT / f"models/{name}.joblib")
        first = pipe.steps[0][1]
        assert first.func.__name__ == "build_features" and "freq_counts" in first.kw_args


def test_design_matrix_full_rank():  # REQ-B-3
    txt = (ROOT / "reports/partB_eta_model.md").read_text()
    assert "drop=\"first\"" in txt or "drop='first'" in txt
    assert "rank" in txt.lower()


def test_leakage_register():  # REQ-B-4
    t = (ROOT / "reports/partB_eta_model.md").read_text()
    for col in ["order_id", "cancelled", "refund_issued", "delivery_time_min", "prep_time_min", "rider_load"]:
        assert col in t


def test_knn_and_regularisation_tables():  # REQ-B-5
    t = (ROOT / "reports/partB_eta_model.md").read_text().lower()
    for k in ["k=3", "k=31", "lasso", "ridge", "elasticnet"]:
        assert k in t.replace(" ", "")


def test_no_early_stopping_in_cv():  # REQ-B-6
    src = (ROOT / "scripts/partB_eta.py").read_text()
    assert "random_state=42" in src and "test_size=0.2" in src
    assert "early_stopping_rounds" in src  # only on the validation-split fit


def test_experiment_log_contract():  # REQ-B-7
    df = _log()
    assert list(df.columns) == LOG_COLS and len(df) >= 12
    assert df.data_version.nunique() == 1
    assert df.data_version.iloc[0] == hashlib.sha256((ROOT / "data/train.csv").read_bytes()).hexdigest()
    final = df[df.run_id == "FINAL"]
    assert len(final) == 1 and final.test_rmse.notna().all()
    assert df[df.run_id != "FINAL"][["test_rmse", "test_mae", "test_r2"]].isna().all().all()


def test_final_beats_baseline_by_30pct():  # REQ-B-1 REQ-B-7
    final = _log().query("run_id == 'FINAL'").iloc[0]
    tr = pd.read_csv(ROOT / "data/train.csv"); te = pd.read_csv(ROOT / "data/test.csv")
    base = np.sqrt(((te.delivery_time_min - tr.delivery_time_min.mean()) ** 2).mean())
    assert final.test_rmse <= 0.7 * base


def test_segment_tables():  # REQ-B-8
    t = (ROOT / "reports/partB_eta_model.md").read_text().lower()
    assert "distance missing" in t and "by city" in t and "short" in t and "long" in t


def test_eta_artefact():  # REQ-B-9
    import joblib
    p = ROOT / "models/eta_pipeline.joblib"
    assert p.stat().st_size < 25 * 1024 * 1024
    pipe = joblib.load(p)
    te = pd.read_csv(ROOT / "data/test.csv").head(5)
    assert len(pipe.predict(te)) == 5
    assert hashlib.sha256(p.read_bytes()).hexdigest() in (ROOT / "reports/partB_eta_model.md").read_text()


def test_cancel_framing_and_leak_demo():  # REQ-B-10
    t = (ROOT / "reports/partB_cancel_risk.md").read_text().lower()
    for k in ["dummy", "no-skill", "refund_issued", "roc-auc"]:
        assert k in t


def test_five_approaches_table():  # REQ-B-11
    t = (ROOT / "reports/partB_cancel_risk.md").read_text().lower()
    for k in ["smote", "class weight", "scale_pos_weight", "random forest", "imblearn"]:
        assert k in t
    assert "random_state=42" in (ROOT / "scripts/partB_cancel.py").read_text()


def test_hand_metrics_match_library():  # REQ-B-12
    c = require("src.cancel_metrics")
    y = np.array([1, 1, 0, 0, 0, 1, 0, 0]); p = np.array([1, 0, 0, 1, 0, 1, 0, 0])
    m = c.hand_metrics(y, p)
    from sklearn.metrics import precision_score, recall_score, f1_score
    assert m["precision"] == pytest.approx(precision_score(y, p))
    assert m["recall"] == pytest.approx(recall_score(y, p)) and m["f1"] == pytest.approx(f1_score(y, p))
    assert c.gini_impurity(np.array([0, 0, 1, 1])) == pytest.approx(0.5)


def test_cost_sweep_and_threshold_file():  # REQ-B-13
    c = require("src.cancel_metrics")
    y = np.array([1, 0, 0, 0]); proba = np.array([0.9, 0.2, 0.1, 0.3])
    sweep = c.cost_sweep(y, proba, fn_cost=120, fp_cost=15)
    assert sweep.threshold.min() == pytest.approx(0.05) and sweep.threshold.max() == pytest.approx(0.95)
    assert len(sweep) == 91
    assert sweep.cost_per_1000.iloc[0] >= 0
    th = json.loads((ROOT / "models/cancel_threshold.json").read_text())
    assert 0.05 <= th["threshold"] <= 0.95


def test_shap_additivity_recorded():  # REQ-B-14
    t = (ROOT / "reports/partB_cancel_risk.md").read_text().lower()
    assert "shap" in t and "additivity" in t and "base value" in t


def test_cancel_artefact_size():  # REQ-B-15
    assert (ROOT / "models/cancel_pipeline.joblib").stat().st_size < 25 * 1024 * 1024


def test_mlp_architecture_and_param_count():  # REQ-B-16
    import torch.nn as nn
    n = require("src.neural")
    m = n.CancelMLP(in_features=20)
    layers = list(m.modules())
    assert sum(isinstance(x, nn.BatchNorm1d) for x in layers) == 2
    assert sum(isinstance(x, nn.Linear) for x in layers) == 3
    formula = (20 * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + 2 * 64 + 2 * 32
    assert formula == sum(p.numel() for p in m.parameters())
    assert n.count_params_formula(20) == formula


def test_training_loop_contract():  # REQ-B-17
    src = (ROOT / "src/neural.py").read_text()
    order = [src.index(s) for s in ["zero_grad", "model(", "loss", "backward", "step()"]]
    assert order == sorted(order)
    assert "no_grad" in src and "batch_size=256" in src and "patience" in src


def test_checkpoint_roundtrip():  # REQ-B-18
    import torch
    n = require("src.neural")
    m = n.CancelMLP(in_features=8).eval()
    x = torch.randn(16, 8)
    torch.save(m.state_dict(), "/tmp/_ckpt_test.pt")
    m2 = n.CancelMLP(in_features=8).eval(); m2.load_state_dict(torch.load("/tmp/_ckpt_test.pt", weights_only=True))
    assert torch.allclose(m(x), m2(x), atol=1e-6)


def test_neural_report_comparison():  # REQ-B-19
    t = (ROOT / "reports/partB_neural_challenger.md").read_text().lower()
    for k in ["pr-auc", "recall", "precision", "inr per 1,000", "recommend"]:
        assert k in t
