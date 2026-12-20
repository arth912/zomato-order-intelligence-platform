"""Part F: insights.json is generated deterministically and every figure matches its source.

REQ-F-7 REQ-F-8
"""
from __future__ import annotations

import json
import re
import subprocess
import sys

import joblib
import pandas as pd
import pytest

from tests._dash_helpers import DASH, ROOT
from tests.conftest import require

pytestmark = pytest.mark.part_f


@pytest.fixture(scope="module")
def ins():
    return json.loads((DASH / "insights.json").read_text())


def test_build_is_deterministic(tmp_path):  # REQ-F-7
    dd = require("src.dashboard_data")
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    dd.write_insights(ROOT, a)
    dd.write_insights(ROOT, b)
    assert a.read_bytes() == b.read_bytes()
    assert a.read_bytes() == (DASH / "insights.json").read_bytes(), "committed insights.json is stale"


def test_script_is_thin_and_prints_summary():  # REQ-F-7
    out = subprocess.run([sys.executable, "scripts/build_dashboard_data.py", "--check"], cwd=ROOT,
                         capture_output=True, text=True, env={"PYTHONPATH": ".", "PATH": ""}, check=False)
    assert out.returncode == 0, out.stderr
    assert re.search(r"\d+ figures, 240 restaurants", out.stdout)


def test_contents_and_sources(ins):  # REQ-F-7
    need = {"eta_test_rmse", "eta_test_mae", "eta_baseline_rmse", "cancel_threshold", "cancel_fn_cost",
            "cancel_fp_cost", "segment_k", "segment_silhouette", "anomaly_f1", "recommender_rmse",
            "support_hit_at_3", "support_mrr", "api_p50_ms", "api_p95_ms", "fpr_gap_max"}
    assert need <= set(ins["figures"])
    for k, f in ins["figures"].items():
        assert (ROOT / f["source"]).is_file(), k
    assert len(ins["restaurants"]) == 240
    assert set(ins["restaurants"][0]) == {"id", "cuisine", "rating", "prep_min", "price_tier"}
    assert len(ins["segments"]) == ins["figures"]["segment_k"]["value"]
    assert "customer_id" not in json.dumps(ins)


def test_experiment_log_figures(ins):  # REQ-F-8
    log = pd.read_csv(ROOT / "experiments/experiment_log.csv")
    final = log[log["run_id"] == "FINAL"].iloc[0]
    assert ins["figures"]["eta_test_rmse"]["value"] == round(float(final["test_rmse"]), 3)
    assert ins["figures"]["eta_test_mae"]["value"] == round(float(final["test_mae"]), 3)


def test_threshold_figures(ins):  # REQ-F-8
    t = json.loads((ROOT / "models/cancel_threshold.json").read_text())
    assert ins["figures"]["cancel_threshold"]["value"] == t["threshold"]
    assert ins["figures"]["cancel_fn_cost"]["value"] == t["fn_cost"]
    assert ins["figures"]["cancel_fp_cost"]["value"] == t["fp_cost"]


def test_segment_sizes_from_pipeline(ins):  # REQ-F-8
    seg = require("src.segmentation")
    pipe = joblib.load(ROOT / "models/segment_pipeline.joblib")
    cust = pd.read_csv(ROOT / "data/customers.csv")
    counts = pd.Series(pipe.predict(cust[seg.SEG_FEATURES])).value_counts().sort_index()
    assert [s["size"] for s in ins["segments"]] == [int(c) for c in counts]
    assert sum(s["size"] for s in ins["segments"]) == len(cust)


@pytest.mark.parametrize("key,path,pattern", [
    ("eta_baseline_rmse", "reports/partB_eta_model.md", r"Baseline test RMSE[^*]*\*\*([\d.]+)\*\*"),
    ("anomaly_f1", "reports/partC_customer_intelligence.md", r"anomaly F1 \(test\): ([\d.]+)"),
    ("recommender_rmse", "reports/partC_customer_intelligence.md", r"recommender RMSE \(ALS, test\): ([\d.]+)"),
    ("support_hit_at_3", "reports/partD_support_assistant_qwen.md", r"Achieved: Hit@3 = ([\d.]+)"),
    ("api_p95_ms", "reports/partE_serving_and_responsible_ai.md", r"p95 \*\*([\d.]+) ms\*\*"),
    ("fpr_gap_max", "reports/partE_serving_and_responsible_ai.md", r"Largest FPR gap: \*\*([\d.]+)\*\*"),
])
def test_report_lines(ins, key, path, pattern):  # REQ-F-8
    text = (ROOT / path).read_text().replace("**anomaly", "anomaly").replace("**recommender", "recommender")
    m = re.search(pattern, text)
    assert m, pattern
    assert ins["figures"][key]["value"] == float(m.group(1))
    assert ins["figures"][key]["source"] == path
