"""Build the console's offline findings file, dashboard/insights.json (spec F v1, REQ-F-7, REQ-F-8).

Every figure is read from a repo file produced by the Part A–E scripts and carries that file as its
source. Output is deterministic: sorted keys, fixed rounding, no timestamps.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import pandas as pd

from src.segmentation import SEG_FEATURES

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("dashboard/insights.json")

# (key, label, report path, regex on the report text with leading bold markers removed)
REPORT_FIGURES = [
    ("eta_baseline_rmse", "ETA baseline test RMSE (min)", "reports/partB_eta_model.md",
     r"Baseline test RMSE[^*]*\*\*(\d+(?:\.\d+)?)\*\*"),
    ("segment_k", "Customer segments (K)", "reports/partC_customer_intelligence.md", r"Chosen \*\*K = (\d+)\*\*"),
    ("segment_silhouette", "Segment silhouette", "reports/partC_customer_intelligence.md",
     r"highest silhouette, (\d+(?:\.\d+)?)\)"),
    ("anomaly_f1", "Anomaly detection F1 (test)", "reports/partC_customer_intelligence.md",
     r"anomaly F1 \(test\): (\d+(?:\.\d+)?)"),
    ("recommender_rmse", "Recommender RMSE (ALS, test)", "reports/partC_customer_intelligence.md",
     r"recommender RMSE \(ALS, test\): (\d+(?:\.\d+)?)"),
    ("support_hit_at_3", "Support retrieval Hit@3", "reports/partD_support_assistant_qwen.md",
     r"Achieved: Hit@3 = (\d+(?:\.\d+)?)"),
    ("support_mrr", "Support retrieval MRR", "reports/partD_support_assistant_qwen.md",
     r"Achieved: Hit@3 = [\d.]+, MRR = (\d+(?:\.\d+)?)"),
    ("api_p50_ms", "API latency p50 (ms)", "reports/partE_serving_and_responsible_ai.md", r"p50 \*\*(\d+(?:\.\d+)?) ms\*\*"),
    ("api_p95_ms", "API latency p95 (ms)", "reports/partE_serving_and_responsible_ai.md", r"p95 \*\*(\d+(?:\.\d+)?) ms\*\*"),
    ("fpr_gap_max", "Largest false-positive-rate gap", "reports/partE_serving_and_responsible_ai.md",
     r"Largest FPR gap: \*\*(\d+(?:\.\d+)?)\*\*"),
]


def _num(s: str) -> float | int:
    return int(s) if s.isdigit() else float(s)


def _report_value(root: Path, path: str, pattern: str) -> float | int:
    text = (root / path).read_text()
    text = text.replace("**anomaly", "anomaly").replace("**recommender", "recommender")
    m = re.search(pattern, text)
    if not m:
        raise ValueError(f"summary line not found in {path}: {pattern}")
    return _num(m.group(1))


def _segment_names(root: Path) -> dict[int, str]:
    text = (root / "reports/partC_customer_intelligence.md").read_text()
    return {int(a): b.strip() for a, b in re.findall(r"^\| (\d+) \| ([^|]+) \| \d+ \| 0\.\d+ \|", text, re.M)}


def build_insights(root: Path | str = ROOT) -> dict:
    root = Path(root)
    figs: dict[str, dict] = {}

    def add(key: str, label: str, value, source: str) -> None:
        figs[key] = {"label": label, "value": value, "source": source}

    log = pd.read_csv(root / "experiments/experiment_log.csv")
    final = log[log["run_id"] == "FINAL"].iloc[0]
    add("eta_test_rmse", "ETA final test RMSE (min)", round(float(final["test_rmse"]), 3),
        "experiments/experiment_log.csv")
    add("eta_test_mae", "ETA final test MAE (min)", round(float(final["test_mae"]), 3),
        "experiments/experiment_log.csv")

    thr = json.loads((root / "models/cancel_threshold.json").read_text())
    add("cancel_threshold", "Cancellation decision threshold", thr["threshold"], "models/cancel_threshold.json")
    add("cancel_fn_cost", "Cost of a missed cancellation (INR)", thr["fn_cost"], "models/cancel_threshold.json")
    add("cancel_fp_cost", "Cost of a false alarm (INR)", thr["fp_cost"], "models/cancel_threshold.json")

    for key, label, path, pattern in REPORT_FIGURES:
        add(key, label, _report_value(root, path, pattern), path)

    # Segment sizes: the saved pipeline (trusted, repo-local) re-predicts the customer table.
    pipe = joblib.load(root / "models/segment_pipeline.joblib")
    cust = pd.read_csv(root / "data/customers.csv")
    labels = pd.Series(pipe.predict(cust[SEG_FEATURES]))
    names = _segment_names(root)
    segments = []
    for seg, size in labels.value_counts().sort_index().items():
        part = cust[labels.values == seg]
        segments.append({
            "segment": int(seg), "name": names.get(int(seg), f"Segment {seg}"), "size": int(size),
            "share": round(int(size) / len(cust), 3),
            "monthly_orders": round(float(part["monthly_orders"].mean()), 2),
            "avg_order_value_inr": round(float(part["avg_order_value_inr"].mean()), 2),
            "promo_share": round(float(part["promo_share"].mean()), 2),
            "late_night_share": round(float(part["late_night_share"].mean()), 2),
        })

    rest = pd.read_csv(root / "data/restaurants.csv").sort_values("restaurant_id")
    restaurants = [{"id": int(r.restaurant_id), "cuisine": str(r.cuisine), "rating": float(r.rating),
                    "prep_min": float(r.avg_prep_min), "price_tier": int(r.price_tier)}
                   for r in rest.itertuples(index=False)]

    return {"generated_by": "scripts/build_dashboard_data.py", "figures": figs, "segments": segments,
            "restaurants": restaurants}


def write_insights(root: Path | str = ROOT, out: Path | str | None = None) -> dict:
    root = Path(root)
    data = build_insights(root)
    path = Path(out) if out is not None else root / OUT
    path.write_text(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return data
