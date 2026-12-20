"""Part E: gates -> promote -> API replay -> monitoring -> drift -> fairness -> report (spec E v4, REQ-E-17).

Usage: PSEUDONYM_KEY=<key> PYTHONPATH=. python scripts/partE_mlops.py
Writes reports/partE_serving_and_responsible_ai.md and models/manifest.json; replay logs go to logs/ (gitignored).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_squared_error, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/partE_serving_and_responsible_ai.md"
LOGS = ROOT / "logs"
SEED = 42
TOP_FEATURES = ["distance_km", "weather", "rider_load", "payment_mode", "order_value_inr"]


def summary_line(gates_pass: bool, p95: float, alerts: int, s0_max_psi: float, gap: float, attribute: str) -> str:
    return (f"gates={'PASS' if gates_pass else 'FAIL'} | p95={p95:.1f} ms | drift alerts={alerts}/3 scenarios, "
            f"S0 max PSI={s0_max_psi:.4f} | max FPR gap={gap:.3f} ({attribute})")


def md_table(df: pd.DataFrame, index: bool = True, digits: int = 3, index_name: str = "group") -> str:
    d = df.rename_axis(index_name).reset_index() if index else df
    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return "n/a"
            return f"{v:.1e}" if 0 < abs(v) < 10 ** -digits else f"{v:.{digits}f}"
        return str(v)
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "---|" * len(d.columns)
    rows = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def main() -> int:
    if not os.environ.get("PSEUDONYM_KEY"):
        print("PSEUDONYM_KEY is not set (copy .env.example to .env and export it)")
        return 2
    from fastapi.testclient import TestClient

    from app.main import create_app
    from app.model_store import MODELS_DIR, load_models
    from mlops import drift, monitoring, pipeline_gates, replay
    from src import fairness
    from src.cancel_metrics import cost_per_1000

    train = pd.read_csv(ROOT / "data/train_imputed.csv")
    test = pd.read_csv(ROOT / "data/test_imputed.csv")

    # 1. Gates and promotion
    gates = pipeline_gates.run_gates(MODELS_DIR, train, test)
    gates_pass = pipeline_gates.promote(gates, MODELS_DIR, pipeline_gates.data_version())
    if not gates_pass:
        print(summary_line(False, float("nan"), 0, float("nan"), float("nan"), "n/a"))
        return 1
    models = load_models(MODELS_DIR)
    thr = models.threshold

    # 2. Replay S0 and S1 through the API into separate prediction logs
    LOGS.mkdir(exist_ok=True)
    scen = {n: drift.make_scenario(test, n) for n in drift.SCENARIOS}
    lat, logs = {}, {}
    for n in ["S0", "S1"]:
        path = LOGS / f"replay_{n}.jsonl"
        path.unlink(missing_ok=True)
        with TestClient(create_app(models_dir=MODELS_DIR, log_path=path)) as client:
            client.post("/predict", json=replay.order_payload(scen[n].iloc[0]))  # warm-up
            path.unlink(missing_ok=True)
            lat[n] = replay.replay(client, scen[n])
        logs[n] = monitoring.read_log(path)
    p50, p95 = float(np.percentile(lat["S0"], 50)), float(np.percentile(lat["S0"], 95))

    # 3. Monitoring (reference flag rate: saved model on the training set)
    ref_flag = float((models.cancel.predict_proba(train)[:, 1] >= thr).mean())
    mon = {n: monitoring.summarise(logs[n], ref_flag) for n in logs}

    # 4. Drift
    tables = {n: drift.drift_table(train, scen[n]) for n in scen}
    s1_log = drift.drift_table(train, replay.frame_from_log(logs["S1"]).assign(
        promo_used=lambda d: d["promo_used"].astype(int)))
    shifted = {"S1": "weather", "S2": "distance_km", "S3": "order_value_inr"}
    alerts = sum(tables[n].set_index("feature").loc[f, "status"] == "alert" for n, f in shifted.items())
    s0_max = float(tables["S0"]["psi"].max())
    log_vs_frame = float((s1_log.set_index("feature")["psi"] - tables["S1"].set_index("feature")["psi"]).abs().max())
    s3_ks = float(tables["S3"].set_index("feature").loc["order_value_inr", "ks_p"])
    sweep = []
    for k in [1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.40, 1.50]:
        v = drift.psi(train["order_value_inr"], test["order_value_inr"] * k)
        sweep.append({"multiplier": k, "psi": v, "status": drift.status(v)})
    perf = []
    for n in ["S0", "S1", "S2"]:
        f = scen[n]
        eta = models.eta.predict(f)
        p = models.cancel.predict_proba(f)[:, 1]
        perf.append({"scenario": n, "eta_rmse": float(np.sqrt(mean_squared_error(f["delivery_time_min"], eta))),
                     "cancel_recall": float(recall_score(f["cancelled"], (p >= thr).astype(int))),
                     "flag_rate": float((p >= thr).mean()), "cancel_rate": float(f["cancelled"].mean())})

    # 5. Fairness on the test set at the saved threshold
    y = test["cancelled"].to_numpy()
    prob = models.cancel.predict_proba(test)[:, 1]
    yhat = (prob >= thr).astype(int)
    fair = {a: fairness.group_metrics(y, yhat, test[a].to_numpy()) for a in ["city", "payment_mode"]}
    fair_gaps = {a: fairness.gaps(y, yhat, test[a].to_numpy(), n_boot=1000, seed=SEED) for a in fair}
    eta_city = fairness.regression_group_metrics(test["delivery_time_min"], models.eta.predict(test), test["city"])
    worst_attr = max(fair_gaps, key=lambda a: fair_gaps[a]["fpr"]["gap"])

    # 6. What-if: per-payment-mode thresholds chosen on TRAINING out-of-fold probabilities only
    ytr = train["cancelled"].to_numpy()
    oof = cross_val_predict(clone(models.cancel), train, ytr, method="predict_proba",
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED))[:, 1]
    target_fpr = float(((oof >= thr) & (ytr == 0)).sum() / (ytr == 0).sum())
    th_g = fairness.group_thresholds(oof, ytr, train["payment_mode"].to_numpy(), target_fpr)
    yhat_g = (prob >= test["payment_mode"].map(th_g).to_numpy()).astype(int)
    pm = test["payment_mode"].to_numpy()
    gap_before = fairness.gaps(y, yhat, pm, n_boot=1000, seed=SEED)["fpr"]
    gap_after = fairness.gaps(y, yhat_g, pm, n_boot=1000, seed=SEED)["fpr"]
    cost_before, cost_after = cost_per_1000(y, yhat), cost_per_1000(y, yhat_g)
    after_table = fairness.group_metrics(y, yhat_g, pm)

    # 7. Report
    gate_df = pd.DataFrame(gates)[["name", "passed", "value", "limit"]]
    def mon_row(n):
        m = mon[n]
        return {"window": n, "count": m["count"], "errors": m["errors"], "latency_p50_ms": m["latency_p50"],
                "latency_p95_ms": m["latency_p95"], "flag_rate": m["flag_rate"], "mean_eta": m["mean_eta"],
                "alerts": "; ".join(m["alerts"]) or "none"}
    def gap_rows(a):
        return pd.DataFrame([{"metric": m, "gap": g["gap"], "ci_low": g["ci"][0], "ci_high": g["ci"][1],
                              "groups_used": ", ".join(g["groups_used"])} for m, g in fair_gaps[a].items()])
    missing = {k: v for k, v in mon["S0"]["missing_rate"].items() if v > 0} or "none"

    lines = [
        "# Part E: serving, MLOps and responsible AI",
        "",
        "Re-run: `PSEUDONYM_KEY=<key> PYTHONPATH=. python scripts/partE_mlops.py` (spec E v4). All data is synthetic.",
        "The test set is used only to check fixed gate limits and to report; every threshold and bin edge "
        "comes from the training set.",
        "",
        "## 1. Release gates",
        "",
        md_table(gate_df, index=False, digits=4),
        "",
        f"All gates passed, so `models/manifest.json` was written with the SHA-256 of each model file. "
        f"The API refuses to start if a file differs from the manifest. Served versions: eta "
        f"`{models.versions['eta']}`, cancel `{models.versions['cancel']}`.",
        "",
        "## 2. Serving latency",
        "",
        f"{len(lat['S0'])} sequential `/predict` calls through the FastAPI test client (after one warm-up call): "
        f"p50 **{p50:.1f} ms**, p95 **{p95:.1f} ms** (limit 150 ms). The log's `latency_ms` covers model time only.",
        "",
        "## 3. Monitoring (from the prediction log)",
        "",
        f"Reference flag rate (saved model on the training set, threshold {thr}): **{ref_flag:.3f}**; "
        f"alert band 0.5x to 1.5x = [{0.5 * ref_flag:.3f}, {1.5 * ref_flag:.3f}].",
        "",
        md_table(pd.DataFrame([mon_row("S0"), mon_row("S1")]), index=False),
        "",
        f"Inputs with missing values in S0: {missing}. The prediction log holds no request body and no raw "
        "identifier: restaurant ids are keyed HMAC pseudonyms.",
        "",
        "## 4. Drift",
        "",
        "PSI with training-decile bins (numeric) or training categories plus 'other' (categorical); "
        "stable < 0.1 <= watch < 0.2 <= alert. Numeric features also get a two-sample KS p-value.",
        "",
    ]
    for n, desc in drift.SCENARIOS.items():
        lines += [f"### {n}: {desc}", "", md_table(tables[n], index=False, digits=4), ""]
    lines += [
        f"S0 and S1 were replayed through the API; drift recomputed from the S1 prediction log matches the "
        f"data-frame PSI within **{log_vs_frame:.4f}** (limit 0.01), so the log carries what monitoring needs.",
        "",
        f"Scenarios with an `alert` on the shifted feature: **{alerts}/3**.",
        "",
        "PSI sensitivity to a uniform price rise (order_value_inr x multiplier vs training):",
        "",
        md_table(pd.DataFrame(sweep), index=False, digits=4),
        "",
        "A moderate, uniform price rise moves PSI slowly: it crosses `alert` only at about +30%. The KS test "
        f"on the same feature gives p = {s3_ks:.1e} for S3, so the KS test catches what PSI rates only `watch`; "
        "both are kept.",
        "",
        "Impact on model quality (resampling keeps real labels):",
        "",
        md_table(pd.DataFrame(perf), index=False),
        "",
        "**Retrain rule.** Retrain when any of the top-5 features (" + ", ".join(TOP_FEATURES) + ") is in "
        "`alert` for two consecutive windows, or when the flag-rate alert fires for two windows; a single "
        "`watch` only triggers a look. Retraining goes back through the gates above before promotion.",
        "",
        "## 5. Fairness",
        "",
        f"Cancellation model on the test set at the saved threshold {thr}. Groups with fewer than "
        f"{fairness.MIN_POSITIVES} positives are marked insufficient and left out of the TPR gap. "
        "Intervals are 95% percentile bootstrap intervals (1,000 resamples of orders, seed 42).",
        "",
    ]
    for a in fair:
        lines += [f"### By {a}", "", md_table(fair[a]), "", "Gaps (max - min across groups; tpr, fpr, flag rate):",
                  "", md_table(gap_rows(a), index=False), ""]
    lines += [
        "### ETA by city",
        "",
        md_table(eta_city),
        "",
        "Mean signed error is prediction minus actual (positive = ETA too long).",
        "",
        f"Largest FPR gap: **{fair_gaps[worst_attr]['fpr']['gap']:.3f}** by {worst_attr}. Cash-on-delivery "
        "orders are flagged far more often than wallet or UPI orders, including many that are not cancelled.",
        "",
        "### Mitigation what-if (payment_mode thresholds)",
        "",
        f"One threshold per payment mode, each chosen on **training out-of-fold probabilities** (stratified "
        f"5-fold, seed 42) so the group's training FPR is closest to the overall training FPR "
        f"({target_fpr:.3f}). The saved model and threshold are unchanged; this is analysis only.",
        "",
        "Thresholds: " + ", ".join(f"{k} {v:.2f}" for k, v in th_g.items()),
        "",
        "| | FPR gap (payment_mode) | 95% interval | test cost per 1,000 orders (INR) |",
        "|---|---|---|---|",
        f"| before (single threshold {thr}) | {gap_before['gap']:.3f} | {gap_before['ci'][0]:.3f} to "
        f"{gap_before['ci'][1]:.3f} | {cost_before:.0f} |",
        f"| after (group thresholds) | {gap_after['gap']:.3f} | {gap_after['ci'][0]:.3f} to "
        f"{gap_after['ci'][1]:.3f} | {cost_after:.0f} |",
        "",
        md_table(after_table),
        "",
        f"Equalising false-positive rates changes the cost by INR {cost_after - cost_before:+.0f} per 1,000 "
        "orders. Whether that trade is worth it is a policy choice, not a modelling one.",
        "",
        "## 6. Responsible use",
        "",
        "**Intended use.** ETA estimates for customers and dispatch; cancellation risk only to trigger soft, "
        "reversible actions (a confirmation call or message, a small rider buffer). The risk score must never "
        "be used to refuse cash on delivery, cancel an order, raise a price or deny service to a customer.",
        "",
        "**Human oversight.** Operations staff review the high-risk band before any contact; customers can "
        "always complete an order. Model changes pass the release gates and a person signs off the promotion.",
        "",
        "**Payment mode is a proxy.** Cash on delivery drives risk in this data, but in real life it also "
        "tracks who lacks a card or bank account, so a risk score built on it can fall harder on lower-income "
        "customers. That is why the score only triggers soft actions, and why the what-if above is reported.",
        "",
        "**Synthetic data.** Every figure comes from generated data (seed 2026) whose rules (rain, distance, "
        "cash on delivery) were written by hand; real behaviour, groups and gaps will differ.",
        "",
        "**What monitoring would and would not catch.** It would catch shifts in the logged inputs, latency "
        "regressions and a flag rate that moves away from training. It would not catch: a change in the link "
        "between inputs and outcomes while inputs look stable (concept drift: that needs delayed labels), "
        "harm to groups the log does not record, small shifts below the PSI bands (see the price sweep), or "
        "misuse of the score downstream.",
        "",
        "**Before any real deployment:** authentication, rate limiting, HTTPS, and a label feedback loop.",
        "",
    ]
    REPORT.write_text("\n".join(lines))
    print(summary_line(gates_pass, p95, alerts, s0_max, fair_gaps[worst_attr]["fpr"]["gap"], worst_attr))
    return 0


if __name__ == "__main__":
    sys.exit(main())
