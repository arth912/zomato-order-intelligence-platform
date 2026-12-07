"""Part A: clean, split, flag outliers, impute, audit, hypothesis tests -> reports/partA_data_audit.md.
Run: PYTHONPATH=. python scripts/partA_clean_and_audit.py
"""
import numpy as np
import pandas as pd
from scipy import stats

from src import audit
from src.cleaning import (assert_clean, clean_orders, flag_outliers, impute_train_test,
                          load_raw_orders, split_orders)

np.random.seed(42)
raw = load_raw_orders("data/orders.csv")
clean, log = clean_orders(raw, return_log=True)
assert_clean(clean)
print("cleaned row count:", len(clean))

train, test = split_orders(clean)           # split BEFORE any statistic
train, test = flag_outliers(train, test)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
tri, tei = impute_train_test(train, test)
tri.to_csv("data/train_imputed.csv", index=False)
tei.to_csv("data/test_imputed.csv", index=False)
n_out_tr, n_out_te = int(train.is_value_outlier.sum()), int(test.is_value_outlier.sum())
print("outliers flagged train/test:", n_out_tr, n_out_te)

# restore dtypes as saved/loaded by later parts
tri = pd.read_csv("data/train_imputed.csv")
merged = audit.merge_reference(tri)
by_cw, pct = audit.pandas_tables(merged)
diff = audit.numpy_vs_pandas_max_diff(merged)
print("max abs diff numpy vs pandas:", diff)
assert diff < 1e-6

# --- EDA (train only)
dt, ov = tri["delivery_time_min"], tri["order_value_inr"]
skew = pd.DataFrame({"variable": ["delivery_time_min", "order_value_inr"],
                     "skew_raw": [stats.skew(dt), stats.skew(ov)],
                     "skew_log1p": [stats.skew(np.log1p(dt)), stats.skew(np.log1p(ov))]})
num = tri.drop(columns=["order_id", "customer_id", "restaurant_id", "cancelled", "refund_issued"]).select_dtypes("number")
corr = num.corr()["delivery_time_min"].drop("delivery_time_min").sort_values(key=abs, ascending=False).head(3)
corr_df = pd.DataFrame({"feature": corr.index, "pearson_r": corr.values})

rawd = raw.drop_duplicates()
ts_out = int((~clean.order_ts.between(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-04-30 23:59"))).sum())
dq = pd.DataFrame([
    ["accuracy", "impossible item counts (0) and negative distances", int((rawd["items"] == 0).sum() + (rawd["distance_km"] < 0).sum()), "step 4"],
    ["completeness", "missing distance/prep/rider_load and text NA weather", int(rawd[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum() + (rawd["weather"] == "NA").sum()), "steps 2 and imputation"],
    ["consistency", "two date formats, city spelling/case, order values as text", int(rawd["order_ts"].str.contains("/").sum() + (~rawd["city"].isin(audit.CITY_ORDER)).sum() + rawd["order_value_inr"].astype(str).str.startswith("INR").sum()), "steps 2 and 3"],
    ["timeliness", "timestamps outside 2026-01-01..2026-04-30 or in the future", ts_out, "none needed"],
], columns=["dimension", "defect found", "affected rows", "fixed by"])

tests = audit.run_hypothesis_tests(tri)
logdf = pd.DataFrame(log).astype(object)
logdf.loc[len(logdf)] = ["5 flag outliers (train / test flagged)", f"{len(train)} / {len(test)}", f"{n_out_tr} / {n_out_te} flagged"]
logdf.loc[len(logdf)] = ["6 impute (train medians/mode)", f"{len(tri)} / {len(tei)}", 0]

L = ["# Part A — Data audit", "",
     "All statistics below are learned on the **training set only**; the test set is only used to apply fences and imputation values learned from training.", "",
     "## Cleaning log", "", audit.md_table(logdf), "",
     f"Cleaned row count: **{len(clean)}**. Split: {len(train)} train / {len(test)} test (80/20, seed 42, stratified on cancelled).", "",
     "## Merge check", "", "Merged with `indicator=\"_merge_restaurant\"` and `indicator=\"_merge_customer\"`; no `left_only` rows.", "",
     "### Mean delivery time, orders and cancellation rate by city and weather", "", audit.md_table(by_cw), "",
     "### Percent of orders with delivery_time_min above 60, by city", "", audit.md_table(pct.rename("pct_over_60").reset_index()), "",
     f"NumPy recomputation (masks and axis operations) agrees with pandas: max absolute difference = {diff:.3e}.", "",
     "## Skewness (train)", "", audit.md_table(skew), "",
     "## Top 3 features correlated with delivery_time_min", "", audit.md_table(corr_df), "",
     "## Data quality", "", audit.md_table(dq), "",
     "## Hypothesis tests (alpha = 0.05)", ""]
for t in tests:
    L += [f"### {t['name']}", "", f"- H0: {t['h0']}", f"- H1: {t['h1']}", f"- Test statistic: {t['statistic']:.4f}",
          f"- p-value: {t['p_value']:.4g}", f"- Significance level: {t['alpha']}", f"- Decision: {t['decision']}", f"- Note: {t['extra']}", ""]
    if "observed" in t:
        L += ["Observed frequencies:", "", audit.md_table(t["observed"], index=True), "", "Expected frequencies:", "",
              audit.md_table(t["expected"], index=True), ""]
L += ["Type I error for test 1: concluding rain changes delivery time when it does not (we would wrongly pad ETAs). "
      "Type II error: missing a real rain effect (we would show ETAs that are too optimistic in rain).", ""]
open("reports/partA_data_audit.md", "w").write("\n".join(L))
print("wrote reports/partA_data_audit.md")
