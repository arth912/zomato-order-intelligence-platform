"""Part C: segmentation, anomaly detection, recommender. Run: PYTHONPATH=. python scripts/partC_intelligence.py
Writes reports/partC_customer_intelligence.md and models/segment_pipeline.joblib (spec C v1)."""
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from src.anomaly import RobustZ, anomaly_features, make_isolation_forest, prf
from src.audit import md_table as _md_table
from src.recommender import (ALS, BiasBaseline, GlobalMean, Popularity, hit_at_n, rmse, sparsity,
                             three_way_split)
from src.segmentation import SEG_FEATURES, choose_k, k_sweep, make_segment_pipeline, profile, stability

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
R = []  # report lines


def check(cond: bool, what: str) -> None:
    """Hard check that survives `python -O` (bandit B101)."""
    if not cond:
        raise RuntimeError(f"check failed: {what}")


def md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    """Integer columns print as integers (iterrows would upcast them to float)."""
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_integer_dtype(d[c]) or pd.api.types.is_bool_dtype(d[c]):
            d[c] = d[c].astype(str)
    return _md_table(d, floatfmt)


# ======================= Stage 1: segmentation =======================
cust = pd.read_csv("data/customers.csv")
sweep = k_sweep(cust, range(2, 9))
K = choose_k(sweep)
st = stability(cust, K)
seg_pipe = make_segment_pipeline(K).fit(cust[SEG_FEATURES])
labels = seg_pipe.predict(cust[SEG_FEATURES])
joblib.dump(seg_pipe, "models/segment_pipeline.joblib")
reloaded = joblib.load("models/segment_pipeline.joblib")      # trusted, repo-local artefact
check((reloaded.predict(cust[SEG_FEATURES]) == labels).all(), "reloaded pipeline labels")
prof = profile(cust, labels)
drops = sweep.inertia.diff().abs()
R += ["# Part C — Customer intelligence", "",
      "Spec: `specs/C-customer-intelligence.v1.md`. Re-run: `PYTHONPATH=. python scripts/partC_intelligence.py` (seed 42).", "",
      "## Stage 1 — Customer segmentation", "",
      f"Data: `customers.csv`, {len(cust):,} customers. Features: {', '.join(SEG_FEATURES)}, standardised with "
      "`StandardScaler` inside the saved Pipeline (the features are on very different scales: INR vs shares). "
      "`customer_id` is excluded because it is an identifier with no behavioural meaning; `city` is excluded because "
      "segments should describe behaviour, and city is better used afterwards to size each segment per market.", "",
      "### K sweep (KMeans, n_init=10, random_state=42)", "", md_table(sweep), "",
      f"Chosen **K = {K}** (highest silhouette, {sweep.silhouette.max():.3f}). Elbow: inertia falls by "
      f"{drops.iloc[1]:,.0f} from K=2 to K=3 but only {drops.iloc[2]:,.0f} from K=3 to K=4 and less after, "
      "so the elbow and the silhouette agree on K=3.", "",
      "### Stability", "",
      f"Refitting K={K} with seeds 42–46: minimum pairwise adjusted Rand index **{st['min_seed_ari']:.4f}** "
      f"(target ≥ 0.90). Agreement with Ward agglomerative clustering at K={K}: adjusted Rand index **{st['ward_ari']:.4f}**.", "",
      "### Segment profiles (feature means in original units)", "",
      md_table(prof[["segment", "name", "size", "share"] + SEG_FEATURES], floatfmt="{:.2f}"), "",
      "### Suggested action per segment", "",
      md_table(prof[["segment", "name", "action"]]), "",
      f"Saved pipeline: `models/segment_pipeline.joblib`; reloaded and re-predicted all {len(cust):,} customers with identical labels (assertion passed).", ""]
print(f"segmentation: K={K} silhouette={sweep.silhouette.max():.3f} seed ARI={st['min_seed_ari']:.4f} ward ARI={st['ward_ari']:.4f}")

# ======================= Stage 2: anomaly detection =======================
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
truth = set(pd.read_csv("data/anomaly_truth.csv").order_id)        # scoring only, never fitted on
y_tr, y_te = train.order_id.isin(truth).astype(int), test.order_id.isin(truth).astype(int)
Xtr_raw = anomaly_features(train)
fill = Xtr_raw.median()                                             # train-only statistics
rz = RobustZ(3.5).fit(train)
iso = make_isolation_forest().fit(Xtr_raw.fillna(fill))
preds = {
    "a) IQR flag (Part A)": (train.is_value_outlier.to_numpy(), test.is_value_outlier.to_numpy()),
    "b) robust z (median/MAD, abs z > 3.5)": (rz.predict(train), rz.predict(test)),
    "c) IsolationForest (contamination 0.01)": (iso.predict(Xtr_raw.fillna(fill)) == -1,
                                                iso.predict(anomaly_features(test).fillna(fill)) == -1),
}
rows = []
for name, (ptr, pte) in preds.items():
    for split, y, p in [("train", y_tr, ptr), ("test", y_te, pte)]:
        m = prf(y, p)
        check(abs(m["precision"] - precision_score(y, p, zero_division=0)) < 1e-12, "hand precision == sklearn")
        check(abs(m["recall"] - recall_score(y, p, zero_division=0)) < 1e-12, "hand recall == sklearn")
        check(abs(m["f1"] - f1_score(y, p, zero_division=0)) < 1e-12, "hand f1 == sklearn")
        rows.append({"detector": name, "split": split, "flagged": int(np.sum(p)), "tp": m["tp"], "fp": m["fp"],
                     "fn": m["fn"], "precision": m["precision"], "recall": m["recall"], "f1": m["f1"]})
anom = pd.DataFrame(rows)
tr_f1 = anom[anom.split == "train"].set_index("detector").f1
best_det = tr_f1.idxmax()
anom_f1 = float(anom.query("split == 'test' and detector == @best_det").f1.iloc[0])
R += ["## Stage 2 — Anomaly detection (abnormal baskets)", "",
      f"Data: Part A `train.csv` ({len(train):,} rows, {int(y_tr.sum())} true anomalies) and `test.csv` "
      f"({len(test):,} rows, {int(y_te.sum())} true anomalies). Features: items, order_value_inr, value_per_item "
      "(value divided by items; undefined when items is 0 or missing, then filled with the train median for IsolationForest). "
      "Medians, MADs, fill values and the IsolationForest are fitted on train only; contamination 0.01 is fixed a priori "
      "(about 1% of orders), not tuned. `anomaly_truth.csv` is read only to score the flags.", "",
      md_table(anom), "",
      "Hand-computed precision, recall and F1 equal scikit-learn's for every row (asserted in the script).", "",
      f"Detector chosen by **train** F1: {best_det}. **anomaly F1 (test): {anom_f1:.4f}**.", "",
      "Reading: the IQR fence on order value catches every injected basket but also flags legitimately large, "
      "high-tier orders (false positives). The robust z-score adds items and value per item, and IsolationForest "
      "looks at the joint shape of the three features; both cut the false positives.", ""]
print(f"anomaly: best by train F1 = {best_det}, test F1 = {anom_f1:.4f}")

# ======================= Stage 3: recommender =======================
inter = pd.read_csv("data/interactions.csv")
rest = pd.read_csv("data/restaurants.csv").set_index("restaurant_id")
fit_r, val_r, test_r = three_way_split(inter)
train_r = pd.concat([fit_r, val_r])
bias_grid = pd.DataFrame([{"lam": lam, "val_rmse": rmse(val_r.rating, BiasBaseline(lam).fit(fit_r).predict(val_r))}
                          for lam in [1, 5, 10, 25, 50, 100]])
best_lam = float(bias_grid.loc[bias_grid.val_rmse.idxmin(), "lam"])
als_grid = pd.DataFrame([{"factors": f, "reg": g, "val_rmse": rmse(val_r.rating, ALS(f, g).fit(fit_r).predict(val_r))}
                         for f in [2, 4, 8, 16] for g in [0.05, 0.1, 0.3, 1.0]])
bf = als_grid.loc[als_grid.val_rmse.idxmin()]
models = {"global mean": GlobalMean().fit(train_r), f"bias baseline (λ={best_lam:g})": BiasBaseline(best_lam).fit(train_r),
          f"ALS (factors={int(bf.factors)}, reg={bf.reg:g})": ALS(int(bf.factors), float(bf.reg)).fit(train_r)}
res = pd.DataFrame([{"model": n, "test_rmse": rmse(test_r.rating, m.predict(test_r))} for n, m in models.items()])
als = list(models.values())[-1]
rec_rmse = float(res.test_rmse.iloc[-1])
check(rec_rmse < 0.8 * res.test_rmse.iloc[0] and rec_rmse < 0.8 * res.test_rmse.iloc[1], "ALS 20% below both baselines")
pop = Popularity().fit(train_r)
hits = pd.DataFrame([{"model": "popularity (most ratings ≥ 4)", "Hit@5": hit_at_n(pop, train_r, test_r)},
                     {"model": "ALS", "Hit@5": hit_at_n(als, train_r, test_r)}])
counts = train_r.user_id.value_counts()
sample_users = counts[counts >= 8].sort_index().sample(3, random_state=SEED).index
ex = []
for j, u in enumerate(sample_users, 1):
    seen = train_r[train_r.user_id == u]
    liked = sorted(set(rest.loc[seen[seen.rating >= 4].restaurant_id, "cuisine"]))
    top = als.top_n(u, train_r, 5)
    ex.append({"user": f"User {j}", "train ratings": len(seen), "cuisines rated ≥ 4 in train": ", ".join(liked) or "none",
               "top-5 recommended cuisines": ", ".join(rest.loc[top, "cuisine"])})
n_cold = int((~test_r.user_id.isin(train_r.user_id)).sum())
R += ["## Stage 3 — Restaurant recommender", "",
      f"Data: `interactions.csv`, {len(inter):,} ratings, {inter.user_id.nunique():,} users × "
      f"{inter.restaurant_id.nunique()} restaurants, sparsity **{sparsity(inter):.4f}** (users here are a separate "
      "rating panel, not `customers.csv`). Split: 80/20 train/test (random_state=42); 20% of train held out as "
      f"validation for every hyper-parameter choice; chosen models refit on full train ({len(train_r):,} ratings). "
      f"{n_cold} test ratings belong to users unseen in train and get the global-mean fallback.", "",
      "### Validation: bias-baseline shrinkage", "", md_table(bias_grid), "",
      "### Validation: ALS factors × regularisation", "", md_table(als_grid), "",
      f"Chosen ALS: factors={int(bf.factors)}, reg={bf.reg:g} (validation RMSE {bf.val_rmse:.4f}).", "",
      "### Test RMSE (reported once per model)", "", md_table(res), "",
      f"**recommender RMSE (ALS, test): {rec_rmse:.4f}**, {1 - rec_rmse / res.test_rmse.iloc[0]:.1%} below the global mean. "
      "The bias baseline does not beat the global mean: ratings are driven by a user × cuisine taste interaction, "
      "so per-user and per-restaurant offsets carry almost no signal, while low-rank factors capture the taste groups.", "",
      "### Ranking quality", "", md_table(hits), "",
      "Hit@5 = share of test users with at least one test rating ≥ 4 whose liked restaurant appears in their top-5 "
      "unseen recommendations (users unseen in train excluded).", "",
      "### Example recommendations (sample users, labelled by position only)", "", md_table(pd.DataFrame(ex)), "",
      "## Limitations", "",
      "- All data is synthetic with planted structure (three customer segments, injected baskets, three taste groups), so "
      "the high scores show the methods recover planted signal, not that they would match on real orders.",
      "- Anomaly truth covers only one kind of anomaly (very large baskets); fraud or promo abuse would need other features.",
      "- Segment names and actions are rule-based summaries of the profile table, to be validated with the business.",
      "- The recommender ignores context (time, city, price) and cold-start users only get the global mean.",
      "- `models/segment_pipeline.joblib` must only ever be loaded from the repository's `models/` folder.", ""]
open("reports/partC_customer_intelligence.md", "w").write("\n".join(R))
print(f"chosen K={K} | anomaly F1={anom_f1:.4f} | recommender RMSE={rec_rmse:.4f}")
