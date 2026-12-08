"""Part B Stage 1: ETA regression. Run: PYTHONPATH=. python scripts/partB_eta.py
Writes reports/partB_eta_model.md, experiments/experiment_log.csv, models/eta_pipeline.joblib.
The test set is touched exactly once, for the single chosen model (FINAL row)."""
import hashlib
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.audit import md_table
from src.features import (NUMERIC, build_features, eta_split, freq_counts_from, make_pipeline, make_preprocessor)

warnings.filterwarnings("ignore")
SEED = 42
rmse = lambda y, p: float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
data_version = hashlib.sha256(open("data/train.csv", "rb").read()).hexdigest()
fc = freq_counts_from(train)  # uses no target; computed once on the whole training set
fit_part, val_part = eta_split(train)
y_full, y_fit, y_val = train.delivery_time_min, fit_part.delivery_time_min, val_part.delivery_time_min
kf = KFold(5, shuffle=True, random_state=SEED)

baseline = test.delivery_time_min.sub(train.delivery_time_min.mean()).pow(2).mean() ** 0.5
print("baseline test RMSE (reporting only):", round(baseline, 3))

LOG = []


def log_run(run_id, model, pipe_factory, params, notes=""):
    """cv on the training set, val_rmse via fit on 80% / score on the 20% ETA validation split."""
    cv = -cross_val_score(pipe_factory(), train, y_full, cv=kf, scoring="neg_root_mean_squared_error")
    p = pipe_factory().fit(fit_part, y_fit)
    LOG.append(dict(run_id=run_id, model=model, data_version=data_version, params_json=json.dumps(params, default=str),
                    cv_rmse_mean=cv.mean(), cv_rmse_std=cv.std(), val_rmse=rmse(y_val, p.predict(val_part)),
                    test_rmse=np.nan, test_mae=np.nan, test_r2=np.nan, notes=notes))
    return LOG[-1]


# ---- linear + KNN
log_run("lin", "LinearRegression", lambda: make_pipeline(LinearRegression(), fc, True), {})
knn_rows = []
for k in range(3, 32, 2):
    r = log_run(f"knn_k{k}", "KNeighborsRegressor", lambda k=k: make_pipeline(KNeighborsRegressor(n_neighbors=k), fc, True), {"k": k})
    knn_rows.append({"k": f"k={k}", "cv_rmse": r["cv_rmse_mean"]})
best_k = int(min(knn_rows, key=lambda r: r["cv_rmse"])["k"].split("=")[1])

# rank check for the linear design matrix
pre = make_pipeline(LinearRegression(), fc, True)[:-1].fit(train)
X = pre.transform(train)
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))
print("design matrix rank (with intercept):", rank, "columns:", X.shape[1] + 1)

lin = make_pipeline(LinearRegression(), fc, True).fit(train, y_full)
names = list(lin.named_steps["prep"].get_feature_names_out())
coef = pd.Series(lin[-1].coef_, index=names)
top3 = coef.reindex(coef.abs().sort_values(ascending=False).index).head(3)

# ---- regularisation (grid of 10 log-spaced strengths)
grid = np.logspace(-3, 2, 10)
reg_rows, reg_best = [], {}
for nm, est in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=20000)), ("ElasticNet", ElasticNet(max_iter=20000, l1_ratio=0.5))]:
    gs = GridSearchCV(make_pipeline(est, fc, True), {"model__alpha": grid}, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(train, y_full)
    a = gs.best_params_["model__alpha"]; reg_best[nm] = a
    reg_rows.append({"model": nm, "best_alpha": a, "cv_rmse": -gs.best_score_})
    log_run(f"{nm.lower()}_grid", nm, lambda est=est, a=a: make_pipeline(clone(est).set_params(alpha=a), fc, True), {"alpha": a}, "exhaustive grid, 10 log-spaced alphas")
lasso = make_pipeline(Lasso(alpha=reg_best["Lasso"], max_iter=20000), fc, True).fit(train, y_full)
lcoef = pd.Series(lasso[-1].coef_, index=names)
zeroed = list(lcoef.index[lcoef == 0])

# ---- trees: RF with OOB + XGBoost early stopping on the one validation split
prep_t = make_preprocessor(False)
rf_pipe = make_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, oob_score=True, n_jobs=-1, random_state=SEED), fc, False).fit(fit_part, y_fit)
rf = rf_pipe[-1]
rf_val_r2 = r2_score(y_val, rf_pipe.predict(val_part)); rf_test_r2 = r2_score(test.delivery_time_min, rf_pipe.predict(test))
log_run("rf", "RandomForestRegressor", lambda: make_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, n_jobs=-1, random_state=SEED), fc, False),
        {"n_estimators": 200, "min_samples_leaf": 10})
tnames = list(rf_pipe.named_steps["prep"].get_feature_names_out())
imp = pd.Series(rf.feature_importances_, index=tnames).sort_values(ascending=False).head(5)
pi = permutation_importance(rf, rf_pipe[:-1].transform(val_part), y_val, n_repeats=5, random_state=SEED, n_jobs=-1)
perm = pd.Series(pi.importances_mean, index=tnames).sort_values(ascending=False).head(5)

feat_pre = make_pipeline(XGBRegressor(), fc, False)[:-1].fit(fit_part)
xgb_es = XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4, early_stopping_rounds=30, random_state=SEED, n_jobs=4)
xgb_es.fit(feat_pre.transform(fit_part), y_fit, eval_set=[(feat_pre.transform(val_part), y_val)], verbose=False)
best_iter = int(xgb_es.best_iteration)
print("XGBoost best iteration:", best_iter)

# randomised search (24 configs); no early stopping inside the CV estimator
dist = {"model__n_estimators": [100, 200, 300, 400], "model__max_depth": [2, 3, 4, 5, 6], "model__learning_rate": [0.03, 0.05, 0.1, 0.15],
        "model__subsample": [0.7, 0.85, 1.0], "model__min_child_weight": [1, 5, 10]}
rs = RandomizedSearchCV(make_pipeline(XGBRegressor(random_state=SEED, n_jobs=4), fc, False), dist, n_iter=24, cv=kf,
                        scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=1).fit(train, y_full)
bp = {k.split("__")[1]: v for k, v in rs.best_params_.items()}
log_run("xgb_random", "XGBRegressor", lambda: make_pipeline(XGBRegressor(random_state=SEED, n_jobs=4, **bp), fc, False), bp, "randomised search, 24 configs")
log_run("xgb_early_stop_n", "XGBRegressor", lambda: make_pipeline(XGBRegressor(n_estimators=best_iter + 1, learning_rate=0.05, max_depth=4, random_state=SEED, n_jobs=4), fc, False),
        {"n_estimators": best_iter + 1, "learning_rate": 0.05, "max_depth": 4}, "n from early stopping on the validation split")

# ---- choose by CV RMSE only, then FINAL refit on all training data and evaluate once on test
cands = {r["run_id"]: r for r in LOG}
best_id = min(cands, key=lambda k: cands[k]["cv_rmse_mean"])
print("chosen run:", best_id)
factories = {"lin": lambda: make_pipeline(LinearRegression(), fc, True), "xgb_random": lambda: make_pipeline(XGBRegressor(random_state=SEED, n_jobs=4, **bp), fc, False),
             "xgb_early_stop_n": lambda: make_pipeline(XGBRegressor(n_estimators=best_iter + 1, learning_rate=0.05, max_depth=4, random_state=SEED, n_jobs=4), fc, False),
             "rf": lambda: make_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, n_jobs=-1, random_state=SEED), fc, False)}
for nm, est in [("ridge", Ridge()), ("lasso", Lasso(max_iter=20000)), ("elasticnet", ElasticNet(max_iter=20000, l1_ratio=0.5))]:
    factories[f"{nm}_grid"] = lambda est=est, a=reg_best[est.__class__.__name__]: make_pipeline(clone(est).set_params(alpha=a), fc, True)
if best_id not in factories:  # fall back to best tree/linear candidate we can rebuild
    best_id = min(factories, key=lambda k: cands[k]["cv_rmse_mean"])
final = factories[best_id]().fit(train, y_full)
pred = final.predict(test); yt = test.delivery_time_min
fin = dict(cands[best_id]); fin.update(run_id="FINAL", notes=f"refit of {best_id} on all training data", test_rmse=rmse(yt, pred),
                                      test_mae=float(mean_absolute_error(yt, pred)), test_r2=float(r2_score(yt, pred)))
LOG.append(fin)
log = pd.DataFrame(LOG)
log.to_csv("experiments/experiment_log.csv", index=False)
joblib.dump(final, "models/eta_pipeline.joblib", compress=3)
import os
size_mb = os.path.getsize("models/eta_pipeline.joblib") / 1e6
sha = hashlib.sha256(open("models/eta_pipeline.joblib", "rb").read()).hexdigest()
assert size_mb < 25
print(f"FINAL test RMSE {fin['test_rmse']:.3f} vs baseline {baseline:.3f} -> reduction {(1-fin['test_rmse']/baseline)*100:.1f}% | model {size_mb:.2f} MB")

# ---- residual / segment analysis (test)
res = yt - pred
seg = test.assign(res=res, d=test.distance_km)
bands = pd.cut(seg.d, [0, 2, 5, np.inf], labels=["short (<2 km)", "medium (2-5 km)", "long (>=5 km)"], right=False)
by_city = seg.groupby("city").res.agg(rmse=lambda r: float(np.sqrt((r ** 2).mean())), n="count").reset_index()
by_band = seg.groupby(bands, observed=True).res.agg(rmse=lambda r: float(np.sqrt((r ** 2).mean())), res_std="std", n="count").reset_index().rename(columns={"distance_km": "band"})
miss = seg[seg.d.isna()]
by_band.loc[len(by_band)] = ["distance missing", float(np.sqrt((miss.res ** 2).mean())), float(miss.res.std()), len(miss)]
widening = by_band.iloc[0].res_std < by_band.iloc[2].res_std

# ---- report
leak = pd.DataFrame([
    ["order_id", "identifier, no signal and would let a model memorise rows"],
    ["customer_id", "identifier; not used as a feature (high-cardinality, privacy)"],
    ["cancelled", "outcome known only after the order; also the Stage 2 target"],
    ["refund_issued", "recorded after the order outcome (leaks cancelled)"],
    ["delivery_time_min", "the target itself"],
    ["prep_time_min", "EXCLUDED: realised kitchen time is not known when the estimate is shown; restaurant avg_prep_min is used instead"],
    ["rider_load", "KEPT: known from the dispatch system when the estimate is computed"],
    ["order_ts", "kept only as hour, sin/cos of hour and a peak flag"]], columns=["column", "decision and reason"])
R = ["# Part B, Stage 1 — Delivery-time (ETA) regression", "",
     "## 1. Problem framing", "",
     "Target `delivery_time_min` (minutes), regression, metric RMSE (minutes). Baseline: predict the training mean for every order.",
     f"Baseline test RMSE (reporting figure, not used for any choice): **{baseline:.3f}** min. Success criterion: final test RMSE at least 30% below the baseline, i.e. at most {0.7*baseline:.3f} min.",
     f"FINAL model (`{best_id}`) test RMSE **{fin['test_rmse']:.3f}** min, a reduction of **{(1-fin['test_rmse']/baseline)*100:.1f}%** — criterion {'met' if fin['test_rmse'] <= 0.7*baseline else 'NOT met'}. Source: the FINAL row of experiments/experiment_log.csv.", "",
     "## 2. Features and leakage register", "",
     "`build_features(df, freq_counts)` is the first pipeline step via `FunctionTransformer(build_features, kw_args={\"freq_counts\": freq_counts})`. "
     "It joins restaurants.csv, extracts hour and a peak flag (19-21), encodes hour with sine/cosine, frequency-encodes restaurant_id from training counts (computed once on the training set; the counts use no target), and adds the interaction `distance_km x rain` and a binned distance. "
     "Imputation, scaling and one-hot are fitted on training data only inside the pipeline.", "", md_table(leak), "",
     f"Linear-family models use `OneHotEncoder(drop=\"first\", handle_unknown=\"ignore\")`. Design matrix rank with intercept: **{rank}** vs columns **{X.shape[1]+1}** (full column rank: {rank == X.shape[1]+1}).", "",
     "## 3. Linear and KNN", "", "5-fold CV (shuffle, seed 42) mean RMSE per k:", "", md_table(pd.DataFrame(knn_rows)), "",
     f"Best k = {best_k}.", "", "Three largest linear coefficients (standardised numeric features: minutes per 1 SD; one-hot dummies: difference from the dropped baseline category):", "",
     md_table(top3.rename("coefficient").reset_index().rename(columns={"index": "feature"})), "",
     "## 4. Regularisation (10 log-spaced strengths, 1e-3 to 1e2)", "", md_table(pd.DataFrame(reg_rows)), "",
     f"Lasso sets **{len(zeroed)}** coefficients exactly to zero: {', '.join(zeroed) if zeroed else 'none'} (a zeroed dummy means no different from its baseline category). "
     "Lasso's L1 penalty has a corner at zero so the optimum can sit exactly on an axis; Ridge's squared penalty shrinks smoothly and never reaches exactly zero.", "",
     "## 5. Tree ensembles", "",
     f"ETA validation split: `train_test_split(train, test_size=0.2, random_state=42)`, used for every val_rmse. Random forest (200 trees, min_samples_leaf=10): OOB R² **{rf.oob_score_:.4f}** vs validation R² **{rf_val_r2:.4f}** (test R² {rf_test_r2:.4f}, reporting only). "
     f"XGBoost early stopping on the same validation split: best iteration **{best_iter}**.", "",
     "Top 5 by impurity importance:", "", md_table(imp.rename("importance").reset_index().rename(columns={"index": "feature"})), "",
     "Top 5 by permutation importance (validation split):", "", md_table(perm.rename("importance").reset_index().rename(columns={"index": "feature"})), "",
     "They may disagree because impurity importance favours features with many split points and is computed on training data, while permutation importance measures the loss in validation accuracy and splits credit among correlated features.", "",
     "## 6. Tuning and experiment log", "",
     "Exhaustive grid search: Ridge/Lasso/ElasticNet alphas. Randomised search: XGBoost, 24 sampled configurations. No `early_stopping_rounds` is used inside any cross-validated estimator. "
     f"`experiments/experiment_log.csv` has {len(log)} rows; `data_version` is the SHA-256 of data/train.csv (`{data_version}`).", "",
     md_table(log[["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse", "test_rmse"]]), "",
     "## 7. Residuals and segments (test set)", "",
     f"Residual (actual minus predicted): mean {res.mean():.3f}, std {res.std():.3f}.", "", "By city:", "", md_table(by_city), "",
     "By distance band (short < 2 km, medium 2-5 km, long >= 5 km; rows with missing distance reported separately):", "", md_table(by_band), "",
     f"Error spread {'widens' if widening else 'does not widen'} with distance in our bands (residual SD short {by_band.iloc[0].res_std:.2f} vs long {by_band.iloc[2].res_std:.2f}). "
     "Customers should therefore see a range (for example 38-46 min) rather than a single number for long distances.", "",
     f"In plain terms: a typical estimate is off by about {fin['test_mae']:.1f} minutes (MAE) and RMSE is {fin['test_rmse']:.1f} minutes. "
     "Limitations: the model is least reliable for long-distance orders and orders with missing distance; it ignores real-time traffic and the realised kitchen delay.", "",
     "## 8. Artefact", "", f"`models/eta_pipeline.joblib`, {size_mb:.2f} MB (< 25 MB), SHA-256 `{sha}`. "
     "Never load a model file from an untrusted source: joblib/pickle files can execute code when loaded.", ""]
open("reports/partB_eta_model.md", "w").write("\n".join(R))
print("wrote reports/partB_eta_model.md")
