"""Part B Stage 2: cancellation-risk classifier. Run: PYTHONPATH=. python scripts/partB_cancel.py
Writes reports/partB_cancel_risk.md, models/cancel_pipeline.joblib, models/cancel_threshold.json."""
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as IPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.audit import md_table
from src.cancel_metrics import confusion, cost_per_1000, cost_sweep, gini_impurity, hand_metrics
from src.features import build_features, freq_counts_from, make_preprocessor

warnings.filterwarnings("ignore")
SEED = 42
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
ytr, yte = train.cancelled.values, test.cancelled.values
fc = freq_counts_from(train)
pos_rate = yte.mean()
counts = pd.DataFrame({"set": ["train", "test"], "n": [len(ytr), len(yte)], "cancelled": [ytr.sum(), yte.sum()],
                       "rate": [ytr.mean(), yte.mean()]})
dummy_acc = 1 - yte.mean()
print(f"positives train/test: {ytr.sum()}/{yte.sum()} | never-cancelled accuracy {dummy_acc:.4f} | no-skill PR-AUC {pos_rate:.4f}")


def ft():
    return FunctionTransformer(build_features, kw_args={"freq_counts": fc})


def pipe(model, linear=False, smote=False):
    steps = [("features", ft()), ("prep", make_preprocessor(linear))]
    if smote:
        steps.append(("smote", SMOTE(random_state=SEED)))
    return IPipeline(steps + [("model", model)])


# ---- leakage demonstration (reporting figure only)
base_pre = IPipeline([("features", ft()), ("prep", make_preprocessor(True))])
Xb_tr, Xb_te = base_pre.fit_transform(train), base_pre.transform(test)
leak_cols = ["refund_issued", "delivery_time_min"]
lm, ls = train[leak_cols].mean(), train[leak_cols].std()
leak_lr = LogisticRegression(max_iter=2000).fit(np.hstack([Xb_tr, (train[leak_cols] - lm) / ls]), ytr)
leak_auc = roc_auc_score(yte, leak_lr.predict_proba(np.hstack([Xb_te, (test[leak_cols] - lm) / ls]))[:, 1])
print("leakage demo ROC-AUC (test):", round(leak_auc, 4))

# ---- logistic regression, default vs class weights at 0.5
lr = pipe(LogisticRegression(max_iter=2000), linear=True).fit(train, ytr)
lr_w = pipe(LogisticRegression(max_iter=2000, class_weight="balanced"), linear=True).fit(train, ytr)
p_lr, p_w = lr.predict_proba(test)[:, 1], lr_w.predict_proba(test)[:, 1]
pred_lr, pred_w = (p_lr >= 0.5).astype(int), (p_w >= 0.5).astype(int)


def metric_row(name, y, pred):
    tn, fp, fn, tp = confusion(y, pred)
    return {"model": name, "tn": tn, "fp": fp, "fn": fn, "tp": tp, "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred, zero_division=0)}


m_default, m_weighted = metric_row("LR default", yte, pred_lr), metric_row("LR class_weight", yte, pred_w)
for y_, p_ in [(yte, pred_lr), (yte, pred_w)]:  # hand-computed equals library
    hm = hand_metrics(y_, p_)
    assert abs(hm["precision"] - precision_score(y_, p_, zero_division=0)) < 1e-12
    assert abs(hm["recall"] - recall_score(y_, p_)) < 1e-12 and abs(hm["f1"] - f1_score(y_, p_, zero_division=0)) < 1e-12
five = pd.DataFrame({"order_id": test.order_id.head(5), "pred_class@0.5": pred_lr[:5], "pred_proba": p_lr[:5].round(4), "actual": yte[:5]})
print("hand-computed precision/recall/F1 equal library values: OK")

# ---- five approaches, same stratified folds, resampling only inside the training folds
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
spw = (ytr == 0).sum() / (ytr == 1).sum()
cands = {
    "a) LR default": lambda: pipe(LogisticRegression(max_iter=2000), linear=True),
    "b) LR class weights": lambda: pipe(LogisticRegression(max_iter=2000, class_weight="balanced"), linear=True),
    "c) LR + SMOTE (imblearn, train folds only)": lambda: pipe(LogisticRegression(max_iter=2000), linear=True, smote=True),
    "d) Random forest class weights": lambda: pipe(RandomForestClassifier(n_estimators=200, min_samples_leaf=20, class_weight="balanced", n_jobs=-1, random_state=SEED)),
    "e) XGBoost scale_pos_weight": lambda: pipe(XGBClassifier(scale_pos_weight=spw, n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                                              random_state=SEED, n_jobs=4, eval_metric="logloss")),
}
scoring = {"precision": "precision", "recall": "recall", "f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"}
rows = []
for name, f in cands.items():
    cv = cross_validate(f(), train, ytr, cv=skf, scoring=scoring, n_jobs=1)
    rows.append({"approach": name, **{k: cv[f"test_{k}"].mean() for k in scoring}, "pr_auc_sd": cv["test_pr_auc"].std()})
cvt = pd.DataFrame(rows)
best_name = cvt.loc[cvt.pr_auc.idxmax(), "approach"]
srt = cvt.sort_values("pr_auc", ascending=False)
gap = srt.pr_auc.iloc[0] - srt.pr_auc.iloc[1]
neartie = gap < srt.pr_auc_sd.iloc[0]
print("best by CV PR-AUC:", best_name, "| near-tie:", neartie)

# ---- decision tree and pruning
tree_prep = IPipeline([("features", ft()), ("prep", make_preprocessor(False))]).fit(train)
Xtr_t, Xte_t = tree_prep.transform(train), tree_prep.transform(test)
fnames = list(tree_prep.named_steps["prep"].get_feature_names_out())
dt_full = DecisionTreeClassifier(criterion="gini", random_state=SEED).fit(Xtr_t, ytr)
dt_pr = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=50, random_state=SEED).fit(Xtr_t, ytr)
ap = lambda m, X, y: average_precision_score(y, m.predict_proba(X)[:, 1])
root_hand = gini_impurity(ytr)
assert abs(root_hand - dt_full.tree_.impurity[0]) < 1e-9
print("root Gini by hand equals library:", round(root_hand, 6))
rules = export_text(dt_pr, feature_names=fnames, max_depth=4)

# ---- final model = best CV approach; threshold from training OOF probabilities
best = cands[best_name]()
oof = cross_val_predict(best, train, ytr, cv=skf, method="predict_proba")[:, 1]
sweep = cost_sweep(ytr, oof)
thr = float(sweep.loc[sweep.cost_per_1000.idxmin(), "threshold"])
final = cands[best_name]().fit(train, ytr)
p_te = final.predict_proba(test)[:, 1]
at_thr, at_05 = (p_te >= thr).astype(int), (p_te >= 0.5).astype(int)
t_rows = []
for nm, pr in [(f"chosen {thr:.2f}", at_thr), ("0.50", at_05)]:
    r = metric_row(nm, yte, pr); r["cost_per_1000_inr"] = cost_per_1000(yte, pr); t_rows.append(r)
test_pr_auc = average_precision_score(yte, p_te)
json.dump({"threshold": thr, "fn_cost": 120, "fp_cost": 15, "model": best_name, "chosen_on": "training out-of-fold probabilities"},
          open("models/cancel_threshold.json", "w"), indent=1)
joblib.dump(final, "models/cancel_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/cancel_pipeline.joblib") / 1e6
assert size_mb < 25
print(f"threshold {thr:.2f} | test PR-AUC {test_pr_auc:.4f} | cost/1000 chosen {t_rows[0]['cost_per_1000_inr']:.0f} vs 0.5 {t_rows[1]['cost_per_1000_inr']:.0f} | model {size_mb:.2f} MB")

# ---- SHAP on the tree model (XGBoost)
xgb_pipe = final if "XGBoost" in best_name else cands["e) XGBoost scale_pos_weight"]().fit(train, ytr)
xgb = xgb_pipe.named_steps["model"]
Xs = xgb_pipe[:-1].transform(test) if hasattr(xgb_pipe, "steps") else Xte_t
Xs = xgb_pipe.named_steps["prep"].transform(xgb_pipe.named_steps["features"].transform(test))
xnames = list(xgb_pipe.named_steps["prep"].get_feature_names_out())
expl = shap.TreeExplainer(xgb)
sv = expl.shap_values(Xs)
base = float(np.ravel(expl.expected_value)[0])
margin = xgb.predict(Xs, output_margin=True)
glob = pd.Series(np.abs(sv).mean(0), index=xnames).sort_values(ascending=False).head(5)
proba_x = xgb.predict_proba(Xs)[:, 1]
picks = {"highest risk": int(proba_x.argmax()), "near median": int(np.argsort(proba_x)[len(proba_x) // 2]), "lowest risk": int(proba_x.argmin())}
shap_rows, sentences = [], []
for lab, i in picks.items():
    assert abs(base + sv[i].sum() - margin[i]) < 1e-4, "SHAP additivity failed"
    top = pd.Series(sv[i], index=xnames).reindex(pd.Series(sv[i], index=xnames).abs().sort_values(ascending=False).index).head(3)
    desc = "; ".join(f"{n} ({v:+.3f})" for n, v in top.items())
    shap_rows.append({"order": lab, "base_value": base, "sum_shap": float(sv[i].sum()), "raw_margin": float(margin[i]), "top3": desc})
    direction = "raises" if sv[i].sum() > 0 else "lowers"
    sentences.append(f"- **{lab}** (risk {proba_x[i]:.3f}): the order's features overall {direction} cancellation risk versus a typical order; the biggest drivers are {desc}.")
print("SHAP additivity assertion passed for 3 orders")

# ---- report
leak_tbl = pd.DataFrame([["refund_issued", "recorded after the order outcome; leaks cancelled"],
                         ["delivery_time_min", "known only after delivery (and it is the Stage 1 target); unavailable at order time"],
                         ["prep_time_min", "EXCLUDED: realised kitchen time is unknown when the order is placed"],
                         ["rider_load", "KEPT: known from the dispatch system at order time"],
                         ["order_id, cancelled", "identifier and target"]], columns=["column", "decision and reason"])
R = ["# Part B, Stage 2 — Cancellation-risk classifier", "",
     "## 1. Framing and imbalance", "", "Positive class = `cancelled == 1` (about one order in fifteen). Costs: false negative INR 120, false positive INR 15.", "",
     md_table(counts), "",
     f"A dummy classifier that always predicts 'never cancelled' scores accuracy **{dummy_acc:.4f}** on the test set; the no-skill precision-recall AUC equals the positive rate, **{pos_rate:.4f}**. "
     "Accuracy rewards ignoring the rare class and ROC-AUC is dominated by the huge number of easy negatives, so both look good for a useless model; the PR-AUC focuses on how well the few positives are ranked and found.", "",
     "## 2. Leakage audit", "",
     f"A plain logistic regression given `refund_issued` and `delivery_time_min` as extra features reaches test ROC-AUC **{leak_auc:.4f}** (reporting figure) — far above any honest model, because refund_issued is 1 for every cancelled order and delivery time is only known after the fact. "
     "Both are removed and the leak-free feature set is used from here on.", "", md_table(leak_tbl), "",
     "## 3. Logistic regression at threshold 0.5", "", md_table(pd.DataFrame([m_default, m_weighted])), "",
     "Class predictions versus probabilities for five test orders (default model):", "", md_table(five), "",
     "Hand-computed precision, recall and F1 from the confusion-matrix cells equal the library values (asserted for both models).", "",
     "## 4. Five approaches (stratified 5-fold, shuffle, random_state=42, same folds)", "",
     "Pipelines are `imblearn.pipeline.Pipeline`; in (c) SMOTE sits as a step after preprocessing, so it only ever resamples the training part of each fold and never the validation fold or the test set. "
     f"(e) uses scale_pos_weight = {spw:.2f} (negatives / positives).", "", md_table(cvt), "",
     f"Best by mean cross-validated PR-AUC: **{best_name}**. " + (f"The top two means differ by {gap:.4f}, less than one fold standard deviation ({srt.pr_auc_sd.iloc[0]:.4f}): this is a near-tie, and the stated criterion still picks the best mean." if neartie else
                                                                  f"The lead over the runner-up is {gap:.4f}, larger than one fold standard deviation ({srt.pr_auc_sd.iloc[0]:.4f})."), "",
     "## 5. Decision tree and pruning", "",
     md_table(pd.DataFrame([{"tree": "unpruned (no depth limit)", "train_pr_auc": ap(dt_full, Xtr_t, ytr), "test_pr_auc": ap(dt_full, Xte_t, yte)},
                            {"tree": "pruned (max_depth=4, min_samples_leaf=50)", "train_pr_auc": ap(dt_pr, Xtr_t, ytr), "test_pr_auc": ap(dt_pr, Xte_t, yte)}])), "",
     "Pruning removes the memorised noise: the train-test gap shrinks sharply because the unpruned tree scores almost perfectly on training data but generalises poorly.", "",
     f"Root Gini by hand = 1 - sum(p_k^2) = {root_hand:.6f}; library root impurity = {dt_full.tree_.impurity[0]:.6f}; assertion (tolerance 1e-9) passed.", "",
     "Pruned tree rules:", "", "```", rules, "```", "",
     "## 6. Threshold by business cost", "",
     f"Sweep 0.05..0.95 step 0.01 on training out-of-fold probabilities of the chosen model; expected cost = (120 x FN + 15 x FP) / n x 1000. Lowest cost at threshold **{thr:.2f}** (saved to models/cancel_threshold.json).", "",
     md_table(sweep.iloc[::10]), "", "Test-set results (threshold fixed beforehand):", "", md_table(pd.DataFrame(t_rows)), "",
     f"Test PR-AUC of the chosen model: {test_pr_auc:.4f}.", "",
     "## 7. SHAP explanations (XGBoost)", "", "Global importance (mean |SHAP|, top 5):", "", md_table(glob.rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"})), "",
     "Additivity: base value + sum of SHAP values equals the model's raw margin (log-odds, `predict(X, output_margin=True)`) to within 1e-4 for all three orders — assertion passed.", "",
     md_table(pd.DataFrame(shap_rows)), "", *sentences, "",
     "## 8. Artefacts", "", f"`models/cancel_pipeline.joblib` ({size_mb:.2f} MB) starts with `build_features`; `models/cancel_threshold.json` stores the threshold.", ""]
open("reports/partB_cancel_risk.md", "w").write("\n".join(R))
print("wrote reports/partB_cancel_risk.md")
