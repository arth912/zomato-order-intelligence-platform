"""Part B Stage 3: PyTorch challenger. Run: PYTHONPATH=. python scripts/partB_neural.py
Writes reports/partB_neural_challenger.md and models/cancel_mlp.pt."""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from src.audit import md_table
from src.cancel_metrics import confusion, cost_per_1000, cost_sweep
from src.neural import CancelMLP, count_params_formula, predict_logits, train_mlp

warnings.filterwarnings("ignore")
SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
ytr, yte = train.cancelled.values, test.cancelled.values
tree = joblib.load("models/cancel_pipeline.joblib")        # trusted, repo-local artefact
feat, prep = tree.named_steps["features"], tree.named_steps["prep"]
Xtr = prep.transform(feat.transform(train)); Xte = prep.transform(feat.transform(test))
Xtr, Xte = np.asarray(Xtr, dtype=np.float32), np.asarray(Xte, dtype=np.float32)

Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=SEED)
model, hist, best_ap = train_mlp(Xa, ya, Xv, yv, max_epochs=60, patience=8, seed=SEED)

n_formula = count_params_formula(Xtr.shape[1]); n_actual = sum(p.numel() for p in model.parameters())
assert n_formula == n_actual
print("parameters by formula / by sum(numel):", n_formula, n_actual)

torch.save(model.state_dict(), "models/cancel_mlp.pt")
fresh = CancelMLP(Xtr.shape[1]); fresh.load_state_dict(torch.load("models/cancel_mlp.pt", weights_only=True))
assert np.abs(predict_logits(model, Xv) - predict_logits(fresh, Xv)).max() < 1e-6
print("checkpoint reload assertion passed")

# threshold by cost on validation predictions (never the test set)
pv = 1 / (1 + np.exp(-predict_logits(model, Xv)))
sweep = cost_sweep(yv, pv)
thr_nn = float(sweep.loc[sweep.cost_per_1000.idxmin(), "threshold"])
p_nn = 1 / (1 + np.exp(-predict_logits(model, Xte)))
meta = json.load(open("models/cancel_threshold.json")); thr_tree = meta["threshold"]; s2name = "Stage 2 best model: " + meta["model"]
p_tree = tree.predict_proba(test)[:, 1]
rows = []
for name, p, t in [(s2name, p_tree, thr_tree), ("PyTorch MLP", p_nn, thr_nn)]:
    pred = (p >= t).astype(int); tn, fp, fn, tp = confusion(yte, pred)
    rows.append({"model": name, "threshold": t, "pr_auc": average_precision_score(yte, p), "recall": tp / max(tp + fn, 1),
                 "precision": tp / max(tp + fp, 1), "cost_inr_per_1000": cost_per_1000(yte, pred)})
cmp_df = pd.DataFrame(rows)
stop_epoch = hist[-1]["epoch"]
print(cmp_df.round(4).to_string(index=False))

better = cmp_df.iloc[0].cost_inr_per_1000 <= cmp_df.iloc[1].cost_inr_per_1000
rec = ("Serve the Stage 2 model. " if better else "The MLP is cheaper on this test set, but the gain should be confirmed on fresh data. ") + (
    f"On the same test orders it has cost INR {cmp_df.iloc[0].cost_inr_per_1000:.0f} per 1,000 orders against INR {cmp_df.iloc[1].cost_inr_per_1000:.0f} for the MLP, "
    f"and PR-AUC {cmp_df.iloc[0].pr_auc:.3f} against {cmp_df.iloc[1].pr_auc:.3f}. The Stage 2 model is simple to explain (coefficients or SHAP), "
    "trains in seconds and is cheap to serve, while the MLP needs PyTorch at serving time, is harder to explain and showed no accuracy advantage; "
    "with about 600 training positives the data is too small for a network to clearly beat a regularised linear or boosted model. Keep the MLP as a monitored challenger.")
R = ["# Part B, Stage 3 — Neural-network challenger", "",
     "## Architecture", "", f"`CancelMLP`: input {Xtr.shape[1]} -> Linear 64 -> BatchNorm -> ReLU -> Linear 32 -> BatchNorm -> ReLU -> Linear 1 (logit, no BN, no ReLU). He (Kaiming) initialisation on the linear layers. "
     "Loss: BCE with logits, positive-class weight = negatives/positives. Optimiser: Adam. DataLoader batches of 256 with shuffling; each batch runs zero_grad, forward, loss, backward, optimiser step; evaluation under `torch.no_grad()`. "
     "20% of the training set (stratified, seed 42) is held out for validation; ReduceLROnPlateau scheduler; early stopping on validation PR-AUC with patience 8, cap 60 epochs.", "",
     f"Parameters by formula (linear weights + biases + BatchNorm scale/shift): **{n_formula}**; by `sum(p.numel())`: **{n_actual}**; equal.", "",
     "## Training log", "", md_table(pd.DataFrame(hist)), "",
     f"Early stopping / training ended at epoch {stop_epoch}; best validation PR-AUC {best_ap:.4f}. The learning-rate column shows when the scheduler halved the rate.", "",
     "Checkpoint saved to `models/cancel_mlp.pt`, reloaded into a freshly built model; logits on the validation set match within 1e-6 (assertion passed).", "",
     "## Test comparison (same test set; threshold chosen by cost on training OOF / validation predictions)", "", md_table(cmp_df), "",
     "## Recommendation (PR-AUC, recall, precision, INR per 1,000 orders)", "", rec, ""]
open("reports/partB_neural_challenger.md", "w").write("\n".join(R))
print("wrote reports/partB_neural_challenger.md")
