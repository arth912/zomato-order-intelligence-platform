"""PyTorch MLP challenger for cancellation risk (Stage 3)."""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class CancelMLP(nn.Module):
    """in -> 64 -> BN -> ReLU -> 32 -> BN -> ReLU -> 1 (logit). He init on linear layers."""

    def __init__(self, in_features: int):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(in_features, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        self.act = nn.ReLU()
        for m in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)


def count_params_formula(n_in: int) -> int:
    linear = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
    bn = 2 * 64 + 2 * 32  # scale and shift
    return linear + bn


def train_mlp(Xtr, ytr, Xva, yva, max_epochs: int = 60, patience: int = 8, seed: int = 42):
    """Weighted BCE + Adam, ReduceLROnPlateau, early stopping on validation PR-AUC."""
    torch.manual_seed(seed)
    model = CancelMLP(Xtr.shape[1])
    pos_weight = torch.tensor([(ytr == 0).sum() / max((ytr == 1).sum(), 1)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    ds = TensorDataset(torch.as_tensor(Xtr, dtype=torch.float32), torch.as_tensor(ytr, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(seed))
    best, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(1, max_epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()                  # 1 zero gradients
            logits = model(xb)               # 2 forward
            loss = criterion(logits, yb)       # 3 loss
            loss.backward()                  # 4 backward
            opt.step()                       # 5 optimiser step
            total += loss.item() * len(xb)
        with torch.no_grad():
            val_ap = float(average_precision_score(yva, predict_logits(model, Xva)))
        sched.step(val_ap)
        history.append({"epoch": epoch, "loss": total / len(ds), "val_pr_auc": val_ap, "lr": opt.param_groups[0]["lr"]})
        if val_ap > best + 1e-6:
            best, best_state, bad = val_ap, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, history, best


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    return model(torch.as_tensor(X, dtype=torch.float32)).numpy()
