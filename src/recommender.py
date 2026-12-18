"""Part C Stage 3: rating prediction on the sparse panel (baselines and ALS matrix factorisation)."""
from __future__ import annotations

from math import comb
from typing import Iterable, Protocol

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
# Taste group of each cuisine, as paired in data/generate_data.py (group g likes cuisines 2g and 2g+1).
TASTE_GROUP = {"North Indian": 0, "South Indian": 0, "Chinese": 1, "Biryani": 1, "Pizza": 2, "Desserts": 2}


class Ranker(Protocol):
    def top_n(self, user, seen: pd.DataFrame, n: int = 5) -> list: ...


def sparsity(r: pd.DataFrame) -> float:
    return 1 - len(r) / (r.user_id.nunique() * r.restaurant_id.nunique())


def three_way_split(r: pd.DataFrame, seed: int = SEED):
    """80/20 train/test, then 20% of train as validation. Returns (fit, val, test)."""
    tr, te = train_test_split(r, test_size=0.2, random_state=seed)
    fit, val = train_test_split(tr, test_size=0.2, random_state=seed)
    return fit, val, te


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


class GlobalMean:
    def fit(self, r):
        self.mu_ = float(r.rating.mean()); return self

    def predict(self, d):
        return np.full(len(d), self.mu_)


class BiasBaseline:
    """mu + b_u + b_i with shrinkage lam, fitted by alternating closed-form updates."""

    def __init__(self, lam: float = 5.0, iters: int = 10):
        self.lam, self.iters = lam, iters

    def fit(self, r):
        self.mu_ = float(r.rating.mean()); self.bu_, self.bi_ = pd.Series(dtype=float), pd.Series(dtype=float)
        for _ in range(self.iters):
            res = r.rating - self.mu_ - r.restaurant_id.map(self.bi_).fillna(0)
            g = res.groupby(r.user_id); self.bu_ = g.sum() / (g.count() + self.lam)
            res = r.rating - self.mu_ - r.user_id.map(self.bu_).fillna(0)
            g = res.groupby(r.restaurant_id); self.bi_ = g.sum() / (g.count() + self.lam)
        return self

    def predict(self, d):
        return (self.mu_ + d.user_id.map(self.bu_).fillna(0) + d.restaurant_id.map(self.bi_).fillna(0)).to_numpy()


class Popularity:
    """Ranks restaurants by the number of ratings >= 4 in training (for Hit@N only)."""

    def fit(self, r):
        self.rank_ = r[r.rating >= 4].restaurant_id.value_counts().index.tolist()
        self.all_ = sorted(r.restaurant_id.unique()); return self

    def top_n(self, user, seen: pd.DataFrame, n: int = 5):
        s = set(seen[seen.user_id == user].restaurant_id)
        order = self.rank_ + [i for i in self.all_ if i not in set(self.rank_)]
        return [i for i in order if i not in s][:n]


class ALS:
    """Weighted-lambda ALS on mean-centred ratings: min sum (r - mu - p_u.q_i)^2 + reg (n_u|p_u|^2 + n_i|q_i|^2).
    Unseen users/items have zero factors, so they fall back to the global mean."""

    def __init__(self, factors: int = 4, reg: float = 0.1, iters: int = 15, seed: int = SEED):
        self.factors, self.reg, self.iters, self.seed = factors, reg, iters, seed

    def fit(self, r):
        rng = np.random.default_rng(self.seed); k = self.factors
        self.mu_ = float(r.rating.mean())
        self.users_ = {u: j for j, u in enumerate(sorted(r.user_id.unique()))}
        self.items_ = {i: j for j, i in enumerate(sorted(r.restaurant_id.unique()))}
        u = r.user_id.map(self.users_).to_numpy(); i = r.restaurant_id.map(self.items_).to_numpy()
        y = r.rating.to_numpy(float) - self.mu_
        P = rng.normal(0, 0.1, (len(self.users_), k)); Q = rng.normal(0, 0.1, (len(self.items_), k))
        by_u = pd.Series(np.arange(len(y))).groupby(u).apply(np.asarray)
        by_i = pd.Series(np.arange(len(y))).groupby(i).apply(np.asarray)
        eye = np.eye(k)
        for _ in range(self.iters):
            for a, idx in by_u.items():
                Qa = Q[i[idx]]; P[a] = np.linalg.solve(Qa.T @ Qa + self.reg * len(idx) * eye, Qa.T @ y[idx])
            for b, idx in by_i.items():
                Pb = P[u[idx]]; Q[b] = np.linalg.solve(Pb.T @ Pb + self.reg * len(idx) * eye, Pb.T @ y[idx])
        self.P_, self.Q_ = P, Q
        return self

    def _vec(self, ids, index, M):
        out = np.zeros((len(ids), M.shape[1]))
        pos = np.array([index.get(x, -1) for x in ids])
        out[pos >= 0] = M[pos[pos >= 0]]
        return out

    def predict(self, d):
        pu = self._vec(d.user_id.tolist(), self.users_, self.P_)
        qi = self._vec(d.restaurant_id.tolist(), self.items_, self.Q_)
        return np.clip(self.mu_ + (pu * qi).sum(1), 1, 5)

    def top_n(self, user, seen: pd.DataFrame, n: int = 5):
        cand = [i for i in self.items_ if i not in set(seen[seen.user_id == user].restaurant_id)]
        scores = self.predict(pd.DataFrame({"user_id": user, "restaurant_id": cand}))
        return [cand[j] for j in np.argsort(-scores, kind="stable")[:n]]


def hit_per_user(model: Ranker, train: pd.DataFrame, test: pd.DataFrame, n: int = 5) -> np.ndarray:
    """1/0 per test user (with a test rating >= 4 and seen in train): does a liked test item appear in the top-n?"""
    liked = test[test.rating >= 4].groupby("user_id").restaurant_id.apply(set)
    liked = liked[liked.index.isin(train.user_id.unique())]
    return np.array([bool(set(model.top_n(u, train, n)) & items) for u, items in liked.items()], dtype=float)


def hit_at_n(model: Ranker, train: pd.DataFrame, test: pd.DataFrame, n: int = 5) -> float:
    """Share of test users (with a test rating >= 4) for whom a liked test item appears in the model's top-n."""
    hits = hit_per_user(model, train, test, n)
    return float(np.mean(hits)) if len(hits) else 0.0


def random_hit_at_n(train: pd.DataFrame, test: pd.DataFrame, n: int = 5, all_items: Iterable | None = None) -> float:
    """Expected Hit@n of a uniformly random top-n over each user's unseen items (spec C v2, REQ-C-14).
    Same users as `hit_at_n`; P(hit) = 1 - C(U - L, n) / C(U, n), U unseen items, L liked test items."""
    items = set(all_items if all_items is not None else train.restaurant_id.unique())
    liked = test[test.rating >= 4].groupby("user_id").restaurant_id.apply(set)
    liked = liked[liked.index.isin(train.user_id.unique())]
    seen = train.groupby("user_id").restaurant_id.apply(set)
    probs = []
    for u, good in liked.items():
        unseen = items - seen.get(u, set())
        n_u, l_u = len(unseen), len(good & unseen)
        k = min(n, n_u)
        probs.append(0.0 if n_u == 0 else 1 - comb(n_u - l_u, k) / comb(n_u, k))
    return float(np.mean(probs)) if probs else 0.0


def liked_rate_by(r: pd.DataFrame, key: pd.Series) -> pd.Series:
    """Share of ratings >= 4 within each value of `key` (aligned with `r`), e.g. per cuisine."""
    return (r.rating >= 4).groupby(np.asarray(key)).mean()


def liked_test_share(train: pd.DataFrame, test: pd.DataFrame, items: Iterable | None = None) -> float:
    """Share of the ratings >= 4 (on `items`, or all items) that fell into test rather than train.
    Explains the popularity baseline: ranking by train counts of liked ratings favours restaurants whose
    liked ratings landed mostly in train, leaving few of them to be hit in test (spec C v2, REQ-C-14)."""
    tr, te = train[train.rating >= 4], test[test.rating >= 4]
    if items is not None:
        keep = set(items)
        tr, te = tr[tr.restaurant_id.isin(keep)], te[te.restaurant_id.isin(keep)]
    total = len(tr) + len(te)
    return len(te) / total if total else 0.0
