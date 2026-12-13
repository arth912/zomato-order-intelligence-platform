"""Ticket triage: template-grouped split, zero-/few-shot prompting, TF-IDF baseline (spec D v1, REQ-D-1..3)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

from src import prompts
from src.llm import LLMClient

CATEGORIES = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
# Tail phrases the generator appends to a base complaint (data/generate_data.py).
TAILS = (" please help", " this is the third time", " urgent", " order placed yesterday", " very disappointed")
_LABEL = re.compile(r"category\s*:\s*([a-z_]+)", re.I)


def base_template(text: str) -> str:
    """Strip the generator's tail phrase so that rows of one complaint template share a key."""
    for tail in TAILS:
        if text.endswith(tail):
            return text[: -len(tail)]
    return text


def template_split(df: pd.DataFrame, n_per_category: int = 2, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out `n_per_category` whole templates per category; no template is on both sides."""
    rng = np.random.default_rng(seed)
    base = df["text"].map(base_template)
    held: set[str] = set()
    for cat in CATEGORIES:
        options = sorted(base[df["category"] == cat].unique())
        held |= set(rng.choice(options, size=n_per_category, replace=False))
    mask = base.isin(held)
    return df[~mask].copy(), df[mask].copy()


def pick_examples(train: pd.DataFrame, n_per_category: int = 2, seed: int = 42) -> pd.DataFrame:
    """Few-shot examples from training rows only, one template each where possible."""
    rows = []
    for i, cat in enumerate(CATEGORIES):
        sub = train[train["category"] == cat].assign(_b=lambda d: d["text"].map(base_template))
        sub = sub.drop_duplicates("_b").sort_values("_b")
        rows.append(sub.sample(n=n_per_category, random_state=seed + i))
    return pd.concat(rows)[["text", "category"]].reset_index(drop=True)


def parse_label(output: str) -> str:
    m = _LABEL.search(output)
    label = m.group(1).lower() if m else ""
    return label if label in CATEGORIES else "unknown"


def zero_shot(texts: list[str], llm: LLMClient) -> list[str]:
    return [parse_label(llm.complete(prompts.fill("triage_zero_shot", ticket=t), task="triage")) for t in texts]


def few_shot(texts: list[str], llm: LLMClient, examples: pd.DataFrame) -> list[str]:
    ex = "\n".join(f"Example: {r.text} => {r.category}" for r in examples.itertuples())
    return [parse_label(llm.complete(prompts.fill("triage_few_shot", ticket=t, examples=ex), task="triage"))
            for t in texts]


def fit_baseline(train: pd.DataFrame, seed: int = 42) -> Pipeline:
    """TF-IDF (word 1-2 grams) + multinomial logistic regression, fitted on the given rows only."""
    pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                     ("clf", LogisticRegression(max_iter=2000, random_state=seed))])
    pipe.fit(train["text"], train["category"])
    return pipe


def evaluate(y_true: list[str], y_pred: list[str]) -> dict:
    """Hand-computed accuracy and macro-F1 over the six labels; 'unknown' always counts as wrong."""
    y, p = list(y_true), list(y_pred)
    acc = sum(a == b for a, b in zip(y, p)) / len(y)
    f1s = []
    for c in CATEGORIES:
        tp = sum(a == c and b == c for a, b in zip(y, p))
        fp = sum(a != c and b == c for a, b in zip(y, p))
        fn = sum(a == c and b != c for a, b in zip(y, p))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    cm = confusion_matrix(y, p, labels=CATEGORIES)
    return {"accuracy": acc, "macro_f1": float(np.mean(f1s)), "confusion": cm.tolist(),
            "unknown": sum(b == "unknown" for b in p)}
