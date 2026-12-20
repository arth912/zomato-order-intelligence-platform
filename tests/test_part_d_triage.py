"""Part D Stage 1 tests: ticket triage. REQ-D-1 REQ-D-2 REQ-D-3"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.conftest import require

pytestmark = pytest.mark.part_d
ROOT = Path(__file__).resolve().parents[1]


def _tickets():
    return pd.read_csv(ROOT / "data/tickets.csv")


def test_base_template_strips_tail():  # REQ-D-1
    t = require("src.triage")
    assert t.base_template("received a different dish urgent") == "received a different dish"
    assert t.base_template("received a different dish") == "received a different dish"
    assert t.base_template("money was deducted but order failed this is the third time") == \
        "money was deducted but order failed"


def test_template_split_is_grouped_and_deterministic():  # REQ-D-1
    t = require("src.triage")
    df = _tickets()
    tr, te = t.template_split(df, n_per_category=2, seed=42)
    tr2, te2 = t.template_split(df, n_per_category=2, seed=42)
    assert te.ticket_id.tolist() == te2.ticket_id.tolist()
    btr, bte = set(tr.text.map(t.base_template)), set(te.text.map(t.base_template))
    assert not (btr & bte)
    assert len(bte) == 12 and len(btr) == 18
    assert te.assign(b=te.text.map(t.base_template)).groupby("category").b.nunique().eq(2).all()
    assert len(tr) + len(te) == len(df)


def test_prompts_exist_with_placeholders():  # REQ-D-2
    p = require("src.prompts")
    z = p.load("triage_zero_shot").template
    f = p.load("triage_few_shot").template
    assert "$ticket" in z and "$examples" not in z
    assert "$ticket" in f and "$examples" in f
    for c in ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]:
        assert c in z and c in f


def test_prompt_loader_rejects_unknown_names():  # REQ-D-2
    p = require("src.prompts")
    with pytest.raises(ValueError):
        p.load("../PROJECT_RULES")


def test_few_shot_examples_only_from_training_templates():  # REQ-D-1 REQ-D-2
    t = require("src.triage")
    tr, te = t.template_split(_tickets(), n_per_category=2, seed=42)
    ex = t.pick_examples(tr, n_per_category=2, seed=42)
    assert len(ex) == 12 and ex.category.value_counts().eq(2).all()
    held = set(te.text.map(t.base_template))
    assert not (set(ex.text.map(t.base_template)) & held)


def test_zero_shot_prompt_has_no_ticket_examples():  # REQ-D-2
    t = require("src.triage")
    p = require("src.prompts")
    z = p.load("triage_zero_shot").template
    for b in set(_tickets().text.map(t.base_template)):
        assert b not in z


def test_baseline_fits_on_given_rows_only():  # REQ-D-2
    t = require("src.triage")
    tr = pd.DataFrame({"text": ["late food", "late order", "refund money", "money back"],
                       "category": ["delivery_delay", "delivery_delay", "refund", "refund"]})
    m = t.fit_baseline(tr)
    assert set(m.classes_) == {"delivery_delay", "refund"}
    assert list(m.predict(["very late"])) == ["delivery_delay"]


def test_parse_label():  # REQ-D-3
    t = require("src.triage")
    assert t.parse_label("Category: refund") == "refund"
    assert t.parse_label("category:  Food_Quality\n") == "food_quality"
    assert t.parse_label("I think it is about money") == "unknown"
    assert t.parse_label("Category: pizza") == "unknown"


def test_stub_zero_and_few_shot_return_valid_labels():  # REQ-D-2 REQ-D-3
    t = require("src.triage")
    llm = require("src.llm").StubLLM()
    tr, _ = t.template_split(_tickets(), n_per_category=2, seed=42)
    ex = t.pick_examples(tr, n_per_category=2, seed=42)
    texts = ["my order is very late", "please refund the amount"]
    z = t.zero_shot(texts, llm)
    f = t.few_shot(texts, llm, ex)
    assert z == ["delivery_delay", "refund"]
    assert all(x in t.CATEGORIES + ["unknown"] for x in f)


def test_evaluate_hand_accuracy_and_confusion():  # REQ-D-3
    t = require("src.triage")
    from sklearn.metrics import accuracy_score, f1_score
    y = ["refund", "refund", "account", "wrong_item", "account", "food_quality"]
    p = ["refund", "account", "account", "unknown", "account", "food_quality"]
    r = t.evaluate(y, p)
    assert r["accuracy"] == pytest.approx(accuracy_score(y, p))
    assert r["accuracy"] == pytest.approx(4 / 6)
    assert r["macro_f1"] == pytest.approx(f1_score(y, p, labels=t.CATEGORIES, average="macro", zero_division=0))
    cm = np.asarray(r["confusion"])
    assert cm.shape == (6, 6) and cm.sum() == 5  # the 'unknown' prediction is outside the 6x6 grid
