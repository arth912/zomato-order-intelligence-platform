"""Part C v2 tests (spec C v2). REQ-C-12 REQ-C-13 REQ-C-14"""
import re
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tests.conftest import require

pytestmark = pytest.mark.part_c
ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/partC_customer_intelligence.md"


def _report():
    assert REPORT.exists(), "run scripts/partC_intelligence.py"
    return REPORT.read_text()


# ---------- REQ-C-12: segment x city ----------
def test_segment_city_table_counts_and_shares():  # REQ-C-12
    seg = require("src.segmentation")
    cust = pd.DataFrame({"city": ["Pune", "Pune", "Delhi", "Delhi", "Delhi", "Mumbai"]})
    labels = np.array([0, 1, 0, 0, 1, 1])
    t = seg.segment_city_table(cust, labels)
    assert {"segment", "city", "customers", "share_of_segment"} <= set(t.columns)
    assert t.customers.sum() == len(cust)
    assert np.allclose(t.groupby("segment").share_of_segment.sum(), 1.0)
    row = t[(t.segment == 0) & (t.city == "Delhi")].iloc[0]
    assert row.customers == 2 and abs(row.share_of_segment - 2 / 3) < 1e-12


def test_report_has_segment_city_table():  # REQ-C-12
    t = _report()
    assert "Segment × city" in t
    assert "city is not a clustering feature" in t


# ---------- REQ-C-13: uncertainty ----------
def test_clopper_pearson_known_values():  # REQ-C-13
    unc = require("src.uncertainty")
    lo, hi = unc.clopper_pearson(26, 26)
    assert hi == 1.0 and abs(lo - 0.025 ** (1 / 26)) < 1e-9          # exact lower bound when k == n
    lo, hi = unc.clopper_pearson(0, 10)
    assert lo == 0.0 and abs(hi - (1 - 0.025 ** (1 / 10))) < 1e-9
    lo, hi = unc.clopper_pearson(5, 10)
    assert abs(lo - 0.187086) < 1e-5 and abs(hi - 0.812914) < 1e-5     # textbook values
    assert unc.clopper_pearson(0, 0) == (0.0, 1.0)


def test_bootstrap_ci_contains_estimate_and_is_seeded():  # REQ-C-13
    unc = require("src.uncertainty")
    x = np.random.default_rng(0).normal(3.0, 1.0, 400)
    stat = lambda idx: float(np.mean(x[idx]))  # noqa: E731
    lo, hi = unc.bootstrap_ci(stat, len(x), n_boot=500, seed=42)
    assert lo < x.mean() < hi and hi - lo < 0.5
    assert (lo, hi) == unc.bootstrap_ci(stat, len(x), n_boot=500, seed=42)
    assert (lo, hi) != unc.bootstrap_ci(stat, len(x), n_boot=500, seed=7)


def test_hit_per_user_matches_hit_at_n():  # REQ-C-13
    rec = require("src.recommender")
    tr = pd.DataFrame({"user_id": [1, 1, 2, 2, 3], "restaurant_id": [10, 11, 10, 12, 11], "rating": [5, 4, 5, 2, 4]})
    te = pd.DataFrame({"user_id": [1, 2, 3, 9], "restaurant_id": [12, 11, 10, 10], "rating": [5, 4, 2, 5]})
    pop = rec.Popularity().fit(tr)
    per_user = rec.hit_per_user(pop, tr, te, 1)
    assert len(per_user) == 2                       # user 3 has no liked test item, user 9 is unseen in train
    assert float(np.mean(per_user)) == rec.hit_at_n(pop, tr, te, 1)


def test_report_has_intervals():  # REQ-C-13
    t = _report()
    assert "Clopper–Pearson" in t and "95% CI" in t
    assert len(re.findall(r"\[[0-9.]+, [0-9.]+\]", t)) >= 7     # precision, recall, 3 RMSE, 2 Hit@5


# ---------- REQ-C-14: random reference and factors=2 ----------
def test_random_hit_is_analytic_expectation():  # REQ-C-14
    rec = require("src.recommender")
    tr = pd.DataFrame({"user_id": [1, 2], "restaurant_id": [10, 10], "rating": [3, 3]})
    te = pd.DataFrame({"user_id": [1, 2, 2], "restaurant_id": [11, 11, 12], "rating": [5, 4, 5]})
    items = [10, 11, 12, 13, 14]                    # each user has 4 unseen items
    got = rec.random_hit_at_n(tr, te, n=2, all_items=items)
    u1 = 1 - comb(3, 2) / comb(4, 2)                # 1 liked of 4 unseen
    u2 = 1 - comb(2, 2) / comb(4, 2)                # 2 liked of 4 unseen
    assert abs(got - (u1 + u2) / 2) < 1e-12


def test_report_has_random_reference_and_factor_explanation():  # REQ-C-14
    t = _report()
    assert "random ranking" in t
    assert "Why factors=2" in t


def test_headline_numbers_unchanged():  # REQ-C-12 REQ-C-13 REQ-C-14 (v2 keeps v1 results)
    t = _report()
    assert "Chosen **K = 3**" in t
    assert re.search(r"anomaly F1 \(test\): 1\.0000", t)
    assert re.search(r"recommender RMSE \(ALS, test\): 0\.7102", t)
