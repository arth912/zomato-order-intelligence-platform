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


def _table(t: str, heading: str) -> pd.DataFrame:
    """First markdown table after the line that starts with `heading`, as strings."""
    lines = t.splitlines()
    start = next(j for j, ln in enumerate(lines) if ln.startswith(heading))
    rows = []
    for ln in lines[start + 1:]:
        if ln.startswith("|"):
            rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
        elif rows:
            break
    return pd.DataFrame(rows[2:], columns=rows[0])


def _ci(cell: str) -> tuple[float, float]:
    lo, hi = re.fullmatch(r"\[([0-9.]+), ([0-9.]+)\]", cell).groups()
    return float(lo), float(hi)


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


def test_segment_city_chi2_p_value():  # REQ-C-12
    seg = require("src.segmentation")
    cities = np.array(["A", "B"] * 200)
    p_indep = seg.segment_city_chi2(pd.DataFrame({"city": cities}), np.array([0, 0, 1, 1] * 100))
    p_dep = seg.segment_city_chi2(pd.DataFrame({"city": cities}), (cities == "A").astype(int))
    assert p_indep > 0.9 and p_dep < 1e-6


def test_report_has_segment_city_table():  # REQ-C-12
    t = _report()
    assert "Segment × city" in t
    assert "city is not a clustering feature" in t
    tab = _table(t, "### Segment × city")
    cities = set(pd.read_csv(ROOT / "data/customers.csv").city)
    assert cities <= set(tab.columns)
    sizes = _table(t, "### Segment profiles").set_index("segment")["size"].astype(int)
    for _, row in tab.iterrows():
        total = sum(int(row[c].split(" ")[0].replace(",", "")) for c in cities)
        assert total == sizes[row.segment]
    m = re.search(r"chi-square p=([0-9.]+)", t)
    assert m and 0.0 <= float(m.group(1)) <= 1.0
    if float(m.group(1)) >= 0.05:
        assert "Segment mix does not differ by city" in t


def test_segment_city_table_uses_saved_pipeline():  # REQ-C-12
    src = (ROOT / "scripts/partC_intelligence.py").read_text()
    assert "segment_city_table(cust, reloaded.predict(cust[SEG_FEATURES]))" in src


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
    assert "true precision or recall as low as 0.87" in t
    rm = _table(t, "### Test RMSE")
    assert len(rm) == 3
    for _, row in rm.iterrows():
        lo, hi = _ci(row["95% CI"])
        assert lo <= float(row.test_rmse) <= hi
    hits = _table(t, "### Ranking quality").set_index("model")
    boot = hits[hits["95% CI"] != "analytic"]
    assert len(boot) == 2
    for _, row in boot.iterrows():
        lo, hi = _ci(row["95% CI"])
        assert lo <= float(row["Hit@5"]) <= hi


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
    assert "Validation RMSE by factor count at reg=" in t
    assert "rank 2" in t
    hits = _table(t, "### Ranking quality").set_index("model")
    assert float(hits.loc["random ranking (expected)", "Hit@5"]) < float(hits.loc["ALS", "Hit@5"])


def test_liked_share_helpers():  # REQ-C-14
    rec = require("src.recommender")
    r = pd.DataFrame({"user_id": [1, 1, 2, 2], "restaurant_id": [10, 11, 10, 11], "rating": [5, 2, 4, 4]})
    rate = rec.liked_rate_by(r, r.restaurant_id)
    assert rate[10] == 1.0 and rate[11] == 0.5
    tr, te = r.iloc[:3], r.iloc[3:]
    assert rec.liked_test_share(tr, te) == 1 / 3
    assert rec.liked_test_share(tr, te, items=[10]) == 0.0
    assert rec.liked_test_share(tr, te, items=[11]) == 1.0
    assert set(rec.TASTE_GROUP.values()) == {0, 1, 2} and len(rec.TASTE_GROUP) == 6


def test_report_explains_popularity_below_random():  # REQ-C-14
    t = _report()
    assert "belong to one taste group" not in t
    assert "selection effect" in t
    assert re.search(r"top 5 span all 3 taste groups", t)


def test_headline_numbers_unchanged():  # REQ-C-12 REQ-C-13 REQ-C-14 (v2 keeps v1 results)
    t = _report()
    assert "Chosen **K = 3**" in t
    assert re.search(r"anomaly F1 \(test\): 1\.0000", t)
    assert re.search(r"recommender RMSE \(ALS, test\): 0\.7102", t)
    assert "0.706" in t                                                  # silhouette at K=3
    assert re.search(r"minimum pairwise adjusted Rand index \*\*1\.0000", t)
    assert "| global mean | 1.1751 |" in t
    assert "| bias baseline (λ=100) | 1.1775 |" in t
    hits = _table(t, "### Ranking quality").set_index("model")
    assert hits.loc["popularity (most ratings ≥ 4)", "Hit@5"] == "0.0642"
    assert hits.loc["ALS", "Hit@5"] == "0.2332"


def test_script_has_no_positional_hit_rows():  # REQ-C-14
    src = (ROOT / "scripts/partC_intelligence.py").read_text()
    assert "hits.iloc[" not in src and "per-user hits match Hit@5" not in src
