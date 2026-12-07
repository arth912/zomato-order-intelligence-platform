"""Part A tests. REQ-A-1 REQ-A-2 REQ-A-3 REQ-A-4 REQ-A-5 REQ-A-6 REQ-A-7 REQ-A-8 REQ-A-9 REQ-A-10 REQ-A-11 REQ-A-12 REQ-A-13 REQ-A-14"""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from tests.conftest import require

pytestmark = pytest.mark.part_a
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/orders.csv"


def _row(**kw):
    base = dict(order_id=1, customer_id=1, restaurant_id=1, order_ts="2026-02-03 12:30", city="Mumbai",
                items=2, order_value_inr="INR 1,240", distance_km=3.0, prep_time_min=15.0, rider_load=1.0,
                weather="clear", payment_mode="upi", promo_used=0, delivery_time_min=40.0, cancelled=0,
                refund_issued=0)
    base.update(kw)
    return base


def _frame(rows):
    return pd.DataFrame(rows)


def test_generator_script_present_and_seeded():  # REQ-A-1
    text = (ROOT / "data/generate_data.py").read_text()
    assert "default_rng(2026)" in text


@pytest.mark.skipif(not RAW.exists(), reason="data not generated")
def test_generated_files_exist():  # REQ-A-1
    for f in ["restaurants", "customers", "orders", "anomaly_truth", "interactions", "tickets"]:
        assert (ROOT / f"data/{f}.csv").exists()
    for f in ["help_center", "golden_set"]:
        assert (ROOT / f"data/{f}.json").exists()


def test_exact_duplicates_removed():  # REQ-A-2
    c = require("src.cleaning")
    df = _frame([_row(), _row(), _row(order_id=2)])
    out = c.clean_orders(df)
    assert len(out) == 2


def test_step2_city_and_weather():  # REQ-A-2
    c = require("src.cleaning")
    df = _frame([_row(city=" BANGALORE "), _row(order_id=2, city="mumbai", weather="NA")])
    out = c.clean_orders(df)
    assert set(out.city) == {"Bengaluru", "Mumbai"}
    assert out.weather.isna().sum() == 1


def test_step4_impossible_rows_removed_but_extremes_kept():  # REQ-A-2 REQ-A-6
    c = require("src.cleaning")
    df = _frame([_row(), _row(order_id=2, items=0), _row(order_id=3, distance_km=-1.0),
                 _row(order_id=4, items=39, order_value_inr="39000")])
    out = c.clean_orders(df)
    assert sorted(out.order_id) == [1, 4]
    assert out.loc[out.order_id == 4, "items"].iloc[0] == 39
    assert out.loc[out.order_id == 4, "order_value_inr"].iloc[0] == 39000.0


def test_cleaning_log_table_written(tmp_path):  # REQ-A-2
    c = require("src.cleaning")
    log = c.clean_orders(_frame([_row(), _row()]), return_log=True)[1]
    assert [r["step"] for r in log][:1] == ["raw"] and len(log) >= 5
    assert {"rows", "missing"} <= set(log[0])


def test_raw_load_keeps_na_text_until_step2(tmp_path):  # REQ-A-3
    c = require("src.cleaning")
    p = tmp_path / "o.csv"
    _frame([_row(weather="NA")]).to_csv(p, index=False)
    raw = c.load_raw_orders(p)
    assert raw.weather.iloc[0] == "NA"


def test_dates_parsed_with_explicit_formats():  # REQ-A-4
    c = require("src.cleaning")
    df = _frame([_row(order_ts="2026-02-03 12:30"), _row(order_id=2, order_ts="03/02/2026 12:30"),
                 _row(order_id=3, order_ts="02/03/2026 09:05")])
    out = c.clean_orders(df)
    assert out.order_ts.iloc[0] == out.order_ts.iloc[1] == pd.Timestamp("2026-02-03 12:30")
    assert out.order_ts.iloc[2] == pd.Timestamp("2026-03-02 09:05")  # day-first, not month-first
    assert "mixed" not in (ROOT / "src/cleaning.py").read_text()


def test_assertions_fail_loudly_on_bad_city():  # REQ-A-5
    c = require("src.cleaning")
    with pytest.raises(AssertionError):
        c.assert_clean(_frame([_row(city="Atlantis")]).assign(order_ts=pd.Timestamp("2026-02-03"),
                                                              order_value_inr=1.0))


def test_assertions_fail_on_out_of_window_ts():  # REQ-A-5
    c = require("src.cleaning")
    df = _frame([_row(city="Mumbai")]).assign(order_ts=pd.Timestamp("2027-01-01"), order_value_inr=1.0)
    with pytest.raises(AssertionError):
        c.assert_clean(df)


def _split_pair():
    rng = np.random.default_rng(0)
    mk = lambda n: pd.DataFrame({"order_value_inr": rng.normal(500, 50, n), "distance_km": rng.normal(3, 1, n),
                                 "prep_time_min": rng.normal(15, 2, n), "rider_load": rng.integers(0, 4, n).astype(float),
                                 "weather": rng.choice(["clear", "rain"], n)})
    return mk(200), mk(50)


def test_split_is_stratified_seeded():  # REQ-A-7
    c = require("src.cleaning")
    df = _frame([_row(order_id=i, cancelled=int(i % 15 == 0)) for i in range(300)])
    tr, te = c.split_orders(df)
    assert len(te) == 60 and abs(tr.cancelled.mean() - te.cancelled.mean()) < 0.01
    tr2, _ = c.split_orders(df)
    assert list(tr.order_id) == list(tr2.order_id)


def test_outlier_fences_train_only():  # REQ-A-8
    c = require("src.cleaning")
    tr, te = _split_pair()
    te.loc[0, "order_value_inr"] = 10_000
    tr2, te2 = c.flag_outliers(tr.copy(), te.copy())
    assert te2.is_value_outlier.iloc[0] == 1
    assert len(tr2) == len(tr) and len(te2) == len(te)  # kept, not removed
    q1, q3 = tr.order_value_inr.quantile([.25, .75]); iqr = q3 - q1
    exp = ((tr.order_value_inr < q1 - 1.5 * iqr) | (tr.order_value_inr > q3 + 1.5 * iqr)).astype(int)
    assert (tr2.is_value_outlier.values == exp.values).all()


def test_impute_uses_train_stats_only():  # REQ-A-9
    c = require("src.cleaning")
    tr = pd.DataFrame({"distance_km": [1.0, 3.0, np.nan], "prep_time_min": [10., 20., 30.],
                       "rider_load": [1., 1., 2.], "weather": ["clear", "clear", None]})
    te = pd.DataFrame({"distance_km": [np.nan], "prep_time_min": [np.nan], "rider_load": [np.nan],
                       "weather": [None]})
    tri, tei = c.impute_train_test(tr, te)
    assert tei.distance_km.iloc[0] == 2.0 and tei.weather.iloc[0] == "clear"
    assert tri.isna().sum().sum() == 0 and tei.isna().sum().sum() == 0


@pytest.mark.skipif(not (ROOT / "data/train_imputed.csv").exists(), reason="Part A not run")
def test_merge_indicators_and_numpy_equivalence():  # REQ-A-10 REQ-A-11
    m = require("src.audit")
    merged = m.merge_reference(pd.read_csv(ROOT / "data/train_imputed.csv"))
    assert "city_cust" not in merged.columns and "_merge_restaurant" in merged.columns
    assert (merged["_merge_restaurant"] != "left_only").all() and (merged["_merge_customer"] != "left_only").all()
    assert m.numpy_vs_pandas_max_diff(merged) < 1e-6


def test_numpy_aggregation_matches_pandas_on_toy():  # REQ-A-11
    m = require("src.audit")
    df = pd.DataFrame({"city": ["Mumbai", "Delhi", "Mumbai", "Delhi"], "weather": ["clear", "rain"] * 2,
                       "delivery_time_min": [70., 30., 50., 90.]})
    pct = m.pct_over_60_numpy(df)
    assert pct["Mumbai"] == 50.0 and pct["Delhi"] == 50.0


def test_audit_report_sections():  # REQ-A-12
    rpt = ROOT / "reports/partA_data_audit.md"
    assert rpt.exists(), "run scripts/partA_clean_and_audit.py"
    t = rpt.read_text()
    for h in ["Skewness", "Data quality", "accuracy", "completeness", "consistency", "timeliness"]:
        assert h.lower() in t.lower()


def test_hypothesis_tests_report_fields():  # REQ-A-13
    s = require("src.audit")
    res = s.run_hypothesis_tests(pd.DataFrame({
        "delivery_time_min": np.r_[np.random.default_rng(1).normal(40, 5, 600), np.random.default_rng(2).normal(45, 5, 600)],
        "weather": ["clear"] * 600 + ["rain"] * 600, "city": ["Mumbai", "Delhi", "Pune", "Delhi", "Mumbai", "Pune"] * 200,
        "payment_mode": ["upi", "cod"] * 600, "cancelled": [0, 1, 0, 0] * 300}))
    for t in res:
        assert {"h0", "h1", "statistic", "p_value", "alpha", "decision"} <= set(t)
        assert t["alpha"] == 0.05


def test_confidence_interval_formula():  # REQ-A-13
    s = require("src.audit")
    x = np.array([10., 12., 14., 16.])
    lo, hi = s.mean_ci95(x)
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    assert lo == pytest.approx(x.mean() - half) and hi == pytest.approx(x.mean() + half)


def test_readme_has_data_dictionary():  # REQ-A-14
    t = (ROOT / "README.md").read_text()
    for col in ["order_id", "order_ts", "delivery_time_min", "refund_issued", "anomaly_truth.csv"]:
        assert col in t
