"""Part A audit helpers: merge, NumPy re-computation, hypothesis tests, markdown tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

CITY_ORDER = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
WEATHER_ORDER = ["clear", "heavy_rain", "rain"]


def md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}", index: bool = False) -> str:
    d = df.reset_index() if index else df
    cols = list(d.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def merge_reference(train_imputed: pd.DataFrame, rest_path="data/restaurants.csv", cust_path="data/customers.csv"):
    rest = pd.read_csv(rest_path)
    cust = pd.read_csv(cust_path).drop(columns=["city"])
    m = train_imputed.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
    m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
    assert (m["_merge_restaurant"] != "left_only").all() and (m["_merge_customer"] != "left_only").all()
    return m


def pandas_tables(m: pd.DataFrame):
    by_cw = (m.groupby(["city", "weather"]).agg(mean_delivery=("delivery_time_min", "mean"),
                                                orders=("order_id", "count"), cancel_rate=("cancelled", "mean")).reset_index())
    pct = m.groupby("city")["delivery_time_min"].apply(lambda s: (s > 60).mean() * 100)
    return by_cw, pct


def pct_over_60_numpy(df: pd.DataFrame) -> dict:
    t = df["delivery_time_min"].to_numpy(float); c = df["city"].to_numpy()
    return {city: float((t[c == city] > 60).mean() * 100) for city in np.unique(c)}


def matrix_numpy(df: pd.DataFrame) -> np.ndarray:
    t = df["delivery_time_min"].to_numpy(float); c = df["city"].to_numpy(); w = df["weather"].to_numpy()
    return np.array([[t[(c == ci) & (w == wi)].mean() for wi in WEATHER_ORDER] for ci in CITY_ORDER])


def numpy_vs_pandas_max_diff(m: pd.DataFrame) -> float:
    by_cw, pct = pandas_tables(m)
    np_pct = pct_over_60_numpy(m)
    d1 = max(abs(np_pct[c] - pct[c]) for c in pct.index)
    piv = by_cw.pivot(index="city", columns="weather", values="mean_delivery").loc[CITY_ORDER, WEATHER_ORDER].to_numpy()
    d2 = float(np.abs(matrix_numpy(m) - piv).max())
    return float(max(d1, d2))


def mean_ci95(x) -> tuple[float, float]:
    x = np.asarray(x, float)
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - half), float(x.mean() + half)


def run_hypothesis_tests(df: pd.DataFrame, alpha: float = 0.05, seed: int = 42) -> list[dict]:
    """Four tests on the (imputed) training set. Returns dicts with all required fields."""
    res = []
    clear = df.loc[df.weather == "clear", "delivery_time_min"].sample(500, random_state=seed)
    rain = df.loc[df.weather == "rain", "delivery_time_min"].sample(500, random_state=seed)
    sw_c, sw_r = stats.shapiro(clear), stats.shapiro(rain)
    normal = sw_c.pvalue > alpha and sw_r.pvalue > alpha
    if normal:
        s = stats.ttest_ind(clear, rain, equal_var=False); name = "independent two-sample t-test"
    else:
        s = stats.mannwhitneyu(clear, rain, alternative="two-sided"); name = "Mann-Whitney U"
    res.append({"name": f"1. Clear vs rain delivery time ({name})",
                "h0": "Mean delivery time is the same in clear and rain weather.",
                "h1": "Mean delivery time differs between clear and rain weather.",
                "statistic": float(s.statistic), "p_value": float(s.pvalue), "alpha": alpha,
                "decision": ("Reject H0: rain changes delivery time, so the ETA must account for weather."
                             if s.pvalue < alpha else "Fail to reject H0: no evidence weather changes delivery time."),
                "extra": f"Shapiro-Wilk p: clear={sw_c.pvalue:.4g}, rain={sw_r.pvalue:.4g}; "
                         f"normal={normal}, so {name} was used."})
    groups = [g["delivery_time_min"].to_numpy() for _, g in df.groupby("city")]
    if normal:
        a = stats.f_oneway(*groups); an = "one-way ANOVA"
    else:
        a = stats.kruskal(*groups); an = "Kruskal-Wallis"
    res.append({"name": f"2. Delivery time across five cities ({an})",
                "h0": "All five cities have the same mean delivery time.",
                "h1": "At least one city has a different mean delivery time.",
                "statistic": float(a.statistic), "p_value": float(a.pvalue), "alpha": alpha,
                "decision": ("Reject H0: cities differ, so ETA needs city-specific handling."
                             if a.pvalue < alpha else "Fail to reject H0: cities look alike, one ETA policy is enough for now."),
                "extra": f"Test chosen from the step-1 normality result ({an})."})
    obs = pd.crosstab(df["payment_mode"], df["cancelled"])
    chi2, p, dof, exp = stats.chi2_contingency(obs)
    exp = pd.DataFrame(exp, index=obs.index, columns=obs.columns)
    res.append({"name": "3. Payment mode vs cancellation (chi-square independence)",
                "h0": "payment_mode and cancelled are independent.", "h1": "payment_mode and cancelled are associated.",
                "statistic": float(chi2), "p_value": float(p), "alpha": alpha,
                "decision": ("Reject H0: payment mode is associated with cancellation, which suggests targeting cash-on-delivery checks."
                             if p < alpha else "Fail to reject H0: no evidence payment mode relates to cancellation."),
                "extra": f"dof={dof}. Association is not causation: other factors such as order size or distance may drive both.",
                "observed": obs, "expected": exp})
    lo, hi = mean_ci95(df["delivery_time_min"])
    res.append({"name": "4. 95% confidence interval of mean delivery time",
                "h0": "(estimation) true mean equals the sample mean", "h1": "(estimation) interval brackets the true mean",
                "statistic": float(df["delivery_time_min"].mean()), "p_value": float("nan"), "alpha": alpha,
                "decision": f"We estimate the mean delivery time at {lo:.2f} to {hi:.2f} minutes.",
                "extra": "A 95% interval means that if we repeated the sampling many times, about 95% of such intervals would contain the true mean; "
                         "it is not a 95% probability for this one interval."})
    return res
