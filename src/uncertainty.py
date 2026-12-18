"""Interval helpers for reporting uncertainty (spec C v2, REQ-C-13). Nothing here chooses a model."""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.stats import beta

SEED = 42


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) two-sided interval for a binomial proportion k/n."""
    if n == 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def bootstrap_ci(stat: Callable[[np.ndarray], float], n: int, n_boot: int = 1000, seed: int = SEED,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval: `stat` receives an index array of length n drawn with replacement."""
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n, n)) for _ in range(n_boot)])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
