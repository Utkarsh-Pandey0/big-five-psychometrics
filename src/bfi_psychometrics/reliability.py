"""Classical test theory reliability statistics, implemented from first principles."""
from __future__ import annotations

import numpy as np
import pandas as pd
from factor_analyzer import FactorAnalyzer


def cronbach_alpha(items: pd.DataFrame) -> float:
    """alpha = k/(k-1) * (1 - sum(item variances) / variance(total score))."""
    x = items.dropna().to_numpy(dtype=float)
    k = x.shape[1]
    if k < 2:
        raise ValueError("Need at least two items")
    item_var = x.var(axis=0, ddof=1).sum()
    total_var = x.sum(axis=1).var(ddof=1)
    return float(k / (k - 1) * (1 - item_var / total_var))


def bootstrap_alpha_ci(items: pd.DataFrame, n_boot: int = 2000, ci: float = 0.95,
                       seed: int = 42) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for Cronbach's alpha."""
    x = items.dropna().to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    n, k = x.shape
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = x[idx]                                   # (n_boot, n, k)
    item_var = samples.var(axis=1, ddof=1).sum(axis=1)
    total_var = samples.sum(axis=2).var(axis=1, ddof=1)
    alphas = k / (k - 1) * (1 - item_var / total_var)
    lo, hi = np.quantile(alphas, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(lo), float(hi)


def mcdonald_omega(items: pd.DataFrame) -> float:
    """Omega total from a one-factor model: (sum λ)^2 / ((sum λ)^2 + sum ψ)."""
    x = items.dropna()
    fa = FactorAnalyzer(n_factors=1, rotation=None, method="minres")
    fa.fit(x)
    lam = np.abs(fa.loadings_.ravel())
    psi = fa.get_uniquenesses()
    return float(lam.sum() ** 2 / (lam.sum() ** 2 + psi.sum()))


def item_analysis(items: pd.DataFrame) -> pd.DataFrame:
    """Corrected item-total correlation and alpha-if-item-deleted for each item."""
    x = items.dropna()
    total = x.sum(axis=1)
    rows = []
    for col in x.columns:
        rest = total - x[col]
        rows.append({
            "item": col,
            "mean": x[col].mean(),
            "sd": x[col].std(),
            "corrected_item_total_r": x[col].corr(rest),
            "alpha_if_deleted": cronbach_alpha(x.drop(columns=col)),
        })
    return pd.DataFrame(rows).set_index("item")


def interpret_alpha(a: float) -> str:
    """Conventional (George & Mallery style) labels; a heuristic, not a rule."""
    for cut, label in [(0.9, "excellent"), (0.8, "good"), (0.7, "acceptable"),
                       (0.6, "questionable"), (0.5, "poor")]:
        if a >= cut:
            return label
    return "unacceptable"
