"""Exploratory factor analysis: suitability checks, parallel analysis, rotated loadings."""
from __future__ import annotations

import numpy as np
import pandas as pd
from factor_analyzer import FactorAnalyzer
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo


def suitability(items: pd.DataFrame) -> dict:
    """KMO and Bartlett's test: is the correlation matrix worth factoring?"""
    chi2, p = calculate_bartlett_sphericity(items)
    _, kmo_total = calculate_kmo(items)
    return {"kmo": float(kmo_total), "bartlett_chi2": float(chi2), "bartlett_p": float(p)}


def parallel_analysis(items: pd.DataFrame, n_iter: int = 200, quantile: float = 0.95,
                      seed: int = 0) -> pd.DataFrame:
    """Horn's parallel analysis: keep factors whose observed eigenvalue exceeds
    the chosen quantile of eigenvalues from random normal data of the same shape."""
    x = items.to_numpy(dtype=float)
    n, k = x.shape
    observed = np.sort(np.linalg.eigvalsh(np.corrcoef(x, rowvar=False)))[::-1]
    rng = np.random.default_rng(seed)
    random_eigs = np.empty((n_iter, k))
    for i in range(n_iter):
        r = rng.standard_normal((n, k))
        random_eigs[i] = np.sort(np.linalg.eigvalsh(np.corrcoef(r, rowvar=False)))[::-1]
    threshold = np.quantile(random_eigs, quantile, axis=0)
    return pd.DataFrame({
        "factor": np.arange(1, k + 1),
        "observed_eigenvalue": observed,
        "random_eigenvalue_p95": threshold,
        "retain": observed > threshold,
    })


def n_factors_to_retain(pa: pd.DataFrame) -> int:
    """Count leading factors that beat random data (stop at the first failure)."""
    retain = pa["retain"].to_numpy()
    return int(np.argmin(retain)) if not retain.all() else len(retain)


def efa(items: pd.DataFrame, n_factors: int, rotation: str = "oblimin") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Minimum-residual EFA with oblique rotation. Returns loadings and
    factor intercorrelations (phi)."""
    fa = FactorAnalyzer(n_factors=n_factors, rotation=rotation, method="minres")
    fa.fit(items)
    loadings = pd.DataFrame(fa.loadings_, index=items.columns,
                            columns=[f"F{i+1}" for i in range(n_factors)])
    phi = fa.phi_ if getattr(fa, "phi_", None) is not None else np.eye(n_factors)
    phi = pd.DataFrame(phi, index=loadings.columns, columns=loadings.columns)
    return loadings, phi


def label_factors(loadings: pd.DataFrame, traits: dict[str, list[str]]) -> dict[str, str]:
    """Name each factor after the trait whose items load most strongly on it."""
    names = {}
    for f in loadings.columns:
        best = max(traits, key=lambda t: loadings.loc[traits[t], f].abs().mean())
        names[f] = best
    return names
