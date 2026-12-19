import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from bfi_psychometrics import data, factor, inference, reliability  # noqa: E402


def test_alpha_matches_covariance_formula():
    """Check against the independent matrix form: k/(k-1) * (1 - tr(C) / sum(C))."""
    rng = np.random.default_rng(1)
    latent = rng.normal(size=500)
    items = pd.DataFrame({f"i{k}": latent + rng.normal(scale=1.0, size=500) for k in range(6)})
    c = np.cov(items.to_numpy(), rowvar=False)
    k = c.shape[0]
    expected = k / (k - 1) * (1 - np.trace(c) / c.sum())
    assert reliability.cronbach_alpha(items) == pytest.approx(expected, abs=1e-12)


def test_omega_at_least_alpha_for_congeneric_items():
    rng = np.random.default_rng(4)
    latent = rng.normal(size=2000)
    loads = [0.4, 0.6, 0.8, 0.9]
    items = pd.DataFrame({f"i{k}": l * latent + rng.normal(scale=0.6, size=2000) for k, l in enumerate(loads)})
    assert reliability.mcdonald_omega(items) >= reliability.cronbach_alpha(items) - 1e-3


def test_alpha_perfectly_parallel_items_is_one():
    x = np.arange(1, 11, dtype=float)
    assert reliability.cronbach_alpha(pd.DataFrame({"a": x, "b": x, "c": x})) == pytest.approx(1.0)


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(2)
    latent = rng.normal(size=400)
    items = pd.DataFrame({f"i{k}": latent + rng.normal(size=400) for k in range(5)})
    lo, hi = reliability.bootstrap_alpha_ci(items, n_boot=500)
    assert lo < reliability.cronbach_alpha(items) < hi


def test_reverse_score():
    df = pd.DataFrame({"A1": [1, 6, 3], "A2": [1, 6, 3]})
    out = data.reverse_score(df)
    assert out["A1"].tolist() == [6, 1, 4]
    assert out["A2"].tolist() == [1, 6, 3]  # not reversed


def test_hedges_g_known_value():
    a = np.array([2.0, 4.0, 6.0, 8.0]); b = a - 2.0
    sd = a.std(ddof=1)
    j = 1 - 3 / (4 * 8 - 9)
    assert inference.hedges_g(a, b) == pytest.approx(2 / sd * j)


def test_parallel_analysis_recovers_two_factors():
    rng = np.random.default_rng(3)
    f1, f2 = rng.normal(size=(2, 1000))
    cols = {f"a{k}": f1 + rng.normal(scale=0.7, size=1000) for k in range(4)}
    cols |= {f"b{k}": f2 + rng.normal(scale=0.7, size=1000) for k in range(4)}
    pa = factor.parallel_analysis(pd.DataFrame(cols), n_iter=50)
    assert factor.n_factors_to_retain(pa) == 2
