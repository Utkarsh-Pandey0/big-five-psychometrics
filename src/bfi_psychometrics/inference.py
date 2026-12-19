"""Group comparisons and regression with effect sizes and multiple-comparison control."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    """Bias-corrected standardized mean difference (a - b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = len(a), len(b)
    pooled = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    d = (a.mean() - b.mean()) / pooled
    j = 1 - 3 / (4 * (n1 + n2) - 9)
    return float(d * j)


def hedges_g_ci(g: float, n1: int, n2: int, ci: float = 0.95) -> tuple[float, float]:
    se = np.sqrt((n1 + n2) / (n1 * n2) + g ** 2 / (2 * (n1 + n2)))
    z = stats.norm.ppf(1 - (1 - ci) / 2)
    return float(g - z * se), float(g + z * se)


def compare_two_groups(scores: pd.DataFrame, group: pd.Series, a: str, b: str) -> pd.DataFrame:
    """Welch's t-test per trait with Hedges' g and Benjamini-Hochberg FDR."""
    rows = []
    for trait in scores.columns:
        xa = scores.loc[group == a, trait].dropna()
        xb = scores.loc[group == b, trait].dropna()
        t, p = stats.ttest_ind(xa, xb, equal_var=False)
        g = hedges_g(xa, xb)
        lo, hi = hedges_g_ci(g, len(xa), len(xb))
        rows.append({"trait": trait, f"mean_{a}": xa.mean(), f"mean_{b}": xb.mean(),
                     "welch_t": t, "p": p, "hedges_g": g, "g_ci_low": lo, "g_ci_high": hi})
    out = pd.DataFrame(rows).set_index("trait")
    out["p_fdr"] = multipletests(out["p"], method="fdr_bh")[1]
    out["magnitude"] = out["hedges_g"].abs().map(effect_label)
    return out


def effect_label(g: float) -> str:
    return "negligible" if g < 0.2 else "small" if g < 0.5 else "medium" if g < 0.8 else "large"


def age_regressions(df: pd.DataFrame, traits: list[str]) -> pd.DataFrame:
    """OLS of each trait on age (per decade), adjusting for gender, with HC3 robust SEs."""
    d = df.copy()
    d["age_decades"] = d["age"] / 10
    d["female"] = (d["gender"] == 2).astype(int)
    rows = []
    for trait in traits:
        model = smf.ols(f"Q('{trait}') ~ age_decades + female", data=d).fit(cov_type="HC3")
        ci = model.conf_int().loc["age_decades"]
        rows.append({"trait": trait, "b_age_per_decade": model.params["age_decades"],
                     "ci_low": ci[0], "ci_high": ci[1], "p": model.pvalues["age_decades"],
                     "r_squared": model.rsquared, "n": int(model.nobs)})
    out = pd.DataFrame(rows).set_index("trait")
    out["p_fdr"] = multipletests(out["p"], method="fdr_bh")[1]
    return out


def education_anova(scores: pd.DataFrame, education: pd.Series) -> pd.DataFrame:
    """One-way ANOVA per trait across education levels, with eta-squared."""
    rows = []
    for trait in scores.columns:
        groups = [scores.loc[education == lvl, trait].dropna()
                  for lvl in sorted(education.dropna().unique())]
        f, p = stats.f_oneway(*groups)
        allv = pd.concat(groups)
        ss_between = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups)
        ss_total = ((allv - allv.mean()) ** 2).sum()
        rows.append({"trait": trait, "F": f, "p": p, "eta_squared": ss_between / ss_total})
    out = pd.DataFrame(rows).set_index("trait")
    out["p_fdr"] = multipletests(out["p"], method="fdr_bh")[1]
    return out
