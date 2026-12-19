"""End-to-end pipeline: python run_analysis.py

Writes tables to results/ and figures to results/figures/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from bfi_psychometrics import data, factor, inference, reliability  # noqa: E402

OUT = Path(__file__).parent / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

COLORS = ["#2a6f97", "#e07a5f", "#3d9970", "#8e6bbf", "#d4a017"]
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})


def main() -> None:
    raw = data.load_raw()
    miss = data.missingness_summary(raw)
    df = data.clean(raw)                      # complete cases on the 25 items
    scores = data.score(df)
    df = df.join(scores)
    traits = list(data.TRAITS)
    summary = {"missingness": miss.to_dict(), "analytic_n": len(df)}

    # 1. Reliability -------------------------------------------------------
    rel_rows, items_tables = [], []
    for trait, cols in data.TRAITS.items():
        a = reliability.cronbach_alpha(df[cols])
        lo, hi = reliability.bootstrap_alpha_ci(df[cols])
        w = reliability.mcdonald_omega(df[cols])
        rel_rows.append({"trait": trait, "alpha": a, "alpha_ci_low": lo, "alpha_ci_high": hi,
                         "omega_total": w, "interpretation": reliability.interpret_alpha(a)})
        ia = reliability.item_analysis(df[cols]); ia.insert(0, "trait", trait)
        items_tables.append(ia)
    rel = pd.DataFrame(rel_rows).set_index("trait")
    items = pd.concat(items_tables)
    rel.round(3).to_csv(OUT / "reliability.csv")
    items.round(3).to_csv(OUT / "item_analysis.csv")

    # 2. Factor structure --------------------------------------------------
    X = df[data.ITEMS]
    suit = factor.suitability(X)
    pa = factor.parallel_analysis(X)
    k = factor.n_factors_to_retain(pa)
    loadings, _ = factor.efa(X, n_factors=5)
    names = factor.label_factors(loadings, data.TRAITS)
    loadings = loadings.rename(columns=names)
    pa.round(3).to_csv(OUT / "parallel_analysis.csv", index=False)
    loadings.round(3).to_csv(OUT / "efa_loadings.csv")
    # Does each item load highest (|λ|) on its intended trait?
    intended = {i: t for t, cols in data.TRAITS.items() for i in cols}
    primary = loadings.abs().idxmax(axis=1)
    hit = (primary == pd.Series(intended)).mean()
    summary.update({"suitability": suit, "parallel_analysis_factors": k,
                    "items_loading_on_intended_trait_pct": round(100 * hit, 1),
                    "misfitting_items": primary[primary != pd.Series(intended)].to_dict()})

    # 3. Group differences -------------------------------------------------
    gender = inference.compare_two_groups(df[traits], df["gender_label"], "Female", "Male")
    gender.round(4).to_csv(OUT / "gender_differences.csv")
    age = inference.age_regressions(df, traits)
    age.round(4).to_csv(OUT / "age_regressions.csv")
    edu_df = df.dropna(subset=["education"])
    edu = inference.education_anova(edu_df[traits], edu_df["education"])
    edu.round(4).to_csv(OUT / "education_anova.csv")
    summary["education_n"] = len(edu_df)

    # 4. Figures -----------------------------------------------------------
    plot_reliability(rel)
    plot_scree(pa)
    plot_loadings(loadings)
    plot_gender(gender)
    plot_age(df, traits)
    plot_trait_corr(scores)

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))
    for name, t in [("Reliability", rel), ("Gender (Female - Male)", gender),
                    ("Age per decade", age), ("Education", edu)]:
        print(f"\n== {name} ==\n{t.round(3).to_string()}")


def plot_reliability(rel):
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    y = np.arange(len(rel))
    err = [rel["alpha"] - rel["alpha_ci_low"], rel["alpha_ci_high"] - rel["alpha"]]
    ax.errorbar(rel["alpha"], y, xerr=err, fmt="o", color=COLORS[0], capsize=3, label="Cronbach's α (95% bootstrap CI)")
    ax.scatter(rel["omega_total"], y, marker="D", color=COLORS[1], label="McDonald's ω total", zorder=3)
    ax.axvline(0.7, ls="--", color="grey", lw=1)
    ax.text(0.697, 2.5, "0.70 benchmark", color="grey", fontsize=8, va="center", ha="right")
    ax.set_yticks(y, rel.index); ax.set_xlim(0.5, 0.9); ax.invert_yaxis()
    ax.set_xlabel("Internal consistency"); ax.set_title("Reliability of each Big Five scale")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "reliability.png"); plt.close(fig)


def plot_scree(pa):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(pa["factor"], pa["observed_eigenvalue"], "o-", color=COLORS[0], label="Observed data")
    ax.plot(pa["factor"], pa["random_eigenvalue_p95"], "s--", color=COLORS[1], label="Random data (95th pct)")
    ax.set_xlabel("Factor"); ax.set_ylabel("Eigenvalue"); ax.set_xticks(pa["factor"][::2])
    ax.set_title("Parallel analysis: how many factors are real?")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "parallel_analysis.png"); plt.close(fig)


def plot_loadings(loadings):
    fig, ax = plt.subplots(figsize=(5.5, 7.5))
    im = ax.imshow(loadings.to_numpy(), cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
    ax.set_xticks(range(loadings.shape[1]), loadings.columns, rotation=30, ha="right")
    ax.set_yticks(range(loadings.shape[0]), loadings.index)
    for (i, j), v in np.ndenumerate(loadings.to_numpy()):
        if abs(v) >= 0.3:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.55 else "black")
    fig.colorbar(im, ax=ax, shrink=0.6, label="Loading")
    ax.set_title("EFA loadings (oblimin), |λ| ≥ .30 shown")
    fig.tight_layout(); fig.savefig(FIG / "efa_loadings.png"); plt.close(fig)


def plot_gender(g):
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    y = np.arange(len(g))
    ax.errorbar(g["hedges_g"], y, xerr=[g["hedges_g"] - g["g_ci_low"], g["g_ci_high"] - g["hedges_g"]],
                fmt="o", color=COLORS[2], capsize=3)
    ax.axvline(0, color="black", lw=0.8)
    for v in (-0.2, 0.2):
        ax.axvline(v, ls=":", color="grey", lw=0.8)
    ax.set_yticks(y, g.index); ax.invert_yaxis()
    ax.set_xlabel("Hedges' g (positive = higher in women)")
    ax.set_title("Gender differences with 95% CIs (dotted = small effect)")
    fig.tight_layout(); fig.savefig(FIG / "gender_differences.png"); plt.close(fig)


def plot_age(df, traits):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    grp = df.groupby("age_group", observed=True)[traits]
    m, se = grp.mean(), grp.sem()
    x = np.arange(len(m))
    for c, t in zip(COLORS, traits):
        ax.errorbar(x, m[t], yerr=1.96 * se[t], marker="o", color=c, capsize=2, label=t)
    ax.set_xticks(x, m.index); ax.set_xlabel("Age group"); ax.set_ylabel("Mean score (1–6)")
    ax.set_title("Trait means by age group (95% CI)")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "age_trends.png"); plt.close(fig)


def plot_trait_corr(scores):
    c = scores.corr()
    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(5), c.columns, rotation=30, ha="right"); ax.set_yticks(range(5), c.index)
    for (i, j), v in np.ndenumerate(c.to_numpy()):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Trait score correlations")
    fig.tight_layout(); fig.savefig(FIG / "trait_correlations.png"); plt.close(fig)


if __name__ == "__main__":
    main()
