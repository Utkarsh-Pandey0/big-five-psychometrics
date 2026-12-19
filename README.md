# Big Five Psychometrics: Does this personality test actually measure what it claims?

[![Run analysis](https://github.com/Utkarsh-Pandey0/big-five-psychometrics/actions/workflows/analysis.yml/badge.svg)](https://github.com/Utkarsh-Pandey0/big-five-psychometrics/actions/workflows/analysis.yml)

A reproducible psychometric evaluation of the **Big Five Inventory (BFI)** using 2,800 real survey responses, followed by an analysis of how personality differs by gender, age and education.

The project combines psychology (measurement theory, personality research) with applied statistics (reliability, factor analysis, effect sizes, regression, multiple-comparison control). Every statistic is computed in tested Python code and can be reproduced with one command.

![Reliability of each Big Five scale](results/figures/reliability.png)

---

## Research questions

1. **Reliability:** Are the five 5-item scales internally consistent enough to use?
2. **Validity:** Does the data really contain five factors, and does each item load on the trait it is supposed to measure?
3. **Group differences:** How large, in practical terms, are personality differences by gender, age and education?

## Key findings

| Question | Result |
|---|---|
| Sample | 2,800 respondents; **2,436 complete cases** (87%) used for analysis |
| Factorability | KMO = 0.85 (meritorious); Bartlett's test p < .001 |
| Number of factors | Horn's parallel analysis retains **exactly 5 factors** (6th eigenvalue 1.07 vs 1.10 for random data) |
| Item fit | **25 of 25 items** load most strongly on their intended trait (oblimin EFA) |
| Reliability | Neuroticism α = .82 (good); Extraversion .77, Conscientiousness .74, Agreeableness .72 (acceptable); **Openness α = .61 (questionable)** |

**Measurement.** The five-factor structure replicates cleanly, but the Openness scale is the weak point. Item **O4** has a corrected item–total correlation of only .22, and deleting it would raise α from .61 to .62. In the EFA, O4 also cross-loads negatively on Extraversion (−.33), and N4 cross-loads on Extraversion (−.40). A practitioner using this short form should be cautious about high-stakes decisions based on the Openness score alone.

**Gender** (Welch's t-tests, Benjamini–Hochberg FDR correction, Hedges' g with 95% CIs):

- Women score higher on Agreeableness (g = 0.45, small-to-medium), Neuroticism (g = 0.28) and Extraversion (g = 0.23).
- Differences in Conscientiousness (g = 0.17) and Openness (g = −0.17, higher in men) are statistically significant but negligible in size.
- Takeaway: with n ≈ 2,400 almost everything is "significant", so **effect sizes, not p-values, carry the story**.

![Gender differences](results/figures/gender_differences.png)

**Age** (OLS per trait, adjusted for gender, HC3 robust standard errors), per 10 years of age:

- Agreeableness +0.14 and Conscientiousness +0.10 points; Neuroticism −0.13 points.
- This matches the "maturity principle" in personality development research. Age explains at most 7% of variance (R² = .07 for Agreeableness).
- Caveat: the data are cross-sectional, so these are age *differences*, not proof of change within people.

![Age trends](results/figures/age_trends.png)

**Education** (one-way ANOVA): Openness differs most across education levels, but the effect is still small (η² = .027). Neuroticism does not differ (FDR-adjusted p = .26).

## Methods

| Step | Method | Why |
|---|---|---|
| Data cleaning | Complete-case analysis on the 25 items; 7 negatively worded items reverse-scored (7 − x) | Missingness is low (0.7% of cells) |
| Reliability | Cronbach's α (implemented from scratch), 2,000-sample percentile bootstrap CIs, McDonald's ω total from a one-factor model, corrected item–total r, α-if-item-deleted | α assumes equal loadings; ω does not, so reporting both is good practice |
| Factor retention | KMO, Bartlett's test, Horn's parallel analysis (200 random datasets, 95th percentile) | More defensible than the "eigenvalue > 1" rule |
| Factor structure | Minimum-residual EFA with oblimin (oblique) rotation | Personality traits are expected to correlate |
| Group comparison | Welch's t-test, Hedges' g with CIs, one-way ANOVA with η² | Unequal variances and group sizes; effect sizes for interpretation |
| Regression | OLS with HC3 heteroskedasticity-robust SEs | Robust inference without assuming constant variance |
| Multiple testing | Benjamini–Hochberg FDR across the five traits in each family | Five outcomes tested per question |

## Project structure

```
big-five-psychometrics/
├── run_analysis.py            # one-command pipeline → results/
├── src/bfi_psychometrics/
│   ├── data.py                # loading, reverse-scoring, scoring, missingness
│   ├── reliability.py         # alpha, bootstrap CI, omega, item analysis
│   ├── factor.py              # KMO/Bartlett, parallel analysis, EFA
│   └── inference.py           # Welch t, Hedges' g, ANOVA, robust OLS, FDR
├── tests/test_stats.py        # unit tests checking the statistics against known values
├── results/                   # CSV tables + summary.json
│   └── figures/               # PNG figures used in this README
├── data/README.md             # data source and codebook
└── .github/workflows/         # CI: runs the tests and the full analysis on every push
```

## Reproduce it

```bash
git clone https://github.com/Utkarsh-Pandey0/big-five-psychometrics.git
cd big-five-psychometrics
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_analysis.py      # downloads data on first run, writes results/
pytest -q                   # 7 tests
```

## Skills demonstrated

- **Psychometrics:** reliability (α, ω), item analysis, factor retention and exploratory factor analysis, reverse-keyed items
- **Statistics:** bootstrap inference, effect sizes with confidence intervals, robust regression, ANOVA, false discovery rate control
- **Research judgment:** separating statistical from practical significance; stating cross-sectional and measurement limitations
- **Engineering:** modular Python package, unit tests, continuous integration, reproducible one-command pipeline, documented data provenance

## Limitations and next steps

- Confirmatory factor analysis (CFA) and **measurement invariance** testing across gender would show whether group mean differences are comparable. This is a natural next step (e.g., with `semopy` or R `lavaan`).
- Complete-case analysis drops 13% of respondents; multiple imputation would be a useful sensitivity check.
- The sample is a self-selected online sample, so findings may not generalize to the wider population.

## Data and credit

The `bfi` dataset comes from the R package `psych` by William Revelle, collected through the SAPA project. See [`data/README.md`](data/README.md). The code in this repository is released under the MIT License.
