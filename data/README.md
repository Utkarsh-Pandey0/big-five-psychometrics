# Data

`bfi.csv` is downloaded automatically on the first run of `run_analysis.py` and cached here.

- **Source:** `bfi` dataset from the R package [`psych`](https://cran.r-project.org/package=psych) (W. Revelle), collected through the SAPA personality project. Retrieved through the [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/) mirror via `statsmodels`.
- **Contents:** 2,800 respondents; 25 self-report items (5 per Big Five trait) on a 1–6 scale (1 = very inaccurate, 6 = very accurate); gender (1 = male, 2 = female), education (1–5), age.
- **Reverse-keyed items:** A1, C4, C5, E1, E2, O2, O5.

The raw file is not committed to this repository; see the `psych` package for its terms of use.
