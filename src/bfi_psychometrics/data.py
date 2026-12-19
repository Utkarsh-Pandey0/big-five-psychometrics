"""Load, clean and score the Big Five Inventory (BFI) data.

Data: 2,800 respondents to 25 personality items from the SAPA project,
distributed with the R package `psych` (Revelle). Fetched through
statsmodels' Rdatasets interface and cached locally.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CACHE = DATA_DIR / "bfi.csv"

TRAITS = {
    "Agreeableness": ["A1", "A2", "A3", "A4", "A5"],
    "Conscientiousness": ["C1", "C2", "C3", "C4", "C5"],
    "Extraversion": ["E1", "E2", "E3", "E4", "E5"],
    "Neuroticism": ["N1", "N2", "N3", "N4", "N5"],
    "Openness": ["O1", "O2", "O3", "O4", "O5"],
}
ITEMS = [i for items in TRAITS.values() for i in items]

# Negatively keyed items (psych::bfi.keys)
REVERSED = ["A1", "C4", "C5", "E1", "E2", "O2", "O5"]
SCALE_MIN, SCALE_MAX = 1, 6

EDUCATION = {
    1: "Some high school",
    2: "High school graduate",
    3: "Some college",
    4: "College graduate",
    5: "Graduate degree",
}


def load_raw(refresh: bool = False) -> pd.DataFrame:
    """Return the raw BFI data, downloading it once if needed."""
    if CACHE.exists() and not refresh:
        return pd.read_csv(CACHE, index_col=0)
    import statsmodels.api as sm

    df = sm.datasets.get_rdataset("bfi", "psych").data
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(CACHE)
    return df


def reverse_score(items: pd.DataFrame, reversed_cols=REVERSED) -> pd.DataFrame:
    """Reverse-key negatively worded items on a SCALE_MIN..SCALE_MAX scale."""
    out = items.copy()
    cols = [c for c in reversed_cols if c in out.columns]
    out[cols] = (SCALE_MIN + SCALE_MAX) - out[cols]
    return out


def clean(df: pd.DataFrame, max_missing_items: int = 0) -> pd.DataFrame:
    """Keep respondents with at most `max_missing_items` missing item responses,
    reverse-score items and add readable demographic labels."""
    df = df.copy()
    n_missing = df[ITEMS].isna().sum(axis=1)
    df = df.loc[n_missing <= max_missing_items].copy()
    df[ITEMS] = reverse_score(df[ITEMS])
    df["gender_label"] = df["gender"].map({1: "Male", 2: "Female"})
    df["education_label"] = df["education"].map(EDUCATION)
    df["age_group"] = pd.cut(
        df["age"], bins=[0, 20, 30, 40, 50, 120],
        labels=["<=20", "21-30", "31-40", "41-50", "51+"],
    )
    return df


def score(df: pd.DataFrame) -> pd.DataFrame:
    """Mean trait scores (1-6) for each respondent."""
    return pd.DataFrame({t: df[cols].mean(axis=1) for t, cols in TRAITS.items()}, index=df.index)


def missingness_summary(df: pd.DataFrame) -> pd.Series:
    n_missing = df[ITEMS].isna().sum(axis=1)
    return pd.Series({
        "respondents": len(df),
        "complete_cases": int((n_missing == 0).sum()),
        "pct_complete": round(100 * (n_missing == 0).mean(), 1),
        "item_cells_missing_pct": round(100 * df[ITEMS].isna().to_numpy().mean(), 2),
    })


__all__ = [
    "TRAITS", "ITEMS", "REVERSED", "EDUCATION", "load_raw", "reverse_score",
    "clean", "score", "missingness_summary", "np",
]
