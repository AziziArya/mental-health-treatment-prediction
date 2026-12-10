"""Load, clean and encode the Mental Health Dataset (Zenodo DOI 10.5281/zenodo.11203863, CC BY 4.0)."""
from __future__ import annotations

import pandas as pd

TARGET = "treatment"            # Yes / No -> 1 / 0
FEATURES = ["Gender", "Country", "Occupation", "self_employed", "family_history", "Days_Indoors",
            "Growing_Stress", "Changes_Habits", "Mental_Health_History", "Mood_Swings", "Coping_Struggles",
            "Work_Interest", "Social_Weakness", "mental_health_interview", "care_options"]


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in ["Timestamp", TARGET] + FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df["self_employed"] = df["self_employed"].fillna("Unknown")
    return df


def answer_key(df: pd.DataFrame) -> pd.Series:
    """One string per respondent answer pattern (all features, no timestamp, no target).

    Rows with the same key are identical apart from the timestamp; they are kept together
    in train or test (group split) so the test set never contains an answer pattern seen in training.
    """
    return df[FEATURES].astype(str).agg("|".join, axis=1)


def encode(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """One-hot encode all features. Pass the training `columns` to encode new rows identically."""
    X = pd.get_dummies(df[FEATURES], dtype=int)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X


def target(df: pd.DataFrame) -> pd.Series:
    return (df[TARGET] == "Yes").astype(int)
