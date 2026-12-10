"""Predict the probability of seeking mental-health treatment for survey rows in a CSV.

    python -m mh_treatment.predict --model models/best_model.joblib --csv answers.csv
"""
from __future__ import annotations

import argparse

import joblib
import pandas as pd

from .data import FEATURES, encode


def predict(model_path: str, answers: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURES if c not in answers.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    bundle = joblib.load(model_path)
    rows = answers.copy()
    rows["self_employed"] = rows["self_employed"].fillna("Unknown")
    out = answers.copy()
    out["probability_treatment"] = bundle["model"].predict_proba(encode(rows, bundle["columns"]))[:, 1]
    out["prediction"] = (out["probability_treatment"] >= 0.5).map({True: "Yes", False: "No"})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Predict mental-health treatment (educational model, not for diagnosis)")
    p.add_argument("--model", default="models/best_model.joblib")
    p.add_argument("--csv", required=True)
    p.add_argument("--out")
    a = p.parse_args(argv)
    res = predict(a.model, pd.read_csv(a.csv))
    print(res[["Gender", "family_history", "care_options", "probability_treatment", "prediction"]].round(3).to_string(index=False))
    if a.out:
        res.to_csv(a.out, index=False)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
