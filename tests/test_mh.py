"""Tests with a small generated CSV (the dataset itself is downloaded separately)."""
import numpy as np
import pandas as pd
import pytest

from mh_treatment.data import FEATURES, TARGET, answer_key, encode, load, target

LEVELS = {
    "Gender": ["Female", "Male"], "Country": ["United States", "Canada", "Poland"],
    "Occupation": ["Corporate", "Student", "Business", "Housewife", "Others"], "self_employed": ["No", "Yes", None],
    "family_history": ["No", "Yes"], "Days_Indoors": ["1-14 days", "Go out Every day", "15-30 days"],
    "Growing_Stress": ["Yes", "No", "Maybe"], "Changes_Habits": ["Yes", "No", "Maybe"],
    "Mental_Health_History": ["Yes", "No", "Maybe"], "Mood_Swings": ["Low", "Medium", "High"],
    "Coping_Struggles": ["No", "Yes"], "Work_Interest": ["Yes", "No", "Maybe"], "Social_Weakness": ["Yes", "No", "Maybe"],
    "mental_health_interview": ["Yes", "No", "Maybe"], "care_options": ["Yes", "No", "Not sure"],
}


@pytest.fixture
def csv(tmp_path):
    rng = np.random.default_rng(0)
    n = 80
    d = {"Timestamp": [f"8/27/2014 11:{i % 60:02d}" for i in range(n)]}
    for c, lv in LEVELS.items():
        d[c] = [lv[i] for i in rng.integers(0, len(lv), n)]
    d[TARGET] = rng.choice(["Yes", "No"], n)
    df = pd.DataFrame(d)
    df = pd.concat([df, df.iloc[:10].assign(Timestamp="9/1/2014 10:00")])   # same answers, other time
    p = tmp_path / "mh.csv"
    df.to_csv(p, index=False)
    return str(p)


def test_load_fills_self_employed(csv):
    df = load(csv)
    assert df["self_employed"].isna().sum() == 0 and "Unknown" in set(df["self_employed"])


def test_answer_key_ignores_timestamp(csv):
    df = load(csv)
    key = answer_key(df)
    assert key.iloc[80] == key.iloc[0]                    # duplicate answers, different timestamp
    assert key.nunique() <= 80


def test_encode_with_training_columns(csv):
    df = load(csv)
    X = encode(df)
    one = encode(df.iloc[[0]], list(X.columns))
    assert list(one.columns) == list(X.columns) and one.values.sum() == len(FEATURES)
    assert set(target(df).unique()) <= {0, 1}


def test_missing_column_rejected(csv, tmp_path):
    p = tmp_path / "bad.csv"
    pd.read_csv(csv).drop(columns="care_options").to_csv(p, index=False)
    with pytest.raises(ValueError, match="care_options"):
        load(str(p))


def test_predict_roundtrip(csv, tmp_path):
    import joblib
    from sklearn.linear_model import LogisticRegression

    from mh_treatment.predict import predict

    df = load(csv)
    X = encode(df)
    path = tmp_path / "m.joblib"
    joblib.dump({"model": LogisticRegression(max_iter=500).fit(X, target(df)), "columns": list(X.columns), "name": "t"}, path)
    out = predict(str(path), pd.read_csv(csv).drop(columns=[TARGET, "Timestamp"]).head(5))
    assert out["probability_treatment"].between(0, 1).all() and len(out) == 5
