"""Streamlit demo for this project. Inputs and texts come from app/inputs.json.

    streamlit run app/streamlit_app.py        (needs models/best_model.joblib — see README "Quick start")
"""
import importlib
import json
import os
import sys

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
SPEC = json.load(open(os.path.join(ROOT, "app", "inputs.json"), encoding="utf-8"))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(ROOT, "models", "best_model.joblib"))
predict = importlib.import_module(SPEC["predict_module"]).predict

st.set_page_config(page_title=SPEC["title"], page_icon=SPEC.get("icon", "📊"), layout="centered")
st.title(f'{SPEC.get("icon", "")} {SPEC["title"]}')
st.caption(SPEC["subtitle"])

if not os.path.exists(MODEL_PATH):
    st.error(f'Model not found at models/best_model.joblib. {SPEC["how_to_get_model"]}')
    st.stop()

values, cols = {}, st.columns(2)
for i, (name, spec) in enumerate(SPEC["inputs"].items()):
    box = cols[i % 2]
    label = spec.get("label", name)
    if spec["type"] == "select":
        values[name] = box.selectbox(label, spec["options"], index=spec["options"].index(spec["default"]))
    else:
        step = spec.get("step", 1.0)
        cast = int if spec.get("integer") else float
        values[name] = box.number_input(label, min_value=cast(spec["min"]), max_value=cast(spec["max"]),
                                        value=cast(spec["default"]), step=cast(step))

if st.button(SPEC.get("button", "Predict"), type="primary"):
    row = pd.DataFrame([values])
    for k, v in SPEC.get("fixed", {}).items():
        row[k] = v
    res = predict(MODEL_PATH, row).iloc[0]
    prob = float(res[SPEC["probability_column"]])
    st.metric(SPEC["probability_label"], f"{prob:.0%}")
    st.progress(min(max(prob, 0.0), 1.0))
    st.write(f'**{SPEC["prediction_label"]}:** {res[SPEC["prediction_column"]]}')
    st.caption(SPEC["disclaimer"])
