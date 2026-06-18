from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path("models/wine_quality_model.joblib")


st.set_page_config(
    page_title="Wine Quality Predictor",
    page_icon="🍷",
    layout="wide",
)

st.title("🍷 Wine Quality Predictor")
st.write(
    "Enter the chemical properties of a red wine sample and the machine-learning "
    "model will estimate its quality score."
)


def ensure_model() -> None:
    if MODEL_PATH.exists():
        return

    with st.spinner("The model has not been trained yet. Training it now..."):
        result = subprocess.run(
            [sys.executable, "train.py"],
            capture_output=True,
            text=True,
        )

    if result.returncode != 0:
        st.error("Model training failed.")
        st.code(result.stdout + "\n" + result.stderr)
        st.stop()


@st.cache_resource
def load_model_bundle() -> dict:
    return joblib.load(MODEL_PATH)


ensure_model()
bundle = load_model_bundle()
model = bundle["model"]
features = bundle["features"]
medians = bundle["feature_median"]
mins = bundle["feature_min"]
maxs = bundle["feature_max"]
metrics = bundle["metrics"]

with st.sidebar:
    st.header("Model Information")
    st.metric("Dataset rows", metrics["rows"])
    st.metric("MAE", metrics["mae"])
    st.metric("R² score", metrics["r2_score"])
    st.caption("Dataset: UCI Wine Quality — red wine subset")

col1, col2 = st.columns(2)

values = {}

with col1:
    values["fixed acidity"] = st.number_input(
        "Fixed acidity",
        min_value=float(mins["fixed acidity"]),
        max_value=float(maxs["fixed acidity"]),
        value=float(medians["fixed acidity"]),
        step=0.1,
    )
    values["volatile acidity"] = st.number_input(
        "Volatile acidity",
        min_value=float(mins["volatile acidity"]),
        max_value=float(maxs["volatile acidity"]),
        value=float(medians["volatile acidity"]),
        step=0.01,
    )
    values["citric acid"] = st.number_input(
        "Citric acid",
        min_value=float(mins["citric acid"]),
        max_value=float(maxs["citric acid"]),
        value=float(medians["citric acid"]),
        step=0.01,
    )
    values["residual sugar"] = st.number_input(
        "Residual sugar",
        min_value=float(mins["residual sugar"]),
        max_value=float(maxs["residual sugar"]),
        value=float(medians["residual sugar"]),
        step=0.1,
    )
    values["chlorides"] = st.number_input(
        "Chlorides",
        min_value=float(mins["chlorides"]),
        max_value=float(maxs["chlorides"]),
        value=float(medians["chlorides"]),
        step=0.001,
        format="%.3f",
    )
    values["free sulfur dioxide"] = st.number_input(
        "Free sulfur dioxide",
        min_value=float(mins["free sulfur dioxide"]),
        max_value=float(maxs["free sulfur dioxide"]),
        value=float(medians["free sulfur dioxide"]),
        step=1.0,
    )

with col2:
    values["total sulfur dioxide"] = st.number_input(
        "Total sulfur dioxide",
        min_value=float(mins["total sulfur dioxide"]),
        max_value=float(maxs["total sulfur dioxide"]),
        value=float(medians["total sulfur dioxide"]),
        step=1.0,
    )
    values["density"] = st.number_input(
        "Density",
        min_value=float(mins["density"]),
        max_value=float(maxs["density"]),
        value=float(medians["density"]),
        step=0.0001,
        format="%.4f",
    )
    values["pH"] = st.number_input(
        "pH",
        min_value=float(mins["pH"]),
        max_value=float(maxs["pH"]),
        value=float(medians["pH"]),
        step=0.01,
    )
    values["sulphates"] = st.number_input(
        "Sulphates",
        min_value=float(mins["sulphates"]),
        max_value=float(maxs["sulphates"]),
        value=float(medians["sulphates"]),
        step=0.01,
    )
    values["alcohol"] = st.number_input(
        "Alcohol percentage",
        min_value=float(mins["alcohol"]),
        max_value=float(maxs["alcohol"]),
        value=float(medians["alcohol"]),
        step=0.1,
    )

if st.button("Predict wine quality", type="primary", use_container_width=True):
    input_df = pd.DataFrame([[values[name] for name in features]], columns=features)
    prediction = float(model.predict(input_df)[0])

    rounded = round(prediction, 2)

    st.subheader("Prediction Result")
    st.metric("Estimated quality score", rounded)

    if prediction >= 7:
        st.success("This wine is predicted to be high quality.")
    elif prediction >= 5:
        st.info("This wine is predicted to have average quality.")
    else:
        st.warning("This wine is predicted to have relatively low quality.")

st.divider()
st.caption(
    "Educational demonstration only. The prediction is based on patterns in the "
    "UCI red-wine dataset."
)
