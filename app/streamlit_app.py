"""
streamlit_app.py — Diabetes Risk Predictor
-------------------------------------------
Run:  streamlit run app/streamlit_app.py
      (FastAPI must also be running: uvicorn api.main:app --reload --port 8000)
"""
from __future__ import annotations
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import shap
import matplotlib.pyplot as plt
import streamlit as st
from dotenv import load_dotenv

load_dotenv()   # loads .env locally; no-op on Streamlit Cloud

MODEL_DIR     = Path("models")
API_URL       = os.getenv("API_URL", "http://127.0.0.1:8000")
PREDICT_URL   = f"{API_URL.rstrip('/')}/predict"
FEATURE_NAMES: list[str] = joblib.load(MODEL_DIR / "feature_names.pkl")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Diabetes Risk Predictor", layout="wide")
st.title("Diabetes Risk Predictor")
st.caption("Based on CDC BRFSS 2015 data · XGBoost classifier · For educational use only")

# ── Sidebar: Key inputs ──────────────────────────────────────────────────────
st.sidebar.header("Patient inputs")

features: dict[str, float] = {}

BINARY_FIELDS = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex",
]
SLIDER_FIELDS = {
    "BMI":       (10.0, 60.0, 25.0, "Body Mass Index"),
    "Age":       (1.0,  13.0,  7.0, "Age group (1=18-24 … 13=80+)"),
    "GenHlth":   (1.0,   5.0,  3.0, "General health (1=Excellent … 5=Poor)"),
    "MentHlth":  (0.0,  30.0,  0.0, "Poor mental health days / month"),
    "PhysHlth":  (0.0,  30.0,  0.0, "Poor physical health days / month"),
    "Education": (1.0,   6.0,  4.0, "Education level (1=None … 6=College grad)"),
    "Income":    (1.0,   8.0,  5.0, "Income scale (1=<$10k … 8=>$75k)"),
}

st.sidebar.subheader("Continuous features")
for field, (lo, hi, default, label) in SLIDER_FIELDS.items():
    if field in FEATURE_NAMES:
        features[field] = st.sidebar.slider(label, lo, hi, default)

st.sidebar.subheader("Binary features (check if Yes)")
for field in BINARY_FIELDS:
    if field in FEATURE_NAMES:
        features[field] = 1.0 if st.sidebar.checkbox(field) else 0.0

with st.sidebar.expander("All remaining features (optional)"):
    for f in FEATURE_NAMES:
        if f not in features:
            features[f] = st.number_input(f, value=0.0, key=f"extra_{f}")

# ── Predict button ────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns([1, 1, 2])

with col1:
    predict_clicked = st.button("Predict risk", type="primary", use_container_width=True)

if predict_clicked:
    try:
        res = requests.post(PREDICT_URL, json={"features": features}, timeout=15)
        res.raise_for_status()
        out = res.json()

        prob      = out["probability"]
        risk      = out["risk_level"]
        pred      = out["prediction"]
        threshold = out.get("threshold_used", 0.5)

        # ── Result metrics ────────────────────────────────────────────────────
        risk_color = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}.get(risk, "⚪")

        with col2:
            st.metric("Risk level", f"{risk_color} {risk}")
        with col3:
            st.metric("Probability", f"{prob * 100:.1f}%",
                      help=f"Threshold used: {threshold:.2f}")

        st.progress(prob, text=f"Diabetes probability: {prob * 100:.1f}%")

        if pred == 1:
            st.warning("**High risk detected.** This is a screening tool — consult a healthcare provider.")
        else:
            st.success("**Lower risk detected.** Maintain healthy habits and regular check-ups.")

        # ── SHAP explanation for this individual prediction (NEW) ─────────────
        st.divider()
        st.subheader("Why this prediction? (SHAP explanation)")
        st.caption("Features pushing the prediction higher are shown in red; lower in blue.")

        with st.spinner("Computing SHAP values..."):
            model     = joblib.load(MODEL_DIR / "xgb_model.pkl")
            explainer = shap.TreeExplainer(model)

            row      = {f: features.get(f, 0.0) for f in FEATURE_NAMES}
            X_single = pd.DataFrame([row], columns=FEATURE_NAMES)
            shap_vals = explainer.shap_values(X_single)

            # Waterfall plot for the single prediction
            shap_exp = shap.Explanation(
                values         = shap_vals[0],
                base_values    = explainer.expected_value,
                data           = X_single.iloc[0].values,
                feature_names  = FEATURE_NAMES,
            )

            fig, ax = plt.subplots(figsize=(10, 5))
            shap.plots.waterfall(shap_exp, max_display=12, show=False)
            st.pyplot(plt.gcf(), use_container_width=True)
            plt.close()

        # ── Top contributing features (text summary) ──────────────────────────
        top_idx  = np.argsort(np.abs(shap_vals[0]))[::-1][:5]
        top_feats = [(FEATURE_NAMES[i], round(shap_vals[0][i], 4)) for i in top_idx]

        st.markdown("**Top 5 features for this prediction:**")
        for feat, val in top_feats:
            direction = "↑ increases risk" if val > 0 else "↓ decreases risk"
            st.markdown(f"- **{feat}** = `{features.get(feat, 0.0)}` → {direction} (SHAP: `{val:+.3f}`)")

    except requests.exceptions.ConnectionError:
        st.error("Cannot reach the API.")
        st.code(f"Current API_URL: {API_URL}\nSet the API_URL environment variable to your deployed backend.")
    except Exception as e:
        st.error(f"Prediction failed: {e}")