from __future__ import annotations
from typing import Dict, List
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_DIR = Path("models")

app = FastAPI(title="Diabetes Prediction API", version="1.1")

# ── Load model artefacts at startup ─────────────────────────────────────────
model         = joblib.load(MODEL_DIR / "xgb_model.pkl")
feature_names: List[str] = joblib.load(MODEL_DIR / "feature_names.pkl")

# BUG FIX: load the threshold that was tuned during training instead of hardcoding 0.5
threshold: float = joblib.load(MODEL_DIR / "threshold.pkl")


# ── Schemas ─────────────────────────────────────────────────────────────────
class PatientFeatures(BaseModel):
    features: Dict[str, float] = Field(
        ...,
        description="Feature name → value. Missing features default to 0.0.",
        example={"BMI": 28.5, "HighBP": 1.0, "HighChol": 1.0, "Age": 9.0},
    )


class PredictionResponse(BaseModel):
    probability: float
    prediction:  int
    risk_level:  str
    threshold_used: float


# ── Helpers ──────────────────────────────────────────────────────────────────
def risk_level(prob: float) -> str:
    if prob > 0.70:
        return "High"
    if prob > 0.40:
        return "Medium"
    return "Low"


# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok",
        "n_features": len(feature_names),
        "threshold": round(threshold, 4),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PatientFeatures):
    # Build row in exact feature order expected by the model
    row = {f: payload.features.get(f, 0.0) for f in feature_names}
    X   = pd.DataFrame([row], columns=feature_names)

    try:
        prob = float(model.predict_proba(X)[0][1])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {e}")

    pred = int(prob >= threshold)   # ← uses saved threshold, not 0.5

    return PredictionResponse(
        probability=round(prob, 6),
        prediction=pred,
        risk_level=risk_level(prob),
        threshold_used=round(threshold, 4),
    )