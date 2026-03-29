# Diabetes Risk Predictor

End-to-end machine learning system that predicts diabetes risk from CDC BRFSS 2015 health survey data. Covers the full ML lifecycle: preprocessing → training → evaluation → explainability → REST API → interactive UI.

---

## Results

| Model | ROC-AUC | PR-AUC | Diabetes Recall | Diabetes Precision |
|---|---|---|---|---|
| Dummy (stratified) | ~0.50 | ~0.14 | ~0.14 | ~0.14 |
| Logistic Regression | ~0.79 | ~0.42 | 0.71 | 0.35 |
| **XGBoost (tuned)** | **0.824** | **~0.52** | **0.73** | **0.33** |

> PR-AUC is the primary metric for this task because the dataset is class-imbalanced (~86% non-diabetic). ROC-AUC alone is optimistic in this setting.

Threshold was selected on the validation set to target **recall ≥ 0.72** (minimising missed diabetics at the cost of more false positives — clinically appropriate for a screening tool).

---

## Tech stack

| Layer | Library |
|---|---|
| ML model | XGBoost 2.1 |
| HPO | Optuna |
| Imbalance | `scale_pos_weight` (ratio-derived) |
| Explainability | SHAP (global bar, beeswarm, per-patient waterfall) |
| API | FastAPI + Pydantic |
| UI | Streamlit |
| Serving | Uvicorn |
| Containerisation | Docker |

---

## Project structure

```
Diabetes_Prediction/
├── api/
│   └── main.py               # FastAPI app (loads threshold.pkl)
├── app/
│   └── streamlit_app.py      # Streamlit UI with SHAP waterfall
├── data/
│   ├── raw/                  # Place the raw CSV here
│   └── processed/            # Auto-generated splits
├── models/
│   ├── xgb_model.pkl
│   ├── threshold.pkl         # Tuned classification threshold
│   ├── feature_names.pkl
│   └── best_params.json      # Optuna best params (after running hpo.py)
├── notebooks/
├── reports/
│   ├── curves_xgb.png        # ROC + PR curves
│   ├── shap_global_bar.png
│   ├── shap_beeswarm.png
│   ├── metrics.txt
│   └── baseline_comparison.md
├── src/
│   ├── data_preprocessing.py # Cleaning + train/val/test split
│   ├── train.py              # XGBoost training + threshold selection
│   ├── hpo.py                # Optuna hyperparameter search
│   ├── baseline.py           # Logistic regression + dummy comparison
│   ├── evaluate.py           # Test-set evaluation (uses saved threshold)
│   ├── explain.py            # SHAP global plots
│   ├── features.py           # Save feature_names.pkl
│   └── predict.py            # CLI prediction
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Get the data

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) and place the CSV at:
```
data/raw/diabetes_binary_health_indicators_BRFSS2015.csv
```

### 2. Install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the pipeline

```bash
# Step 1 — Preprocess (no more hardcoded paths!)
python src/data_preprocessing.py --input data/raw/diabetes_binary_health_indicators_BRFSS2015.csv

# Step 2 (optional but recommended) — Hyperparameter search (~15 min)
python src/hpo.py --trials 50

# Step 3 — Train XGBoost (auto-loads Optuna params if available)
python src/train.py

# Step 4 — Baseline comparison
python src/baseline.py

# Step 5 — Evaluate on test set
python src/evaluate.py

# Step 6 — SHAP global plots
python src/explain.py
```

### 4. Launch the API + UI

```bash
# Terminal 1 — FastAPI
uvicorn api.main:app --reload --port 8000

# Terminal 2 — Streamlit
streamlit run app/streamlit_app.py
```

Open: http://localhost:8501

---

## Example API call

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "BMI": 32.0,
      "HighBP": 1.0,
      "HighChol": 1.0,
      "Smoker": 1.0,
      "PhysActivity": 0.0,
      "Age": 10.0,
      "GenHlth": 4.0,
      "Income": 3.0,
      "Education": 3.0
    }
  }'
```

Response:
```json
{
  "probability": 0.681234,
  "prediction": 1,
  "risk_level": "High",
  "threshold_used": 0.31
}
```

```python
import requests

resp = requests.post("http://localhost:8000/predict", json={
    "features": {"BMI": 32.0, "HighBP": 1.0, "HighChol": 1.0, "Age": 10.0}
})
print(resp.json())
```

---

## Key design decisions

**Why `scale_pos_weight` instead of SMOTE?**
SMOTE synthesises new minority samples while `scale_pos_weight` adjusts the loss function. Using both simultaneously double-corrects imbalance and typically hurts precision. We set `scale_pos_weight = n_negative / n_positive` (derived from the training split) and skip SMOTE.

**Why a custom threshold?**
The default 0.5 threshold optimises accuracy, not clinical utility. For a screening tool, missing a diabetic (false negative) is worse than a false alarm (false positive). We select the lowest threshold on the validation precision-recall curve that achieves recall ≥ 0.72 on the positive class.

**Why PR-AUC alongside ROC-AUC?**
ROC-AUC is insensitive to class imbalance. PR-AUC directly measures the model's ability to rank positive cases and is the appropriate primary metric here.

---

## Dataset

**Source:** [CDC BRFSS 2015](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)  
**Size:** ~253,000 respondents · 21 health features  
**Class balance:** ~86% non-diabetic / ~14% diabetic