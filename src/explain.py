"""
explain.py — Global SHAP explainability plots
----------------------------------------------
Generates two global SHAP plots saved to reports/:
  - shap_global_bar.png   : mean absolute SHAP value per feature (importance ranking)
  - shap_beeswarm.png     : distribution of SHAP values per feature (direction + magnitude)

Usage:
    python src/explain.py
"""
from __future__ import annotations
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap

PROC_DIR    = Path("data/processed")
MODEL_DIR   = Path("models")
REPORTS_DIR = Path("reports")


def main():
    print("Loading model and test data...")
    X_test = pd.read_csv(PROC_DIR / "X_test.csv")
    model  = joblib.load(MODEL_DIR / "xgb_model.pkl")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Computing SHAP values (this may take a minute on large test sets)...")
    explainer  = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # ── 1. Global bar chart — mean |SHAP| per feature ───────────────────────
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    plt.title("Feature Importance (mean |SHAP value|)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_global_bar.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved reports/shap_global_bar.png")

    # ── 2. Beeswarm — direction + magnitude of every sample ─────────────────
    shap.summary_plot(shap_values, X_test, show=False)
    plt.title("SHAP Beeswarm — Feature Impact Direction & Magnitude")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_beeswarm.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved reports/shap_beeswarm.png")

    # ── 3. Print top 10 features by mean |SHAP| ─────────────────────────────
    import numpy as np
    mean_abs = pd.Series(
        np.abs(shap_values).mean(axis=0),
        index=X_test.columns,
    ).sort_values(ascending=False)

    print("\nTop 10 features by mean |SHAP value|:")
    print(mean_abs.head(10).round(4).to_string())

    # Example single-row explanation (row index 42)
    idx  = 42 if len(X_test) > 42 else 0
    prob = model.predict_proba(X_test.iloc[[idx]])[0][1]
    print(f"\nExample row {idx} — predicted probability: {prob:.4f}")


if __name__ == "__main__":
    main()