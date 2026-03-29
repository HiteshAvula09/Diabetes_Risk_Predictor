from __future__ import annotations
from pathlib import Path
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

PROC_DIR = Path("data/processed")
MODEL_DIR = Path("models")
REPORTS_DIR = Path("reports")


def main():
    X_test = pd.read_csv(PROC_DIR / "X_test.csv")
    model = joblib.load(MODEL_DIR / "xgb_model.pkl")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Global importance bar
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    plt.savefig(REPORTS_DIR / "shap_global_bar.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Beeswarm
    shap.summary_plot(shap_values, X_test, show=False)
    plt.savefig(REPORTS_DIR / "shap_beeswarm.png", dpi=200, bbox_inches="tight")
    plt.close()

    print("Saved SHAP plots to reports/")

    # Example single row probability
    idx = 42 if len(X_test) > 42 else 0
    prob = model.predict_proba(X_test.iloc[[idx]])[0][1]
    print(f"Example idx={idx} probability={prob:.4f}")


if __name__ == "__main__":
    main()