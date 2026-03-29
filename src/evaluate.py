from __future__ import annotations
from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

PROC_DIR = Path("data/processed")
MODEL_DIR = Path("models")
REPORTS_DIR = Path("reports")


def main():
    X_test = pd.read_csv(PROC_DIR / "X_test.csv")
    y_test = pd.read_csv(PROC_DIR / "y_test.csv").iloc[:, 0].astype(int)

    model = joblib.load(MODEL_DIR / "xgb_model.pkl")

    # ── BUG FIX: load the threshold that was tuned during training ──────────
    threshold = joblib.load(MODEL_DIR / "threshold.pkl")
    print(f"Using saved threshold: {threshold:.2f}")

    y_prob = model.predict_proba(X_test)[:, 1]

    # Apply the same threshold used at train time
    y_pred = (y_prob >= threshold).astype(int)

    # ── Metrics ─────────────────────────────────────────────────────────────
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc  = average_precision_score(y_test, y_prob)   # more honest on imbalanced data

    print(f"\nROC-AUC  : {roc_auc:.4f}")
    print(f"PR-AUC   : {pr_auc:.4f}  (precision-recall area — key metric for imbalanced classes)")
    print(f"\nClassification report (threshold={threshold:.2f}):\n",
          classification_report(y_test, y_pred, target_names=["No Diabetes", "Diabetes"]))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix:\n", cm)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # ROC curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=axes[0])
    axes[0].set_title("ROC Curve — XGBoost")

    # Precision-Recall curve  (new)
    PrecisionRecallDisplay.from_predictions(y_test, y_prob, ax=axes[1])
    axes[1].set_title("Precision-Recall Curve — XGBoost")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "curves_xgb.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Save metrics summary
    report_text = (
        f"Threshold : {threshold:.2f}\n"
        f"ROC-AUC   : {roc_auc:.4f}\n"
        f"PR-AUC    : {pr_auc:.4f}\n\n"
        f"{classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes'])}\n\n"
        f"Confusion Matrix:\n{cm}\n"
    )
    (REPORTS_DIR / "metrics.txt").write_text(report_text)
    print("\nSaved reports/curves_xgb.png and reports/metrics.txt")


if __name__ == "__main__":
    main()