"""
baseline.py — Baseline model comparison
----------------------------------------
Trains a DummyClassifier and LogisticRegression on the same splits
used by XGBoost so results are directly comparable.

Outputs a markdown-formatted comparison table to reports/baseline_comparison.md

Usage:
    python src/baseline.py
"""
from __future__ import annotations
from pathlib import Path
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report

PROC_DIR    = Path("data/processed")
MODEL_DIR   = Path("models")
REPORTS_DIR = Path("reports")


def evaluate(name: str, y_true, y_prob, threshold: float):
    y_pred  = (y_prob >= threshold).astype(int)
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc  = average_precision_score(y_true, y_prob)
    report  = classification_report(y_true, y_pred, target_names=["No Diabetes", "Diabetes"], output_dict=True)

    return {
        "Model":       name,
        "ROC-AUC":     round(roc_auc, 4),
        "PR-AUC":      round(pr_auc, 4),
        "Recall (DM)": round(report["Diabetes"]["recall"], 3),
        "Precision (DM)": round(report["Diabetes"]["precision"], 3),
        "F1 (DM)":     round(report["Diabetes"]["f1-score"], 3),
        "Accuracy":    round(report["accuracy"], 3),
    }


def main():
    X_train = pd.read_csv(PROC_DIR / "X_train.csv")
    X_test  = pd.read_csv(PROC_DIR / "X_test.csv")
    y_train = pd.read_csv(PROC_DIR / "y_train.csv").iloc[:, 0].astype(int)
    y_test  = pd.read_csv(PROC_DIR / "y_test.csv").iloc[:, 0].astype(int)

    threshold = joblib.load(MODEL_DIR / "threshold.pkl")
    results   = []

    # ── 1. Dummy (stratified) ────────────────────────────────────────────────
    dummy = DummyClassifier(strategy="stratified", random_state=42)
    dummy.fit(X_train, y_train)
    results.append(evaluate("Dummy (stratified)", y_test,
                             dummy.predict_proba(X_test)[:, 1], threshold=0.5))

    # ── 2. Logistic Regression ───────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()

    lr = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    lr.fit(X_train_sc, y_train)
    results.append(evaluate("Logistic Regression", y_test,
                             lr.predict_proba(X_test_sc)[:, 1], threshold=threshold))

    # ── 3. XGBoost (trained model) ───────────────────────────────────────────
    xgb = joblib.load(MODEL_DIR / "xgb_model.pkl")
    results.append(evaluate("XGBoost (tuned)", y_test,
                             xgb.predict_proba(X_test)[:, 1], threshold=threshold))

    # ── Print & save ─────────────────────────────────────────────────────────
    df = pd.DataFrame(results)
    print("\nBaseline Comparison\n" + "="*60)
    print(df.to_string(index=False))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Markdown table
    md_lines = ["# Baseline Comparison\n",
                f"Threshold applied: `{threshold:.2f}` (tuned for recall >= 0.72)\n",
                df.to_markdown(index=False)]
    (REPORTS_DIR / "baseline_comparison.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nSaved → reports/baseline_comparison.md")


if __name__ == "__main__":
    main()