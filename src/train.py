from __future__ import annotations
from pathlib import Path
import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
)

PROC_DIR  = Path("data/processed")
MODEL_DIR = Path("models")


def main():
    X_train = pd.read_csv(PROC_DIR / "X_train.csv")
    X_val   = pd.read_csv(PROC_DIR / "X_val.csv")
    y_train = pd.read_csv(PROC_DIR / "y_train.csv").iloc[:, 0].astype(int)
    y_val   = pd.read_csv(PROC_DIR / "y_val.csv").iloc[:, 0].astype(int)

    print(f"Train class counts : {y_train.value_counts().to_dict()}")
    print(f"Val   class counts : {y_val.value_counts().to_dict()}")

    n_neg     = (y_train == 0).sum()
    n_pos     = (y_train == 1).sum()
    scale_pos = round(n_neg / n_pos, 3)
    print(f"\nAuto scale_pos_weight = {scale_pos}  (n_neg={n_neg} / n_pos={n_pos})")

    model = XGBClassifier(
        n_estimators=1500,
        learning_rate=0.02,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos,
        eval_metric="auc",
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    print(f"\nBest iteration: {model.best_iteration}")

    # ── Evaluation ──────────────────────────────────────────────────────────
    val_prob = model.predict_proba(X_val)[:, 1]
    val_roc  = roc_auc_score(y_val, val_prob)
    val_pr   = average_precision_score(y_val, val_prob)
    print(f"\nValidation ROC-AUC : {val_roc:.4f}")
    print(f"Validation PR-AUC  : {val_pr:.4f}")

    # ── Threshold selection (IMPROVED) ──────────────────────────────────────
    # Old approach: break at the FIRST threshold where recall >= 0.72.
    #   Problem: that point may have poor precision/F1 — we just got lucky
    #   or unlucky depending on where the curve happened to land.
    #
    # New approach: scan ALL thresholds that satisfy recall >= 0.72 (the
    #   clinical floor — missing a diabetic is unacceptable) and pick the
    #   one with the HIGHEST F1 within that safe zone.
    #   This is strictly better: same recall guarantee, best possible F1.
    # ────────────────────────────────────────────────────────────────────────
    RECALL_FLOOR = 0.72

    prec_arr, rec_arr, thresholds = precision_recall_curve(y_val, val_prob)

    best_threshold = 0.5    # fallback if no threshold meets the floor
    best_f1        = 0.0
    best_p         = 0.0
    best_r         = 0.0

    for p, r, t in zip(prec_arr, rec_arr, thresholds):
        if r < RECALL_FLOOR:
            continue        # must meet clinical recall minimum
        f1 = 2 * p * r / (p + r + 1e-9)
        if f1 > best_f1:
            best_f1        = f1
            best_threshold = t
            best_p         = p
            best_r         = r

    print(f"\nBest threshold : {best_threshold:.3f}")
    print(f"  Recall       : {best_r:.3f}  (floor >= {RECALL_FLOOR})")
    print(f"  Precision    : {best_p:.3f}")
    print(f"  F1           : {best_f1:.3f}")

    val_pred = (val_prob >= best_threshold).astype(int)

    print(f"\nClassification Report (threshold={best_threshold:.3f}):")
    print(classification_report(y_val, val_pred, target_names=["No Diabetes", "Diabetes"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_val, val_pred))

    # ── Save ────────────────────────────────────────────────────────────────
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model,                    MODEL_DIR / "xgb_model.pkl")
    joblib.dump(best_threshold,           MODEL_DIR / "threshold.pkl")
    joblib.dump(X_train.columns.tolist(), MODEL_DIR / "feature_names.pkl")

    print(f"\nSaved models/xgb_model.pkl")
    print(f"Saved models/threshold.pkl  (value: {best_threshold:.3f})")
    print(f"Saved models/feature_names.pkl  ({len(X_train.columns)} features)")


if __name__ == "__main__":
    main()