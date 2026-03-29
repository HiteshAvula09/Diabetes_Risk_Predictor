"""
hpo.py — Hyperparameter optimisation with Optuna
-------------------------------------------------
Searches the XGBoost parameter space using the validation AUC as the
objective. Runs 50 trials by default (~10-20 min on a laptop).

Usage:
    python src/hpo.py                  # 50 trials, saves best params
    python src/hpo.py --trials 100     # more thorough search
    python src/hpo.py --trials 20      # quick sanity check

After running, the best params are printed and saved to models/best_params.json.
Then re-run train.py (it will auto-load best_params.json if present).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import joblib
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)   # suppress per-trial noise

PROC_DIR  = Path("data/processed")
MODEL_DIR = Path("models")


def load_data():
    X_train = pd.read_csv(PROC_DIR / "X_train.csv")
    X_val   = pd.read_csv(PROC_DIR / "X_val.csv")
    y_train = pd.read_csv(PROC_DIR / "y_train.csv").iloc[:, 0].astype(int)
    y_val   = pd.read_csv(PROC_DIR / "y_val.csv").iloc[:, 0].astype(int)
    return X_train, X_val, y_train, y_val


def objective(trial, X_train, X_val, y_train, y_val, scale_pos):
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 300, 1500),
        "learning_rate":     trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
        "max_depth":         trial.suggest_int("max_depth", 3, 8),
        "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight":  trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "gamma":             trial.suggest_float("gamma", 0.0, 5.0),
        "scale_pos_weight":  scale_pos,
        "eval_metric":       "auc",
        "early_stopping_rounds": 30,
        "random_state":      42,
        "n_jobs":            -1,
    }

    model = XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    val_prob = model.predict_proba(X_val)[:, 1]
    return roc_auc_score(y_val, val_prob)


def main():
    parser = argparse.ArgumentParser(description="Optuna HPO for XGBoost diabetes model")
    parser.add_argument("--trials", type=int, default=50, help="Number of Optuna trials")
    parser.add_argument("--seed",   type=int, default=42)
    args = parser.parse_args()

    print(f"Loading data from {PROC_DIR}/ ...")
    X_train, X_val, y_train, y_val = load_data()

    n_neg      = (y_train == 0).sum()
    n_pos      = (y_train == 1).sum()
    scale_pos  = round(n_neg / n_pos, 3)
    print(f"scale_pos_weight = {scale_pos}  (computed from class ratio)")
    print(f"Running {args.trials} Optuna trials — this may take a while...\n")

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study   = optuna.create_study(direction="maximize", sampler=sampler)

    study.optimize(
        lambda trial: objective(trial, X_train, X_val, y_train, y_val, scale_pos),
        n_trials=args.trials,
        show_progress_bar=True,
    )

    best = study.best_trial
    print(f"\n{'='*50}")
    print(f"Best ROC-AUC : {best.value:.4f}")
    print(f"Best params  : {best.params}")

    # Save best params so train.py can load them
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODEL_DIR / "best_params.json"
    with open(out_path, "w") as f:
        json.dump(best.params, f, indent=2)
    print(f"\nSaved best params → {out_path}")
    print("Now re-run:  python src/train.py  (it will load best_params.json automatically)")


if __name__ == "__main__":
    main()