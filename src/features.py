from __future__ import annotations
from pathlib import Path
import joblib
import pandas as pd

PROC_DIR = Path("data/processed")
MODEL_DIR = Path("models")


def main():
    X_train = pd.read_csv(PROC_DIR / "X_train.csv")
    cols = X_train.columns.tolist()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(cols, MODEL_DIR / "feature_names.pkl")

    print("Saved feature_names.pkl with", len(cols), "features.")


if __name__ == "__main__":
    main()