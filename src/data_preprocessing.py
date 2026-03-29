from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

OUT_DIR    = Path("data/processed")
TARGET_COL = "Diabetes_binary"


def load_raw(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    print(f"Raw shape: {df.shape}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Replace sentinel -1 with NA
    df = df.replace(-1, pd.NA)

    for c in df.columns:
        if df[c].isna().any():
            if pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].fillna(df[c].median())
            else:
                df[c] = df[c].fillna(df[c].mode().iloc[0])

    df[TARGET_COL] = df[TARGET_COL].astype(int)

    print(f"Missing values after cleaning: {int(df.isna().sum().sum())}")
    print("Class distribution:\n", df[TARGET_COL].value_counts(normalize=True).round(3))
    return df


def split(df: pd.DataFrame, seed: int = 42):
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=seed, stratify=y_train
    )

    print(f"\nSplit sizes — train: {len(y_train):,} | val: {len(y_val):,} | test: {len(y_test):,}")

    # ── NOTE ON CLASS IMBALANCE ─────────────────────────────────────────────
    # We deliberately do NOT apply SMOTE here.
    # XGBoost's scale_pos_weight in train.py handles imbalance natively and
    # is more consistent with what the model sees at inference time.
    # Using BOTH SMOTE + scale_pos_weight would double-correct and hurt precision.
    # ────────────────────────────────────────────────────────────────────────
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    ratio = round(n_neg / n_pos, 2)
    print(f"Recommended scale_pos_weight for train.py: {ratio}  (neg/pos = {n_neg}/{n_pos})")

    return X_train, X_val, X_test, y_train, y_val, y_test


def save_splits(X_train, X_val, X_test, y_train, y_val, y_test):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(OUT_DIR / "X_train.csv", index=False)
    X_val.to_csv(OUT_DIR / "X_val.csv",   index=False)
    X_test.to_csv(OUT_DIR / "X_test.csv",  index=False)
    y_train.to_csv(OUT_DIR / "y_train.csv", index=False, header=True)
    y_val.to_csv(OUT_DIR / "y_val.csv",   index=False, header=True)
    y_test.to_csv(OUT_DIR / "y_test.csv",  index=False, header=True)
    print(f"\nSaved processed splits → {OUT_DIR}/")


def main():
    # ── BUG FIX: no more hardcoded absolute path ────────────────────────────
    parser = argparse.ArgumentParser(description="Preprocess BRFSS diabetes dataset")
    parser.add_argument(
        "--input", "-i",
        type=Path,
        required=True,
        help="Path to the raw CSV, e.g. data/raw/diabetes_binary_health_indicators_BRFSS2015.csv",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    df = load_raw(args.input)
    df = clean(df)
    splits = split(df, seed=args.seed)
    save_splits(*splits)


if __name__ == "__main__":
    main()
    # Usage:
    #   python src/data_preprocessing.py --input data/raw/diabetes_binary_health_indicators_BRFSS2015.csv