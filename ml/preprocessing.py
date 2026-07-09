"""
preprocessing.py
-----------------
Cleaning, encoding, and splitting logic for the churn dataset.

DESIGN DECISIONS (the "why"):
- Missing TotalCharges (~1.5%) is imputed with 0 for tenure==0 customers
  (brand-new customers genuinely have $0 billed) and median otherwise --
  dropping rows would throw away otherwise-informative records.
- Duplicates are dropped outright; they add no information and would let
  the same customer appear in both train and test, leaking data.
- Categorical variables are one-hot encoded (not label encoded) because
  they are nominal, not ordinal -- label encoding would impose a fake
  numeric order (e.g. "DSL" < "Fiber optic") that tree models and linear
  models would wrongly treat as meaningful.
- Numeric features are scaled with StandardScaler because Logistic
  Regression and the neural net are scale-sensitive (tree models don't
  need it but scaling doesn't hurt them either).
- Class imbalance (~28% churn) is handled with `class_weight="balanced"`
  for linear/tree models rather than SMOTE by default. SMOTE synthesizes
  interpolated points which can be risky with many categorical (one-hot)
  columns since interpolation between one-hot vectors produces nonsensical
  "0.5 of a category" rows. class_weight re-weights the loss without
  touching the data. We still provide a SMOTE option for comparison, since
  it's a common technique reviewers will expect to see discussed.
- Split is stratified 70/15/15 train/val/test: stratification keeps the
  ~28% churn rate consistent across splits; a held-out validation set lets
  us tune models without ever touching the test set (avoiding optimistic
  bias in the final reported metrics).
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
ID_COL = "customerID"
TARGET_COL = "Churn"


def load_raw_data(csv_path: str = None) -> pd.DataFrame:
    csv_path = csv_path or (ROOT / "data" / "raw" / "telco_churn.csv")
    return pd.read_csv(csv_path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates and impute missing values.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe (duplicates removed, missing values imputed).
    """
    df = df.drop_duplicates().copy()

    # TotalCharges: 0 for brand-new customers, else median imputation
    if "TotalCharges" in df.columns:
        median_total = df["TotalCharges"].median()
        mask_new = df["tenure"] == 0
        df.loc[mask_new & df["TotalCharges"].isna(), "TotalCharges"] = 0.0
        df["TotalCharges"] = df["TotalCharges"].fillna(median_total)

    # Outlier handling: cap MonthlyCharges/TotalCharges at 1st/99th percentile
    # (winsorizing) rather than dropping rows -- churn data is expensive to
    # collect and extreme-but-real customers are still informative.
    for col in ["MonthlyCharges", "TotalCharges"]:
        if col in df.columns:
            lower, upper = df[col].quantile([0.01, 0.99])
            df[col] = df[col].clip(lower, upper)

    return df.reset_index(drop=True)


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[TARGET_COL] = (df[TARGET_COL] == "Yes").astype(int)
    return df


def one_hot_encode(df: pd.DataFrame, categorical_cols: list) -> pd.DataFrame:
    """One-hot encode nominal categorical columns (drop_first to avoid
    perfect multicollinearity / the dummy variable trap)."""
    return pd.get_dummies(df, columns=categorical_cols, drop_first=True)


def get_categorical_columns(df: pd.DataFrame) -> list:
    exclude = {ID_COL, TARGET_COL}
    return [c for c in df.columns if df[c].dtype == "object" and c not in exclude]


def scale_numeric(
    X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame, numeric_cols: list
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Fit StandardScaler on train only, apply to val/test (no leakage)."""
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_val[numeric_cols] = scaler.transform(X_val[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])
    return X_train, X_val, X_test, scaler


def split_data(
    df: pd.DataFrame, target_col: str = TARGET_COL, random_state: int = 42
):
    """70/15/15 stratified split into train/val/test."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def apply_smote(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42):
    """Optional oversampling with SMOTE (used for comparison in the notebook,
    not the default training path -- see module docstring)."""
    from imblearn.over_sampling import SMOTE

    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    return X_res, y_res


def full_preprocessing_pipeline(csv_path: str = None, use_engineered_features: bool = True):
    """End-to-end: load -> clean -> engineer -> encode -> split -> scale.

    Returns a dict with train/val/test splits (scaled + unscaled feature
    names) plus the fitted scaler, ready for model training.
    """
    df = load_raw_data(csv_path)
    df = clean_data(df)

    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    if use_engineered_features:
        from feature_engineering import engineer_features
        df = engineer_features(df)
        numeric_cols += ["num_services", "charges_per_service", "avg_monthly_spend", "spend_delta"]
        df["tenure_bucket"] = df["tenure_bucket"].astype(str)  # so get_dummies picks it up

    df = encode_target(df)

    cat_cols = get_categorical_columns(df)
    df = one_hot_encode(df, cat_cols)
    df = df.drop(columns=[ID_COL])

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    X_train_s, X_val_s, X_test_s, scaler = scale_numeric(X_train, X_val, X_test, numeric_cols)

    return {
        "X_train": X_train_s, "X_val": X_val_s, "X_test": X_test_s,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "X_train_unscaled": X_train, "scaler": scaler,
        "feature_names": list(X_train_s.columns),
    }


if __name__ == "__main__":
    result = full_preprocessing_pipeline()
    print(f"Train: {result['X_train'].shape}, Val: {result['X_val'].shape}, Test: {result['X_test'].shape}")
    print(f"Churn rate — train: {result['y_train'].mean():.2%}, val: {result['y_val'].mean():.2%}, test: {result['y_test'].mean():.2%}")
    print(f"Feature count after encoding: {len(result['feature_names'])}")
