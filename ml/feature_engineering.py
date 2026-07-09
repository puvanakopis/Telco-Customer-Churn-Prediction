"""
feature_engineering.py
-----------------------
Derived features that encode domain knowledge a raw column can't capture
on its own, plus a quick feature-importance check to sanity-test them
before committing to the full modeling pipeline.

NEW FEATURES (and why):
1. tenure_bucket        - Churn risk is highly non-linear in tenure (see EDA:
                           <=6mo churns at 55%, 48+mo at 12%). Bucketing lets
                           linear models capture that non-linearity directly
                           instead of relying on a single linear coefficient.
2. charges_per_service   - Two customers paying $80/month are very different
                           if one has 6 services and the other has 2 -- the
                           second is paying a lot for little, a known churn
                           risk. This ratio isolates "value for money".
3. avg_monthly_spend     - TotalCharges / tenure approximates a customer's
                           realized average spend, which can diverge from
                           current MonthlyCharges if pricing changed --
                           a proxy for recent price increases (a common
                           churn trigger) when avg_monthly_spend << current
                           MonthlyCharges.
4. num_services          - simple count of subscribed add-on services, used
                           directly (and as the denominator for #2) since
                           more add-ons generally signal a more "locked in"
                           customer relationship.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]


def add_tenure_bucket(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    bins = [-1, 6, 12, 24, 48, np.inf]
    labels = ["0-6mo", "7-12mo", "13-24mo", "25-48mo", "49mo+"]
    df["tenure_bucket"] = pd.cut(df["tenure"], bins=bins, labels=labels)
    return df


def add_num_services(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    present_cols = [c for c in SERVICE_COLS if c in df.columns]
    df["num_services"] = (df[present_cols] == "Yes").sum(axis=1)
    return df


def add_charges_per_service(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "num_services" not in df.columns:
        df = add_num_services(df)
    df["charges_per_service"] = df["MonthlyCharges"] / df["num_services"].replace(0, 1)
    return df


def add_avg_monthly_spend(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    safe_tenure = df["tenure"].replace(0, 1)
    df["avg_monthly_spend"] = df["TotalCharges"] / safe_tenure
    df["spend_delta"] = df["MonthlyCharges"] - df["avg_monthly_spend"]
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all engineered features in sequence."""
    df = add_num_services(df)
    df = add_tenure_bucket(df)
    df = add_charges_per_service(df)
    df = add_avg_monthly_spend(df)
    return df


def quick_importance_check(df: pd.DataFrame, target_col: str = "Churn") -> pd.Series:
    """Fit a fast RandomForest to sanity-check that engineered features
    carry real signal before committing to the full pipeline."""
    from sklearn.ensemble import RandomForestClassifier

    tmp = df.copy()
    tmp[target_col] = (tmp[target_col] == "Yes").astype(int) if tmp[target_col].dtype == object else tmp[target_col]
    cat_cols = [c for c in tmp.columns if tmp[c].dtype.name in ("object", "category") and c not in (target_col, "customerID")]
    tmp = pd.get_dummies(tmp, columns=cat_cols, drop_first=True)
    tmp = tmp.drop(columns=["customerID"], errors="ignore")

    X = tmp.drop(columns=[target_col])
    y = tmp[target_col]

    rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    return importances


if __name__ == "__main__":
    from preprocessing import load_raw_data, clean_data, encode_target

    df = load_raw_data()
    df = clean_data(df)
    df = engineer_features(df)

    print("New columns added:", [c for c in df.columns if c in
          ["tenure_bucket", "num_services", "charges_per_service", "avg_monthly_spend", "spend_delta"]])
    print(df[["tenure", "tenure_bucket", "num_services", "charges_per_service", "avg_monthly_spend"]].head())

    importances = quick_importance_check(df)
    print("\nTop 15 features by RandomForest importance:")
    print(importances.head(15))
