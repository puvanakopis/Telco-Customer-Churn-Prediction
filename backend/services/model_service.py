import sys
import joblib
import pandas as pd
import shap
from backend.config import ROOT, MODEL_PATH, DECISION_THRESHOLD, NUMERIC_COLS
from backend.schemas.prediction import CustomerFeatures, ChurnPredictionResponse, ContributingFactor

# Ensure ml is in path for relative imports within ml module functions
sys.path.insert(0, str(ROOT / "ml"))
from preprocessing import clean_data, get_categorical_columns
from feature_engineering import engineer_features

_model_bundle = None
_explainer = None


def get_model_bundle():
    global _model_bundle, _explainer
    if _model_bundle is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(
                f"Model file not found at {MODEL_PATH}. Run `python ml/train.py` first."
            )
        _model_bundle = joblib.load(MODEL_PATH)
        model = _model_bundle["model"]
        # Use LinearExplainer for linear models (e.g. LogisticRegression),
        # TreeExplainer for tree-based models.
        if hasattr(model, "coef_"):
            feature_names = _model_bundle["feature_names"]
            background = pd.DataFrame(
                [[0] * len(feature_names)], columns=feature_names
            )
            # Fill scaled numeric columns with their training means
            scaler = _model_bundle["scaler"]
            for col, mean_val in zip(NUMERIC_COLS, scaler.mean_):
                if col in background.columns:
                    background[col] = mean_val
            _explainer = shap.LinearExplainer(model, background)
        else:
            _explainer = shap.TreeExplainer(model)
    return _model_bundle, _explainer


def preprocess_single_record(customer: CustomerFeatures, feature_names: list) -> pd.DataFrame:
    raw = customer.model_dump()
    raw["customerID"] = "INFERENCE-ROW"
    df = pd.DataFrame([raw])

    df = clean_data(df)
    df = engineer_features(df)
    df["tenure_bucket"] = df["tenure_bucket"].astype(str)

    cat_cols = get_categorical_columns(df)
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    df = df.drop(columns=["customerID"], errors="ignore")

    for col in feature_names:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_names]
    return df


def scale_record(df: pd.DataFrame, scaler, numeric_cols: list) -> pd.DataFrame:
    df = df.copy()
    present = [c for c in numeric_cols if c in df.columns]
    df[present] = scaler.transform(df[present])
    return df


def predict_churn(customer: CustomerFeatures) -> ChurnPredictionResponse:
    bundle, explainer = get_model_bundle()

    model = bundle["model"]
    scaler = bundle["scaler"]
    feature_names = bundle["feature_names"]

    X = preprocess_single_record(customer, feature_names)
    X_scaled = scale_record(X, scaler, NUMERIC_COLS)

    proba = float(model.predict_proba(X_scaled)[0, 1])
    prediction = "Yes" if proba >= DECISION_THRESHOLD else "No"

    shap_values = explainer.shap_values(X_scaled)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    row_shap = shap_values[0]

    contrib = pd.Series(row_shap, index=feature_names).sort_values(key=abs, ascending=False)
    top_factors = [
        ContributingFactor(
            feature=feat,
            impact="increases_risk" if val > 0 else "decreases_risk",
            shap_value=round(float(val), 4),
        )
        for feat, val in contrib.head(5).items()
    ]

    return ChurnPredictionResponse(
        churn_prediction=prediction,
        churn_probability=round(proba, 4),
        decision_threshold=DECISION_THRESHOLD,
        top_contributing_factors=top_factors,
        model_version=bundle.get("version", "unknown"),
    )
