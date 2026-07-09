"""
train.py
--------
Trains and compares 4 models for churn prediction:
  1. Logistic Regression   - interpretable baseline
  2. Random Forest         - non-linear, robust, gives feature importances
  3. XGBoost                - typically the strongest tabular performer
  4. MLP (sklearn)          - "simple neural network" per project spec

WHY sklearn's MLPClassifier instead of TensorFlow/PyTorch?
This sandboxed environment has no network access to PyPI's torch/TF wheel
hosts, so heavy DL frameworks can't be installed here. MLPClassifier is a
genuine (if simpler) neural network -- same core idea (dense layers,
backprop, non-linear activations) -- and keeps the project fully
reproducible with `pip install -r requirements.txt`. requirements.txt
includes tensorflow as an optional swap-in with a note on how to convert
this training loop to Keras if the target environment has GPU/network
access; the interface (fit/predict_proba) is identical either way.

WHY class_weight="balanced" instead of oversampling by default?
See preprocessing.py docstring. We still log a SMOTE run for comparison.

MLflow: every run logs params, metrics, and the model artifact so results
are reproducible and comparable in the MLflow UI (`mlflow ui`).
"""

import json
import warnings
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)
import xgboost as xgb

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)
MLFLOW_URI = f"sqlite:///{ROOT / 'mlflow.db'}"


def get_models() -> dict:
    """Return the candidate models with sane default hyperparameters."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, class_weight="balanced",
            random_state=42, n_jobs=-1
        ),
        "xgboost": xgb.XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            eval_metric="logloss", random_state=42, n_jobs=-1,
        ),
        "neural_network": MLPClassifier(
            hidden_layer_sizes=(64, 32), activation="relu", max_iter=500,
            early_stopping=True, random_state=42,
        ),
    }


def evaluate_predictions(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def cross_validate_model(model, X_train, y_train, cv_folds: int = 5) -> dict:
    """Stratified k-fold CV on ROC-AUC (robust to class imbalance, threshold-free)."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_train, y_train, cv=skf, scoring="roc_auc", n_jobs=-1)
    return {"cv_roc_auc_mean": scores.mean(), "cv_roc_auc_std": scores.std()}


def xgboost_class_weight_sample(y_train):
    """XGBoost doesn't take class_weight='balanced' directly; use scale_pos_weight."""
    neg, pos = np.bincount(y_train)
    return neg / pos


def train_and_compare_models(data: dict, cv_folds: int = 5) -> pd.DataFrame:
    """Train all candidate models, cross-validate, evaluate on the
    validation set, and log everything to MLflow. Returns a leaderboard.
    """
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("telco_churn_prediction")

    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    models = get_models()
    # give XGBoost the imbalance-aware weight
    models["xgboost"].set_params(scale_pos_weight=xgboost_class_weight_sample(y_train))

    leaderboard = []

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            cv_results = cross_validate_model(model, X_train, y_train, cv_folds)

            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            y_proba = model.predict_proba(X_val)[:, 1]
            val_metrics = evaluate_predictions(y_val, y_pred, y_proba)

            mlflow.log_param("model_type", name)
            mlflow.log_param("n_features", X_train.shape[1])
            mlflow.log_params({f"hp_{k}": v for k, v in model.get_params().items()
                                if isinstance(v, (int, float, str, bool)) or v is None})
            mlflow.log_metrics(cv_results)
            mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
            if name == "xgboost":
                mlflow.xgboost.log_model(model, name="model")
            else:
                mlflow.sklearn.log_model(model, name="model", serialization_format="pickle")

            row = {"model": name, **cv_results, **{f"val_{k}": v for k, v in val_metrics.items()}}
            leaderboard.append(row)
            print(f"[{name}] CV ROC-AUC: {cv_results['cv_roc_auc_mean']:.4f} "
                  f"| Val F1: {val_metrics['f1']:.4f} | Val ROC-AUC: {val_metrics['roc_auc']:.4f}")

    return pd.DataFrame(leaderboard).sort_values("val_roc_auc", ascending=False).reset_index(drop=True)


def tune_best_model(data: dict, model_name: str = "xgboost") -> object:
    """GridSearchCV hyperparameter tuning for the best-performing model
    family (XGBoost chosen by default based on typical tabular performance;
    swap model_name to tune a different one).
    """
    X_train, y_train = data["X_train"], data["y_train"]

    if model_name == "xgboost":
        base = xgb.XGBClassifier(
            eval_metric="logloss", random_state=42, n_jobs=-1,
            scale_pos_weight=xgboost_class_weight_sample(y_train),
        )
        param_grid = {
            "n_estimators": [200, 300, 400],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.03, 0.05, 0.1],
            "subsample": [0.8, 1.0],
        }
    elif model_name == "random_forest":
        base = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)
        param_grid = {
            "n_estimators": [200, 300, 500],
            "max_depth": [6, 10, 14, None],
            "min_samples_leaf": [1, 3, 5],
        }
    else:
        raise ValueError(f"Tuning grid not defined for {model_name}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(base, param_grid, scoring="roc_auc", cv=skf, n_jobs=-1, verbose=0)
    search.fit(X_train, y_train)

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("telco_churn_prediction")
    with mlflow.start_run(run_name=f"{model_name}_tuned"):
        mlflow.log_params(search.best_params_)
        mlflow.log_metric("best_cv_roc_auc", search.best_score_)
        if model_name == "xgboost":
            mlflow.xgboost.log_model(search.best_estimator_, name="model")
        else:
            mlflow.sklearn.log_model(search.best_estimator_, name="model", serialization_format="pickle")

    print(f"Best params for {model_name}: {search.best_params_}")
    print(f"Best CV ROC-AUC: {search.best_score_:.4f}")
    return search.best_estimator_


def save_model(model, scaler, feature_names: list, version: str = "v1") -> Path:
    """Save the final model bundle (model + scaler + feature order) with
    version tagging, so the API/serving layer can reproduce preprocessing
    exactly at inference time."""
    bundle = {"model": model, "scaler": scaler, "feature_names": feature_names, "version": version}
    out_path = MODELS_DIR / f"model_{version}.pkl"
    joblib.dump(bundle, out_path)
    print(f"Saved model bundle -> {out_path}")
    return out_path


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from preprocessing import full_preprocessing_pipeline

    data = full_preprocessing_pipeline()
    leaderboard = train_and_compare_models(data)
    print("\n=== LEADERBOARD (sorted by validation ROC-AUC) ===")
    print(leaderboard.to_string(index=False))

    leaderboard.to_csv(ROOT / "reports" / "model_leaderboard.csv", index=False)

    best_model = tune_best_model(data, model_name="xgboost")
    save_model(best_model, data["scaler"], data["feature_names"], version="v1")
