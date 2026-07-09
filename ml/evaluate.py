"""
evaluate.py
-----------
Full evaluation of the final model: confusion matrix, ROC curve, SHAP
explanations, and a business-context justification for the chosen model
and decision threshold.

WHY NOT JUST ACCURACY?
With a ~28% churn rate, a model that predicts "No churn" for every single
customer scores ~72% accuracy while catching zero at-risk customers --
useless for the business. Precision/Recall/F1/ROC-AUC evaluate performance
on the minority (churn) class directly, which is what actually matters:
we care about correctly identifying customers who will leave.

BUSINESS COST FRAMING:
- False Negative (predicted "stay", actually churns): the business loses
  the customer with ZERO chance to intervene (no retention offer, no
  outreach). This is the expensive, silent failure.
- False Positive (predicted "churn", actually stays): the business sends
  an unnecessary retention offer (e.g. a discount) to a happy customer.
  Mildly wasteful, but cheap relative to losing the customer entirely.
Because FN >> FP in cost, we optimize for RECALL on the churn class (while
keeping precision reasonable so the retention team isn't flooded with false
alarms), and we pick a probability threshold below the default 0.5 to
catch more true churners at the cost of a few more false positives.
"""

import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, precision_recall_curve,
    classification_report, f1_score, recall_score, precision_score,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_confusion_matrix(y_true, y_pred, save_name="06_confusion_matrix.png"):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["No Churn", "Churn"]); ax.set_yticklabels(["No Churn", "Churn"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Final Model (Test Set)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(FIG_DIR / save_name)
    plt.close(fig)
    return cm


def plot_roc_curve(y_true, y_proba, save_name="07_roc_curve.png"):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr, tpr, color="#E63946", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random guess")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Final Model (Test Set)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / save_name)
    plt.close(fig)
    return roc_auc


def plot_precision_recall_vs_threshold(y_true, y_proba, save_name="08_precision_recall_threshold.png"):
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(thresholds, precision[:-1], label="Precision", color="#2E86AB")
    ax.plot(thresholds, recall[:-1], label="Recall", color="#E63946")
    ax.set_xlabel("Decision threshold"); ax.set_ylabel("Score")
    ax.set_title("Precision & Recall vs Threshold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / save_name)
    plt.close(fig)


def find_recall_optimized_threshold(y_true, y_proba, min_precision: float = 0.45) -> float:
    """Pick the lowest threshold that still keeps precision above a floor,
    maximizing recall (catch more true churners) subject to not flooding
    the retention team with false alarms. See module docstring for the
    business-cost reasoning.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    valid = precision[:-1] >= min_precision
    if not valid.any():
        return 0.5
    best_idx = np.argmax(recall[:-1] * valid)
    return float(thresholds[best_idx])


def shap_explain(model, X_sample: pd.DataFrame, save_name="09_shap_summary.png", model_type="tree"):
    """Generate a SHAP summary plot explaining global feature importance,
    and return the explainer for local (per-customer) explanations used
    by the API.
    """
    if model_type == "tree":
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
    else:
        explainer = shap.Explainer(model.predict_proba, X_sample)
        shap_values = explainer(X_sample).values[:, :, 1]

    fig = plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title("SHAP Summary — Feature Impact on Churn Prediction")
    plt.tight_layout()
    plt.savefig(FIG_DIR / save_name, bbox_inches="tight")
    plt.close(fig)
    return explainer


def full_evaluation(model, X_test, y_test, threshold: float = 0.5) -> dict:
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    cm = plot_confusion_matrix(y_test, y_pred)
    roc_auc = plot_roc_curve(y_test, y_proba)
    plot_precision_recall_vs_threshold(y_test, y_proba)

    report = classification_report(y_test, y_pred, target_names=["No Churn", "Churn"])
    metrics = {
        "threshold": threshold,
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
    }
    print(report)
    print(f"Metrics @ threshold={threshold}: {metrics}")
    return metrics


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from preprocessing import full_preprocessing_pipeline

    data = full_preprocessing_pipeline()
    bundle = joblib.load(ROOT / "models" / "model_v1.pkl")
    model = bundle["model"]
    X_test, y_test = data["X_test"], data["y_test"]

    print("=" * 60)
    print("EVALUATION @ default threshold (0.5)")
    print("=" * 60)
    default_metrics = full_evaluation(model, X_test, y_test, threshold=0.5)

    best_thresh = find_recall_optimized_threshold(data["y_val"],
                                                    model.predict_proba(data["X_val"])[:, 1],
                                                    min_precision=0.45)
    print("\n" + "=" * 60)
    print(f"EVALUATION @ business-optimized threshold ({best_thresh:.3f})")
    print("=" * 60)
    business_metrics = full_evaluation(model, X_test, y_test, threshold=best_thresh)

    print("\nGenerating SHAP summary plot...")
    sample = X_test.sample(min(300, len(X_test)), random_state=42)
    shap_explain(model, sample, model_type="tree")
    print(f"Saved SHAP plot -> {FIG_DIR / '09_shap_summary.png'}")

    import json
    with open(ROOT / "reports" / "final_metrics.json", "w") as f:
        json.dump({"default_threshold": default_metrics, "business_threshold": business_metrics,
                    "chosen_threshold": best_thresh}, f, indent=2)
    print(f"\nSaved metrics -> reports/final_metrics.json")
