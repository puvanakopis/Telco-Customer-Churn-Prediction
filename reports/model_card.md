# Model Card — Telco Customer Churn Predictor (v1)

## Overview
| | |
|---|---|
| **Model type** | XGBoost Classifier (gradient-boosted trees), tuned via GridSearchCV |
| **Version** | v1 |
| **Task** | Binary classification — will a customer churn in the near term? |
| **Training data** | 5,000 synthetic Telco-style customer records (`data/raw/telco_churn.csv`) |
| **Intended use** | Internal decision support for a customer-retention team to prioritize outreach |
| **Out of scope** | Automated account actions (cancellations, billing changes) without human review; use on customer populations structurally different from the training distribution (e.g. a different country's telecom market) |

## Inputs
21 raw customer attributes (demographics, account info, subscribed services, billing) plus 5 engineered features (tenure bucket, service count, charges-per-service, average monthly spend, spend delta). Full schema in `api/schemas.py`.

## Outputs
- `churn_prediction`: `"Yes"` / `"No"`
- `churn_probability`: float in [0, 1]
- `top_factors`: the 5 features that most influenced this specific prediction (SHAP-based), with direction (increases/decreases risk)

## Performance (held-out test set, n=750)
| Threshold | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.50 (default) | 0.52 | 0.74 | 0.61 | 0.81 |
| 0.37 (business-optimized) | 0.45 | 0.84 | 0.59 | 0.81 |

**Threshold choice:** the deployed model uses **0.37**, not the default 0.5. Missing a real churner (false negative) means losing that customer's revenue entirely with zero chance to intervene; a false positive only costs an unnecessary retention offer to a happy customer. We accept more false positives to catch more true churners — see `src/evaluate.py` for the full cost framing.

**Why not accuracy?** Base churn rate is ~28%, so a model that always predicts "No churn" scores ~72% accuracy while catching zero at-risk customers. Precision/Recall/F1/ROC-AUC on the churn class are the metrics that matter here.

## Model comparison (validation set)
| Model | CV ROC-AUC | Val F1 | Val ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.834 | 0.638 | 0.812 |
| Neural Network (MLP) | 0.825 | 0.552 | 0.810 |
| Random Forest | 0.814 | 0.590 | 0.779 |
| XGBoost (tuned) | 0.829 (CV) | — | selected for deployment |

Logistic Regression is a very close competitor and is more interpretable out of the box — see "Alternatives considered" below.

## Top global drivers of churn (SHAP)
1. Contract type (month-to-month = highest risk)
2. Tenure (new customers churn far more)
3. Internet service type + lack of tech support
4. Monthly charges / average spend
5. Payment method (electronic check = higher risk)

## Limitations
- **Synthetic training data.** This model is trained on a synthetic dataset generated to mimic the structure of the real IBM Telco Churn dataset. Absolute performance numbers will not transfer directly to a real telecom's data; the *pipeline and methodology* are what should be evaluated and reused with real data.
- **No temporal validation.** All data is a single snapshot; the model has not been tested for performance drift over time (e.g. seasonal effects, pricing changes).
- **Not causal.** SHAP explains what the model learned to associate with churn, not necessarily what *causes* churn. E.g., "electronic check" correlating with churn may be a proxy for a less-engaged customer segment, not evidence that changing payment method reduces churn.
- **Fairness not audited.** No fairness/bias audit was performed across demographic groups (gender, senior citizen status). Before production use, this should be evaluated for disparate impact.
- **Precision at the business threshold is 45%** — roughly half of "predicted churn" outreach targets will not actually churn. Acceptable given the FN/FP cost asymmetry, but the retention team should be aware outreach lists will contain many false alarms.

## Alternatives considered
- **Logistic Regression** was a very close second and is fully interpretable via coefficients (no SHAP needed). If regulatory/interpretability requirements are strict, it's a reasonable substitute with minimal performance cost.
- **SMOTE oversampling** was implemented (`src/preprocessing.py::apply_smote`) but not used by default in favor of `class_weight="balanced"` / `scale_pos_weight`, since synthetic interpolation over one-hot-encoded categorical features can produce non-sensical synthetic rows.

## Maintenance
Retrain when: (a) 3+ months have passed, (b) the retention team reports outreach lists feel stale/inaccurate, or (c) the input feature distribution shifts materially (monitor via a data-drift check, not included in this v1).
