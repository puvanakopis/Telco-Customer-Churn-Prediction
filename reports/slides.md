# Telco Customer Churn Prediction — Demo Summary (5 Slides)

---

## Slide 1 — Problem

**Customer churn is a silent revenue leak.**

- ~28% of customers churn in this dataset — losing that many customers with
  no warning is expensive, since acquiring a replacement customer costs far
  more than retaining an existing one.
- The retention team currently has no way to know *who* is at risk, or *why*,
  until the customer has already cancelled.
- **Goal:** predict churn risk per customer, in real time, with an explanation
  the retention team can act on.

---

## Slide 2 — Approach

**A full ML lifecycle, not just a notebook model.**

1. EDA → identify real churn drivers (contract type, tenure, service quality)
2. Feature engineering → tenure buckets, spend-per-service ratios
3. Train & compare 4 models (Logistic Regression, Random Forest, XGBoost, Neural Net) with 5-fold cross-validation
4. Hyperparameter-tune the strongest candidate
5. Evaluate on precision/recall/F1/ROC-AUC — **not accuracy**, which is
   misleading on an imbalanced 28%-churn dataset
6. Explain predictions with SHAP, not just report a black-box score
7. Ship as a versioned, containerized REST API

---

## Slide 3 — Architecture

```
Raw Data → Preprocessing → Feature Engineering → Model Training (+MLflow)
                                                        ↓
                                              Evaluation + SHAP
                                                        ↓
                                          Versioned Model Artifact
                                                        ↓
                                    FastAPI (Pydantic-validated) → Docker
                                                        ↓
                                          Client: POST /predict
                                    → {prediction, probability, top factors}
```

- **MLflow** tracks every experiment (params, metrics, model artifacts) for reproducibility.
- **The same preprocessing code path** is used at training and inference time — no train/serve skew.
- **SHAP** runs per-request, so each API response explains *that specific customer*, not just global feature importance.

---

## Slide 4 — Results

| Model | CV ROC-AUC | Val F1 |
|---|---|---|
| Logistic Regression | 0.834 | 0.638 |
| Neural Network | 0.825 | 0.552 |
| Random Forest | 0.814 | 0.590 |
| **XGBoost (tuned, deployed)** | 0.829 | — |

**Deployed model, business-optimized threshold (0.367):**
Recall 0.84 · Precision 0.45 · F1 0.59 · ROC-AUC 0.81

**Why this threshold?** A missed churner (false negative) is a customer lost
with zero chance to intervene. A false positive just costs one unnecessary
retention offer. We intentionally traded precision for recall.

**Top churn drivers (SHAP):** contract type, tenure, fiber-optic service
without tech support, monthly charges, electronic-check payment.

---

## Slide 5 — Learnings & Next Steps

**What this project demonstrates:**
- End-to-end ownership: data → model → explainability → deployment
- Metric selection driven by business cost, not default accuracy
- Reproducibility (MLflow) and production-readiness (tests, Docker, input validation)
- Interpretable ML: SHAP explanations, not just a probability score

**What I'd do with more time / real data:**
- Validate against the real IBM Telco dataset (this run used synthetic data)
- Add drift monitoring and a scheduled retraining trigger
- Fairness audit across demographic groups before production rollout
- CI/CD pipeline (GitHub Actions) for automated testing + deployment
