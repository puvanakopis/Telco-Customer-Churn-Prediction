# Telco Customer Churn Prediction

An end-to-end machine learning project that predicts which customers are likely
to churn and explains *why* — built as a portfolio piece demonstrating the full
lifecycle from raw data to a deployed, containerized prediction API with an
interactive web frontend.

> **Note on data:** this project uses a **synthetic dataset** (5,015 rows)
> generated to match the schema and statistical structure of the well-known
> IBM Telco Customer Churn dataset, since the original file wasn't available in
> this environment. Every relationship in the data (e.g. month-to-month
> contracts → higher churn) is deliberately built in, so the full pipeline
> is exercised against realistic, learnable signal rather than random noise.

---

## 1. Problem Statement

Customer churn is expensive: acquiring a new customer typically costs far more
than retaining an existing one. This project builds a model that:
1. **Predicts** whether a customer is likely to churn, with a probability score.
2. **Explains** the top factors driving that specific prediction (via SHAP),
   so a retention team can act on *why*, not just *who*.
3. **Ships** as a REST API a retention/CRM system could call in real time,
   alongside a polished web frontend for interactive predictions.

---

## 2. Architecture

```mermaid
flowchart LR
    subgraph Data
        A[Raw CSV<br/>data/raw/telco_churn.csv]
    end

    subgraph Pipeline["Offline Pipeline (ml/)"]
        B[preprocessing.py<br/>clean, encode, scale, split]
        C[feature_engineering.py<br/>tenure buckets, spend ratios]
        D[train.py<br/>LogReg / RF / XGBoost / MLP<br/>CV + GridSearchCV]
        E[evaluate.py<br/>confusion matrix, ROC, SHAP]
        F[(MLflow<br/>experiment tracking)]
    end

    subgraph Artifacts
        G[models/model_v1.pkl<br/>model + scaler + feature schema]
        H[reports/<br/>figures, model card, metrics]
    end

    subgraph Serving
        I[FastAPI app<br/>backend/main.py]
        J[Pydantic schemas<br/>backend/schemas/prediction.py]
        K[Docker container]
    end

    subgraph Frontend
        L[Web UI<br/>frontend/index.html]
    end

    M[Client / CRM system]

    A --> B --> C --> D
    D --> F
    D --> E --> H
    D --> G
    G --> I
    J --> I
    I --> K
    L -- "fetch /predict" --> I
    M -- "POST /predict" --> I
    I -- "prediction + probability<br/>+ top SHAP factors" --> M
    I -- "JSON response" --> L
```

**Flow summary:** raw data is cleaned and feature-engineered once (offline),
four candidate models are trained and compared with cross-validation, the best
one is hyperparameter-tuned and saved as a versioned artifact, and that exact
artifact (model + scaler + feature schema, so training/serving never drift
apart) is loaded by a FastAPI service. The API returns a prediction plus a
per-customer SHAP explanation. A web frontend provides an interactive UI for
exploring predictions visually.

---

## 3. Repository Structure

```
churn-prediction/
├── data/
│   ├── raw/                              # Original dataset (never modify)
│   │   └── telco_churn.csv
│   └── processed/                        # Final training dataset
├── notebooks/
│   ├── telco_churn_ml_pipeline.ipynb      # Full pipeline walkthrough
│   └── mlruns/                            # MLflow experiment runs
├── ml/
│   ├── preprocessing.py             # Data cleaning, scaling, and splitting
│   ├── feature_engineering.py       # Feature creation and encoding
│   ├── train.py                     # Model training pipeline (4 models + tuning)
│   ├── evaluate.py                  # Model evaluation, metrics, and SHAP
│   └── eda.py                       # Exploratory Data Analysis helpers
├── models/
│   └── model_v1.pkl                 # Saved model artifact (XGBoost + scaler + schema)
├── backend/
│   ├── __init__.py
│   ├── main.py                      # FastAPI entry point (CORS-enabled)
│   ├── config.py                    # Model path, threshold, feature lists
│   ├── routes/
│   │   └── prediction.py            # API endpoints (/, /health, /predict)
│   ├── schemas/
│   │   └── prediction.py            # Pydantic request/response models
│   └── services/
│       └── model_service.py         # Model loading, preprocessing & prediction
├── frontend/                        # Interactive Web Application
│   ├── index.html                   # Main page with prediction form & results UI
│   ├── app.js                       # Client logic (API calls, gauge, SHAP rendering)
│   └── style.css                    # Styling (dark theme, glassmorphism, animations)
├── reports/
│   ├── figures/                     # EDA & evaluation plots (19 figures)
│   ├── final_metrics.json           # Test-set metrics (default & business threshold)
│   ├── model_leaderboard.csv        # Cross-validation comparison of all 4 models
│   ├── model_card.md                # Model documentation and intended use
│   └── slides.md                    # Demo presentation summary (5 slides)
├── Dockerfile                       # Production container (Python 3.12-slim)
├── .dockerignore
├── .gitignore
├── requirements.txt                 # All Python dependencies
└── README.md
```

---

## 4. Setup Instructions

### Option A — Local Python environment

```bash
# 1. Clone and enter the repo
cd churn-prediction

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run EDA (prints data-quality report + insights, saves figures)
python ml/eda.py

# 5. Train & compare models, tune the best one, save it
python ml/train.py

# 6. Evaluate the final model (confusion matrix, ROC, SHAP, business threshold)
python ml/evaluate.py

# 7. Launch the API server
uvicorn backend.main:app --reload --port 8000
# Interactive API docs: http://localhost:8000/docs

# 8. Launch the frontend (in a separate terminal)
python -m http.server 3000 --directory frontend
# Open: http://localhost:3000
```

### Option B — Docker (API only)

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

> **Note:** The Docker image serves only the API backend. To use the frontend,
> serve the `frontend/` directory locally with any static file server
> (e.g. `python -m http.server 3000 --directory frontend`).

### View experiment tracking

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# open http://localhost:5000
```

---

## 5. API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Root health check — returns `{"status": "ok"}` |
| `GET` | `/health` | Health check with model version info |
| `POST` | `/predict` | Predict churn for a single customer |

### Example prediction request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 3,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 256.5
  }'
```

**Response:**
```json
{
  "churn_prediction": "Yes",
  "churn_probability": 0.8935,
  "decision_threshold": 0.354,
  "top_contributing_factors": [
    {"feature": "tenure", "impact": "increases_risk", "shap_value": 1.0739},
    {"feature": "Contract_Two year", "impact": "increases_risk", "shap_value": 0.2955},
    {"feature": "MonthlyCharges", "impact": "increases_risk", "shap_value": 0.284},
    {"feature": "avg_monthly_spend", "impact": "increases_risk", "shap_value": 0.2613},
    {"feature": "Contract_One year", "impact": "increases_risk", "shap_value": 0.2203}
  ],
  "model_version": "v1"
}
```

Interactive API documentation (Swagger UI) is available at
`http://localhost:8000/docs` when the server is running. A Postman collection
can be built by importing the OpenAPI schema from
`http://localhost:8000/openapi.json`.

---

## 6. Frontend

The project includes a polished, interactive web frontend built with vanilla
HTML/CSS/JS. It connects to the FastAPI backend and provides:

- **Customer input form** — all 19 features with dropdowns and validated inputs
- **Real-time churn prediction** — animated gauge displaying churn probability
- **SHAP explanations** — visual breakdown of the top contributing factors
- **API health indicator** — live status badge with model version
- **Dark theme with glassmorphism** — modern, premium design

**To launch:**
```bash
# Make sure the API is running on port 8000 first
python -m http.server 3000 --directory frontend
# Open http://localhost:3000
```

---

## 7. Results Summary

### Model comparison (5-fold cross-validation)

| Model | CV ROC-AUC | Val Precision | Val Recall | Val F1 | Val ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.834 | 0.535 | 0.789 | 0.638 | 0.812 |
| Neural Network (MLP) | 0.825 | 0.599 | 0.512 | 0.552 | 0.810 |
| Random Forest | 0.814 | 0.548 | 0.638 | 0.590 | 0.779 |
| **XGBoost (tuned)** — *deployed* | 0.804 | — | — | — | — |

### Final test-set performance

**XGBoost with business-optimized threshold (0.354):**
Precision 0.453 · Recall 0.887 · F1 0.600 · ROC-AUC 0.819

We deliberately lowered the decision threshold below the default 0.5 to favor
**recall** over precision: a missed churner (false negative) is a fully lost
customer with no chance to intervene, while a false positive only costs an
unnecessary retention offer. Full reasoning in `reports/model_card.md`.

### Top churn drivers (SHAP)

Contract type (month-to-month = highest risk), tenure, internet service type +
lack of tech support, monthly charges, and payment method (electronic check =
higher risk) — consistent with the EDA insights in
`notebooks/telco_churn_ml_pipeline.ipynb`.

---

## 8. Future Improvements

- **Real data validation.** Re-run the full pipeline against the actual IBM
  Telco dataset (or a real production export) to confirm engineered features
  and model choice hold up outside synthetic data.
- **Deep learning comparison.** Swap the sklearn `MLPClassifier` for a
  TensorFlow/Keras or PyTorch model — worthwhile mainly if richer features
  (e.g. usage time series) are added later, since tabular data with <50
  features rarely benefits much from deep nets over gradient boosting.
- **Temporal / drift monitoring.** Add a scheduled job comparing incoming
  feature distributions to the training distribution (e.g. population
  stability index) and trigger retraining on drift.
- **Fairness audit.** Evaluate model performance and error rates across
  demographic slices (gender, senior citizen) before any production rollout.
- **CI/CD.** Add a GitHub Actions workflow to run tests and rebuild the
  Docker image on every push to `main`.
- **Batch scoring endpoint.** Add a `/predict/batch` route for scoring an
  uploaded CSV of many customers at once, for offline retention-campaign list
  generation.
- **Optuna-based tuning.** `train.py` uses `GridSearchCV`; `optuna` is already
  in `requirements.txt` for a smarter, faster Bayesian search over a larger
  hyperparameter space if compute budget allows.

---

## 9. Tech Stack

`pandas` · `numpy` · `scikit-learn` · `xgboost` · `imbalanced-learn` · `shap`
· `mlflow` · `matplotlib` / `seaborn` · `FastAPI` · `Pydantic` · `uvicorn`
· `Docker` · `joblib` · `pytest` · `httpx`
