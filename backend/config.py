from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model_v1.pkl"
DECISION_THRESHOLD = 0.367

NUMERIC_COLS = [
    "tenure", "MonthlyCharges", "TotalCharges", "num_services",
    "charges_per_service", "avg_monthly_spend", "spend_delta"
]
