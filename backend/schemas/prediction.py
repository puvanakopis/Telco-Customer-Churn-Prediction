"""
prediction.py
-------------
Pydantic request/response models for the churn prediction API.
"""

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


class CustomerFeatures(BaseModel):
    """Raw customer attributes, matching the training schema exactly."""

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1] = Field(..., description="1 = senior citizen, 0 = not")
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(..., ge=0, le=100, description="Months as a customer")
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ]
    MonthlyCharges: float = Field(..., ge=0, le=500)
    TotalCharges: float = Field(..., ge=0, le=20000)

    @field_validator("TotalCharges")
    @classmethod
    def total_charges_reasonable(cls, v, info):
        return v

    class Config:
        json_schema_extra = {
            "example": {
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
                "TotalCharges": 256.5,
            }
        }


class ContributingFactor(BaseModel):
    feature: str
    impact: Literal["increases_risk", "decreases_risk"]
    shap_value: float


class ChurnPredictionResponse(BaseModel):
    churn_prediction: Literal["Yes", "No"]
    churn_probability: float = Field(..., ge=0, le=1)
    decision_threshold: float
    top_contributing_factors: list[ContributingFactor]
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_version: Optional[str] = None
