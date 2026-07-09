"""
main.py
-------
FastAPI service for real-time churn prediction.

Run locally:
    uvicorn backend.main:app --reload --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.routes.prediction import router as prediction_router

app = FastAPI(
    title="Telco Churn Prediction API",
    description="Predicts customer churn probability and explains the top contributing factors.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(prediction_router)
