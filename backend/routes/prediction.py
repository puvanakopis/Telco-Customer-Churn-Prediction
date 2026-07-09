from fastapi import APIRouter, HTTPException
from backend.schemas.prediction import CustomerFeatures, ChurnPredictionResponse, HealthResponse
from backend.services.model_service import get_model_bundle, predict_churn

router = APIRouter()


@router.get("/", response_model=HealthResponse)
def root():
    return HealthResponse(status="ok")


@router.get("/health", response_model=HealthResponse)
def health():
    try:
        bundle, _ = get_model_bundle()
        return HealthResponse(status="ok", model_version=bundle.get("version", "unknown"))
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/predict", response_model=ChurnPredictionResponse)
def predict(customer: CustomerFeatures):
    try:
        return predict_churn(customer)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
