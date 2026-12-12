import os
import time
import logging
from contextlib import asynccontextmanager
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from prometheus_fastapi_instrumentator import Instrumentator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("heart-disease-api")

MODEL_PATH = os.getenv("MODEL_PATH", "models/heart_disease_pipeline.joblib")
model = None


def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        logger.info(f"Loaded model pipeline from {MODEL_PATH}")
    else:
        logger.warning(f"Model file not found at {MODEL_PATH}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Heart Disease Risk Prediction API",
    description="MLOps Production Inference Service for UCI Heart Disease Classification",
    version="1.0.0",
    lifespan=lifespan
)

Instrumentator().instrument(app).expose(app)


class PatientFeatures(BaseModel):
    age: int = Field(..., ge=1, le=120, json_schema_extra={"example": 58})
    sex: int = Field(..., ge=0, le=1, json_schema_extra={"example": 1})
    cp: int = Field(..., ge=1, le=4, json_schema_extra={"example": 4})
    trestbps: int = Field(..., ge=50, le=250, json_schema_extra={"example": 140})
    chol: int = Field(..., ge=100, le=600, json_schema_extra={"example": 241})
    fbs: int = Field(..., ge=0, le=1, json_schema_extra={"example": 0})
    restecg: int = Field(..., ge=0, le=2, json_schema_extra={"example": 0})
    thalach: int = Field(..., ge=50, le=250, json_schema_extra={"example": 123})
    exang: int = Field(..., ge=0, le=1, json_schema_extra={"example": 1})
    oldpeak: float = Field(..., ge=0.0, le=10.0, json_schema_extra={"example": 0.2})
    slope: int = Field(..., ge=1, le=3, json_schema_extra={"example": 2})
    ca: int = Field(..., ge=0, le=3, json_schema_extra={"example": 0})
    thal: int = Field(..., ge=3, le=7, json_schema_extra={"example": 7})


class PredictionResponse(BaseModel):
    prediction: int
    confidence: float
    risk_category: str


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration_ms = (time.time() - start) * 1000
    logger.info(f"{request.method} {request.url.path} | status={response.status_code} | latency={duration_ms:.2f}ms")
    return response


@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    input_df = pd.DataFrame([patient.model_dump()])
    pred = int(model.predict(input_df)[0])
    prob = float(model.predict_proba(input_df)[0][1])
    confidence = prob if pred == 1 else (1.0 - prob)
    risk = "High Risk" if pred == 1 else "Low Risk"

    logger.info(f"Prediction={pred} | DiseaseProb={prob:.4f} | Confidence={confidence:.4f}")
    return PredictionResponse(
        prediction=pred,
        confidence=round(confidence, 4),
        risk_category=risk
    )
