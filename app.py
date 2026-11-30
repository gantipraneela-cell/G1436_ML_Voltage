import logging
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("battery_voltage_api")

MODEL_PATH = os.path.join("models", "krr_mixed_model.pkl")
SCALER_PATH = os.path.join("models", "scaler_X_mixed.pkl")
EXPECTED_FEATURES = 80

app = FastAPI(
    title="Mixed-Metal Battery Voltage Prediction API",
    version="1.1.0",
    description="Predicts electrode voltage using a fine-tuned Kernel Ridge Regression model on 80 PCA features.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
    raise RuntimeError(
        f"Missing model or scaler artifact. Expected '{MODEL_PATH}' and '{SCALER_PATH}'."
    )

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


class PredictionRequest(BaseModel):
    features: list[float] = Field(
        ...,
        min_length=EXPECTED_FEATURES,
        max_length=EXPECTED_FEATURES,
        description="List of exactly 80 PCA feature values.",
    )


class PredictionResponse(BaseModel):
    predicted_voltage_v: float
    features_used: int


@app.get("/")
def root():
    return {
        "status": "online",
        "model": "KernelRidge (Mixed-Metal)",
        "expected_features": EXPECTED_FEATURES,
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_voltage(payload: PredictionRequest):
    arr = np.asarray(payload.features, dtype=np.float64)

    if arr.ndim != 1 or arr.shape[0] != EXPECTED_FEATURES:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {EXPECTED_FEATURES} features, got {arr.shape[0]}.",
        )

    if not np.all(np.isfinite(arr)):
        raise HTTPException(
            status_code=400,
            detail="Input features must contain only finite numbers (no NaN or Inf).",
        )

    try:
        X_scaled = scaler.transform(arr.reshape(1, -1))
        pred = model.predict(X_scaled)
        voltage = float(np.asarray(pred).reshape(-1)[0])

        if not np.isfinite(voltage):
            raise ValueError("Model produced a non-finite prediction.")

        return PredictionResponse(
            predicted_voltage_v=round(voltage, 4),
            features_used=EXPECTED_FEATURES,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Inference failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Internal error during feature scaling or model inference.",
        ) from exc