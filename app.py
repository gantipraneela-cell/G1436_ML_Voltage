import logging
import os
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("battery_voltage_api")

MODELS_DIR = "models"
DEFAULT_EXPECTED_FEATURES = 80

ModelKey = Literal[
    "mixed_krr",
    "mixed_dnn",
    "mixed_svr",
    "li_krr",
    "li_dnn",
    "li_svr",
]

MODEL_SPECS: dict[ModelKey, dict[str, Any]] = {
    "mixed_krr": {
        "dataset": "mixed",
        "algorithm": "KRR",
        "expected_features": 80,
        "model_files": ["krr_mixed_model.pkl", "krr_model.pkl"],
        "scaler_files": ["scaler_X_mixed.pkl"],
        "use_fallback_scaler": True,
        "dict_estimator_keys": ["krr", "model"],
    },
    "mixed_dnn": {
        "dataset": "mixed",
        "algorithm": "DNN",
        "expected_features": 80,
        "model_files": ["mixed_dnn/experiment2_DNN_model.keras"],
        "scaler_files": ["scaler_X_mixed.pkl"],
        "use_fallback_scaler": True,
        "dict_estimator_keys": ["dnn", "model"],
    },
    "mixed_svr": {
        "dataset": "mixed",
        "algorithm": "SVR",
        "expected_features": 80,
        "model_files": [],
        "scaler_files": ["scaler_X_mixed.pkl"],
        "use_fallback_scaler": True,
        "dict_estimator_keys": ["svr", "model"],
    },
    "li_krr": {
        "dataset": "li_only",
        "algorithm": "KRR",
        "expected_features": 179,
        "model_files": ["krr_li_only.pkl"],
        "scaler_files": [],
        "use_fallback_scaler": False,
        "dict_estimator_keys": ["krr", "model"],
    },
    "li_dnn": {
        "dataset": "li_only",
        "algorithm": "DNN",
        "expected_features": 80,
        "model_files": [],
        "scaler_files": [],
        "use_fallback_scaler": False,
        "dict_estimator_keys": ["dnn", "model"],
    },
    "li_svr": {
        "dataset": "li_only",
        "algorithm": "SVR",
        "expected_features": 80,
        "model_files": ["svr_li_model.pkl", "svr_model.pkl"],
        "scaler_files": ["scaler_X_mixed.pkl"],
        "use_fallback_scaler": True,
        "dict_estimator_keys": ["svr", "model"],
    },
}


def _first_existing_path(candidates: list[str]) -> str | None:
    for fname in candidates:
        path = os.path.join(MODELS_DIR, fname)
        if os.path.exists(path):
            return path
    return None


def _has_expected_features(obj: Any, expected_features: int) -> bool:
    if obj is None:
        return False

    n_in = getattr(obj, "n_features_in_", None)
    if isinstance(n_in, (int, np.integer)):
        return int(n_in) == expected_features

    input_shape = getattr(obj, "input_shape", None)
    if isinstance(input_shape, (tuple, list)) and len(input_shape) >= 2:
        return input_shape[-1] == expected_features

    n_feat = getattr(obj, "n_features_", None)
    if isinstance(n_feat, (int, np.integer)):
        return int(n_feat) == expected_features

    x_dummy = np.zeros((1, expected_features), dtype=np.float64)
    if hasattr(obj, "transform") and not hasattr(obj, "predict"):
        try:
            out = obj.transform(x_dummy)
            return np.asarray(out).shape[-1] == expected_features
        except Exception:
            return False

    if hasattr(obj, "predict"):
        try:
            out = obj.predict(x_dummy)
            return np.asarray(out).size >= 1
        except Exception:
            return False

    return False


def _extract_model_and_scaler(
    raw_obj: Any,
    dict_keys: list[str],
    fallback_scaler_path: str | None,
    use_fallback_scaler: bool,
    expected_features: int,
):
    scaler = None
    if use_fallback_scaler and fallback_scaler_path and os.path.exists(fallback_scaler_path):
        candidate = joblib.load(fallback_scaler_path)
        if _has_expected_features(candidate, expected_features):
            scaler = candidate

    if isinstance(raw_obj, dict):
        if "scaler" in raw_obj and raw_obj["scaler"] is not None:
            if _has_expected_features(raw_obj["scaler"], expected_features):
                scaler = raw_obj["scaler"]

        estimator = None
        for k in dict_keys:
            if k in raw_obj and raw_obj[k] is not None:
                estimator = raw_obj[k]
                break
        return estimator, scaler

    return raw_obj, scaler


def _load_raw_artifact(path: str) -> Any:
    ext = os.path.splitext(path)[1].lower()
    if ext in {".keras", ".h5"}:
        from tensorflow import keras  # type: ignore

        return keras.models.load_model(path, compile=False)
    return joblib.load(path)


def load_all_models() -> dict[ModelKey, dict[str, Any]]:
    registry: dict[ModelKey, dict[str, Any]] = {}
    for key, spec in MODEL_SPECS.items():
        expected_features = int(spec.get("expected_features", DEFAULT_EXPECTED_FEATURES))
        model_path = _first_existing_path(spec["model_files"])
        scaler_path = _first_existing_path(spec["scaler_files"])

        entry: dict[str, Any] = {
            "model_key": key,
            "dataset": spec["dataset"],
            "algorithm": spec["algorithm"],
            "expected_features": expected_features,
            "loaded": False,
            "model_path": model_path,
            "scaler_path": scaler_path,
            "model": None,
            "scaler": None,
            "error": None,
        }

        if model_path is None:
            entry["error"] = f"No verified {expected_features}-feature model artifact configured/found."
            registry[key] = entry
            continue

        try:
            raw_obj = _load_raw_artifact(model_path)
            estimator, scaler = _extract_model_and_scaler(
                raw_obj,
                spec.get("dict_estimator_keys", ["model"]),
                scaler_path,
                bool(spec.get("use_fallback_scaler", True)),
                expected_features,
            )

            if estimator is None or not hasattr(estimator, "predict"):
                entry["error"] = f"Could not extract a valid estimator from '{model_path}'."
                registry[key] = entry
                continue

            if not _has_expected_features(estimator, expected_features):
                entry["error"] = (
                    f"Model in '{model_path}' does not accept {expected_features} features."
                )
                registry[key] = entry
                continue

            entry["model"] = estimator
            entry["scaler"] = scaler
            entry["loaded"] = True
            logger.info(
                "Loaded %s (%d features) from %s (has_scaler=%s)",
                key,
                expected_features,
                model_path,
                scaler is not None,
            )
        except Exception as exc:
            entry["error"] = str(exc)
            logger.warning("Failed to load %s: %s", key, exc)

        registry[key] = entry
    return registry


app = FastAPI(
    title="Metal-Ion Battery Voltage Prediction API",
    version="2.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_REGISTRY = load_all_models()


class PredictionRequest(BaseModel):
    model: ModelKey = Field(
        default="mixed_krr",
        description="Target model key: mixed_krr, mixed_dnn, mixed_svr, li_krr, li_dnn, li_svr",
    )
    features: list[float] = Field(
        ...,
        min_length=1,
        description="Input feature vector matching the selected model's expected_features (80 for most models, 179 for li_krr).",
    )


class PredictionResponse(BaseModel):
    model: ModelKey
    dataset: str
    algorithm: str
    predicted_voltage_v: float
    features_used: int


@app.get("/")
def root():
    return {"message": "Metal-Ion Battery Voltage Prediction API", "version": "2.2.0"}


@app.get("/health")
def health():
    loaded = [k for k, v in MODEL_REGISTRY.items() if v["loaded"]]
    return {
        "status": "healthy" if loaded else "degraded",
        "loaded_models": loaded,
        "loaded_count": len(loaded),
    }


@app.get("/models")
def get_models():
    return {
        k: {
            "dataset": v["dataset"],
            "algorithm": v["algorithm"],
            "expected_features": v["expected_features"],
            "loaded": v["loaded"],
            "model_path": v["model_path"],
            "scaler_path": v["scaler_path"],
            "error": v["error"],
        }
        for k, v in MODEL_REGISTRY.items()
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest):
    entry = MODEL_REGISTRY[payload.model]
    if not entry["loaded"] or entry["model"] is None:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{payload.model}' is not currently loaded. Check GET /models.",
        )

    expected_len = int(entry["expected_features"])
    if len(payload.features) != expected_len:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{payload.model}' expects {expected_len} features, got {len(payload.features)}.",
        )

    arr = np.asarray(payload.features, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise HTTPException(
            status_code=400,
            detail="Features must contain only finite numbers.",
        )

    try:
        x_in = arr.reshape(1, -1)
        if entry["scaler"] is not None:
            x_in = entry["scaler"].transform(x_in)

        pred = entry["model"].predict(x_in)
        voltage = float(np.asarray(pred).reshape(-1)[0])
        if not np.isfinite(voltage):
            raise ValueError("Non-finite prediction returned.")

        return PredictionResponse(
            model=payload.model,
            dataset=entry["dataset"],
            algorithm=entry["algorithm"],
            predicted_voltage_v=round(voltage, 4),
            features_used=expected_len,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Inference failed for %s: %s", payload.model, exc)
        raise HTTPException(status_code=500, detail="Inference failed.") from exc
