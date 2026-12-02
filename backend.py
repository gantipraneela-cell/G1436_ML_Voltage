
import json
import logging
import os
from typing import Any, Callable, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("battery_voltage_api")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
PREPROC_DIR = os.path.join(BASE_DIR, "preprocessing")

DEFAULT_EXPECTED_FEATURES = 80

ModelKey = Literal[
    "mixed_krr",
    "mixed_dnn",
    "mixed_svr",
    "li_krr",
    "li_dnn",
    "li_svr",
    "li_hybrid",
]

MODEL_SPECS: dict[ModelKey, dict[str, Any]] = {
    "mixed_krr": {
        "dataset": "mixed",
        "algorithm": "KRR",
        "expected_features": 100,
        "model_files": [
            "mixed_krr_pipeline.joblib",
            "krr_mixed_model.pkl",
            "krr_mixed.pkl",
            "krr_model.pkl",
        ],
        "scaler_files": [],
        "feature_names_files": [],
        "use_fallback_scaler": False,
        "dict_estimator_keys": ["krr", "pipeline", "model"],
        "metrics": {},
    },
    "mixed_dnn": {
        "dataset": "mixed",
        "algorithm": "DNN",
        "expected_features": 80,
        "model_files": [
            "mixed_dnn/experiment2_DNN_model.keras",
        ],
        "scaler_files": [
            "../preprocessing/mixed_scaler.pkl",
            "scaler_X_mixed.pkl",
        ],
        "feature_names_files": [],
        "use_fallback_scaler": True,
        "dict_estimator_keys": ["dnn", "model"],
        "metrics": {},
    },
    "mixed_svr": {
        "dataset": "mixed",
        "algorithm": "SVR",
        "expected_features": 117,
        "model_files": [
            "svr_best_model.pkl",
            "svr_mixed_model.pkl",
            "svr_model.pkl",
        ],
        "scaler_files": [],
        "feature_names_files": [],
        "use_fallback_scaler": False,
        "dict_estimator_keys": ["svr", "model"],
        "metrics": {},
    },
    "li_krr": {
        "dataset": "li_only",
        "algorithm": "KRR",
        "expected_features": 179,
        "model_files": [
            "krr_li_only.pkl",
            "krr_li_only_model.pkl",
        ],
        "scaler_files": [],
        "feature_names_files": [],
        "use_fallback_scaler": False,
        "dict_estimator_keys": ["krr", "model"],
        "metrics": {
            "r2": 0.8762,
            "mae": 0.2834,
            "rmse": 0.4844,
        },
    },
    "li_dnn": {
        "dataset": "li_only",
        "algorithm": "DNN",
        "expected_features": 645,
        "model_files": [
            "li_dnn/model/model.keras",
        ],
        "scaler_files": [
            "li_dnn/model/preprocessor.pkl",
        ],
        "feature_names_files": [
            "li_dnn/model/features.json",
        ],
        "use_fallback_scaler": False,
        "dict_estimator_keys": ["dnn", "model"],
        "metrics": {},
    },
    "li_svr": {
        "dataset": "li_only",
        "algorithm": "SVR",
        "expected_features": 80,
        "model_files": [
            "svr_li_model.pkl",
            "svr_li_only.pkl",
            "svr_model.pkl",
        ],
        "scaler_files": [
            "../preprocessing/mixed_scaler.pkl",
            "scaler_X_mixed.pkl",
        ],
        "feature_names_files": [],
        "use_fallback_scaler": True,
        "dict_estimator_keys": ["svr", "model"],
        "metrics": {},
    },
    "li_hybrid": {
        "dataset": "li_only",
        "algorithm": "SVR-HGB Hybrid",
        "expected_features": 148,
        "model_files": [
            "../data/preprocessed/li_v2_svr_hgb_hybrid_07034.joblib",
            "li_hybrid_svr_hgb.pkl",
            "li_hybrid.pkl",
        ],
        "scaler_files": [],
        "feature_names_files": [],
        "use_fallback_scaler": False,
        "dict_estimator_keys": ["hybrid", "model"],
        "metrics": {
            "r2": 0.7034,
            "mae": 0.4046,
            "rmse": 0.5964,
        },
    },
}


class DictPreprocessor:
    """Applies imputer, feature selection, and scaler from a dictionary."""

    def __init__(
        self,
        prep_dict: dict[str, Any],
        expected_input_features: int,
    ) -> None:
        self.imputer = prep_dict.get("imputer")
        self.selected_indices = prep_dict.get("selected_indices")
        self.scaler = prep_dict.get("scaler")
        self.expected_input_features = expected_input_features

    def transform(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)

        if self.imputer is not None and hasattr(self.imputer, "transform"):
            imp_in = getattr(self.imputer, "n_features_in_", None)

            if imp_in is None or int(imp_in) == arr.shape[1]:
                arr = np.asarray(
                    self.imputer.transform(arr),
                    dtype=np.float64,
                )

        if self.selected_indices is not None:
            idx = np.asarray(self.selected_indices)

            if arr.shape[1] > int(np.max(idx)):
                arr = arr[:, idx]

        if self.scaler is not None and hasattr(self.scaler, "transform"):
            sc_in = getattr(self.scaler, "n_features_in_", None)

            if sc_in is None or int(sc_in) == arr.shape[1]:
                arr = np.asarray(
                    self.scaler.transform(arr),
                    dtype=np.float64,
                )

        return arr


class HybridPredictor:
    """Wraps the trained SVR-HGB hybrid prediction rule."""

    def __init__(
        self,
        predict_fn: Callable[[np.ndarray], np.ndarray],
        description: str = "SVR-HGB Hybrid",
    ) -> None:
        self._predict_fn = predict_fn
        self.description = description

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._predict_fn(x)


def _first_existing_path(candidates: list[str]) -> str | None:
    for fname in candidates:
        path = os.path.normpath(os.path.join(MODELS_DIR, fname))

        if os.path.exists(path):
            return path

    return None


def _extract_feature_names(
    raw_obj: Any,
    feature_names_files: list[str],
) -> list[str] | None:

    if isinstance(raw_obj, dict):
        for key in ("selected_features", "features", "feature_names"):
            val = raw_obj.get(key)

            if isinstance(val, (list, tuple)) and len(val) > 0:
                return [str(item) for item in val]

    names_path = _first_existing_path(feature_names_files)

    if names_path and os.path.exists(names_path):
        with open(names_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list) and len(data) > 0:
            return [str(item) for item in data]

        if isinstance(data, dict):
            for key in ("selected_features", "features", "feature_names"):
                val = data.get(key)

                if isinstance(val, (list, tuple)) and len(val) > 0:
                    return [str(item) for item in val]

    return None


def _align_features_by_name(
    feature_map: dict[str, float],
    expected_names: list[str] | None,
    expected_len: int,
) -> np.ndarray:

    if not expected_names:
        raise HTTPException(
            status_code=400,
            detail=(
                "Named feature alignment is not available for this model; "
                "pass ordered 'features' instead."
            ),
        )

    missing = [
        name for name in expected_names
        if name not in feature_map
    ]

    if missing:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Missing {len(missing)} required feature(s), "
                f"e.g.: {missing[:5]}"
            ),
        )

    ordered: list[float] = []

    for name in expected_names:
        val = feature_map[name]

        try:
            ordered.append(float(val))
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Feature '{name}' must be numeric, got {val!r}.",
            ) from exc

    if len(ordered) != expected_len:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {expected_len} features, got {len(ordered)}.",
        )

    return np.asarray(ordered, dtype=np.float64)


def _has_expected_features(
    obj: Any,
    expected_features: int,
) -> bool:

    if obj is None:
        return False

    if isinstance(obj, DictPreprocessor):
        x_dummy = np.zeros(
            (1, expected_features),
            dtype=np.float64,
        )

        try:
            out = obj.transform(x_dummy)

            return (
                np.asarray(out).ndim == 2
                and np.asarray(out).shape[0] == 1
                and np.asarray(out).shape[1] > 0
            )
        except Exception:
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

    x_dummy = np.zeros(
        (1, expected_features),
        dtype=np.float64,
    )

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


def _build_hybrid_estimator(
    raw_obj: dict[str, Any],
) -> HybridPredictor | None:
    """
    Builds the hybrid predictor using the original training rule:

    If hgb_low prediction < 2.0 V:
        Use hgb_low prediction directly.

    Otherwise:
        Use 0.7 * SVR prediction + 0.3 * HGB prediction.
    """

    if callable(raw_obj.get("predict")):
        return HybridPredictor(
            raw_obj["predict"],
            "custom_callable",
        )

    svr = raw_obj.get("svr")
    hgb = raw_obj.get("hgb")
    hgb_low = raw_obj.get("hgb_low")

    third = raw_obj.get("third_model") or raw_obj.get("extra")

    if svr is not None and hgb is not None:

        w_svr = float(raw_obj.get("svr_weight", 0.7))
        w_hgb = float(raw_obj.get("hgb_weight", 1.0 - w_svr))
        w_third = float(raw_obj.get("w_third", 0.0))

        threshold = raw_obj.get("low_voltage_threshold")

        def _blend(x: np.ndarray) -> np.ndarray:

            p_svr = np.asarray(
                svr.predict(x),
                dtype=np.float64,
            ).reshape(-1)

            p_hgb = np.asarray(
                hgb.predict(x),
                dtype=np.float64,
            ).reshape(-1)

            ordinary_blend = (
                w_svr * p_svr
                + w_hgb * p_hgb
            )

            if (
                hgb_low is not None
                and hasattr(hgb_low, "predict")
                and threshold is not None
            ):

                p_low = np.asarray(
                    hgb_low.predict(x),
                    dtype=np.float64,
                ).reshape(-1)

                out = np.where(
                    p_low < float(threshold),
                    p_low,
                    ordinary_blend,
                )

            else:
                out = ordinary_blend

            if (
                third is not None
                and hasattr(third, "predict")
                and w_third != 0.0
            ):
                p_third = np.asarray(
                    third.predict(x),
                    dtype=np.float64,
                ).reshape(-1)

                out = out + w_third * p_third

            return out

        return HybridPredictor(
            _blend,
            "svr_hgb_hybrid",
        )

    return None


def _load_scaler_artifact(
    path: str,
    expected_features: int,
) -> Any:

    loaded = joblib.load(path)

    if isinstance(loaded, dict) and any(
        k in loaded
        for k in (
            "imputer",
            "selected_indices",
            "scaler",
            "input_features",
        )
    ):
        wrapper = DictPreprocessor(
            loaded,
            expected_features,
        )

        if _has_expected_features(wrapper, expected_features):
            return wrapper

        return None

    if _has_expected_features(loaded, expected_features):
        return loaded

    return None


def _extract_model_and_scaler(
    raw_obj: Any,
    dict_keys: list[str],
    fallback_scaler_path: str | None,
    use_fallback_scaler: bool,
    expected_features: int,
):

    scaler = None

    if fallback_scaler_path and os.path.exists(fallback_scaler_path):
        scaler = _load_scaler_artifact(
            fallback_scaler_path,
            expected_features,
        )

    elif use_fallback_scaler:
        for candidate_path in (
            os.path.join(PREPROC_DIR, "mixed_scaler.pkl"),
            os.path.join(MODELS_DIR, "scaler_X_mixed.pkl"),
        ):
            if os.path.exists(candidate_path):
                scaler = _load_scaler_artifact(
                    candidate_path,
                    expected_features,
                )

                if scaler is not None:
                    break

    if isinstance(raw_obj, dict):

        if "scaler" in raw_obj and raw_obj["scaler"] is not None:
            if _has_expected_features(
                raw_obj["scaler"],
                expected_features,
            ):
                scaler = raw_obj["scaler"]

        hybrid = _build_hybrid_estimator(raw_obj)

        if hybrid is not None:
            return hybrid, scaler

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
        from tensorflow import keras

        return keras.models.load_model(
            path,
            compile=False,
        )

    return joblib.load(path)


def _patch_sklearn_compat(
    obj: Any,
    visited: set[int] | None = None,
) -> None:

    if obj is None or isinstance(
        obj,
        (str, bytes, int, float, bool, np.ndarray),
    ):
        return

    if visited is None:
        visited = set()

    if id(obj) in visited:
        return

    visited.add(id(obj))

    if isinstance(obj, dict):
        for v in obj.values():
            _patch_sklearn_compat(v, visited)
        return

    if isinstance(obj, (list, tuple, set)):
        for v in obj:
            _patch_sklearn_compat(v, visited)
        return

    if (
        obj.__class__.__name__ == "ColumnTransformer"
        and not hasattr(obj, "force_int_remainder_cols")
    ):
        setattr(obj, "force_int_remainder_cols", True)

    for attr in (
        "steps",
        "named_steps",
        "transformers",
        "transformers_",
        "estimator",
        "regressor",
        "model",
        "svr",
        "hgb",
        "hgb_low",
    ):
        if hasattr(obj, attr):
            try:
                _patch_sklearn_compat(
                    getattr(obj, attr),
                    visited,
                )
            except Exception:
                pass


def load_all_models() -> dict[ModelKey, dict[str, Any]]:

    registry: dict[ModelKey, dict[str, Any]] = {}

    for key, spec in MODEL_SPECS.items():

        expected_features = int(
            spec.get(
                "expected_features",
                DEFAULT_EXPECTED_FEATURES,
            )
        )

        model_path = _first_existing_path(
            spec["model_files"]
        )

        scaler_path = _first_existing_path(
            spec["scaler_files"]
        )

        entry: dict[str, Any] = {
            "model_key": key,
            "dataset": spec["dataset"],
            "algorithm": spec["algorithm"],
            "expected_features": expected_features,
            "loaded": False,
            "model_path": model_path,
            "scaler_path": scaler_path,
            "feature_names": None,
            "metrics": spec.get("metrics", {}),
            "model": None,
            "scaler": None,
            "error": None,
        }

        if model_path is None:
            entry["error"] = (
                f"No verified {expected_features}-feature "
                "model artifact configured/found."
            )

            registry[key] = entry
            continue

        try:

            raw_obj = _load_raw_artifact(model_path)

            entry["feature_names"] = _extract_feature_names(
                raw_obj,
                spec.get("feature_names_files", []),
            )

            _patch_sklearn_compat(raw_obj)

            estimator, scaler = _extract_model_and_scaler(
                raw_obj,
                spec.get(
                    "dict_estimator_keys",
                    ["model"],
                ),
                scaler_path,
                bool(
                    spec.get(
                        "use_fallback_scaler",
                        True,
                    )
                ),
                expected_features,
            )

            if estimator is None or not hasattr(estimator, "predict"):
                entry["error"] = (
                    f"Could not extract a valid estimator from "
                    f"'{model_path}'."
                )

                registry[key] = entry
                continue

            if scaler is not None:

                x_probe = scaler.transform(
                    np.zeros(
                        (1, expected_features),
                        dtype=np.float64,
                    )
                )

                probe_out = estimator.predict(x_probe)

                if np.asarray(probe_out).size < 1:
                    entry["error"] = (
                        f"Model in '{model_path}' "
                        "returned empty prediction."
                    )

                    registry[key] = entry
                    continue

            elif not _has_expected_features(
                estimator,
                expected_features,
            ):
                entry["error"] = (
                    f"Model in '{model_path}' does not accept "
                    f"{expected_features} features."
                )

                registry[key] = entry
                continue

            entry["model"] = estimator
            entry["scaler"] = scaler
            entry["loaded"] = True

            logger.info(
                "Loaded %s (%d features, named_cols=%d) "
                "from %s (has_scaler=%s)",
                key,
                expected_features,
                len(entry["feature_names"])
                if entry["feature_names"]
                else 0,
                model_path,
                scaler is not None,
            )

        except Exception as exc:

            entry["error"] = str(exc)

            logger.exception(
                "Failed to load %s: %s",
                key,
                exc,
            )

        registry[key] = entry

    return registry


app = FastAPI(
    title="Metal-Ion Battery Voltage Prediction API",
    version="2.5.0",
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
        description=(
            "Target model key: mixed_krr, mixed_dnn, mixed_svr, "
            "li_krr, li_dnn, li_svr, li_hybrid"
        ),
    )

    features: list[float] | None = Field(
        default=None,
        description=(
            "Ordered input feature vector matching expected_features."
        ),
    )

    feature_map: dict[str, float] | None = Field(
        default=None,
        description=(
            "Optional mapping of feature names to values, "
            "automatically aligned to model feature order."
        ),
    )

    @model_validator(mode="after")
    def validate_input_source(self) -> "PredictionRequest":

        if self.features is None and self.feature_map is None:
            raise ValueError(
                "Provide either 'features' or 'feature_map'."
            )

        if self.features is not None and self.feature_map is not None:
            raise ValueError(
                "Provide either 'features' or 'feature_map', not both."
            )

        if self.features is not None and len(self.features) == 0:
            raise ValueError("'features' cannot be empty.")

        if self.feature_map is not None and len(self.feature_map) == 0:
            raise ValueError("'feature_map' cannot be empty.")

        return self


class PredictionResponse(BaseModel):

    model: ModelKey
    dataset: str
    algorithm: str
    predicted_voltage_v: float
    features_used: int
    aligned_by_name: bool = False


@app.get("/")
def root():

    return {
        "message": "Metal-Ion Battery Voltage Prediction API",
        "version": "2.5.0",
    }


@app.get("/health")
def health():

    loaded = [
        k
        for k, v in MODEL_REGISTRY.items()
        if v["loaded"]
    ]

    return {
        "status": "healthy" if loaded else "degraded",
        "loaded_models": loaded,
        "loaded_count": len(loaded),
    }


@app.get("/models")
@app.get("/api/metrics")
def get_models():

    return {
        k: {
            "dataset": v["dataset"],
            "algorithm": v["algorithm"],
            "expected_features": v["expected_features"],
            "has_feature_names": v["feature_names"] is not None,
            "feature_names_count": (
                len(v["feature_names"])
                if v["feature_names"]
                else 0
            ),
            "loaded": v["loaded"],
            "model_path": v["model_path"],
            "scaler_path": v["scaler_path"],
            "metrics": v["metrics"],
            "error": v["error"],
        }
        for k, v in MODEL_REGISTRY.items()
    }


@app.get("/models/{model_key}/features")
def get_model_features(model_key: ModelKey):

    entry = MODEL_REGISTRY[model_key]

    return {
        "model": model_key,
        "expected_features": entry["expected_features"],
        "has_feature_names": entry["feature_names"] is not None,
        "feature_names": entry["feature_names"],
    }


@app.post("/predict", response_model=PredictionResponse)
@app.post("/api/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest):

    entry = MODEL_REGISTRY[payload.model]

    if not entry["loaded"] or entry["model"] is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{payload.model}' is not currently loaded. "
                "Check GET /models."
            ),
        )

    expected_len = int(entry["expected_features"])
    aligned_by_name = False

    if payload.feature_map is not None:

        arr = _align_features_by_name(
            payload.feature_map,
            entry["feature_names"],
            expected_len,
        )

        aligned_by_name = True

    else:

        assert payload.features is not None

        if len(payload.features) != expected_len:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Model '{payload.model}' expects "
                    f"{expected_len} features, "
                    f"got {len(payload.features)}."
                ),
            )

        arr = np.asarray(
            payload.features,
            dtype=np.float64,
        )

    if not np.all(np.isfinite(arr)):
        raise HTTPException(
            status_code=400,
            detail="Features must contain only finite numbers.",
        )

    try:

        x_2d = arr.reshape(1, -1)

        if (
            entry["feature_names"]
            and len(entry["feature_names"]) == x_2d.shape[1]
        ):
            x_in: Any = pd.DataFrame(
                x_2d,
                columns=entry["feature_names"],
            )
        else:
            x_in = x_2d

        if entry["scaler"] is not None:
            x_in = entry["scaler"].transform(x_in)

        pred = entry["model"].predict(x_in)

        voltage = float(
            np.asarray(pred).reshape(-1)[0]
        )

        if not np.isfinite(voltage):
            raise ValueError(
                "Non-finite prediction returned."
            )

        return PredictionResponse(
            model=payload.model,
            dataset=entry["dataset"],
            algorithm=entry["algorithm"],
            predicted_voltage_v=round(voltage, 4),
            features_used=expected_len,
            aligned_by_name=aligned_by_name,
        )

    except HTTPException:
        raise

    except Exception as exc:

        logger.exception(
            "Inference failed for %s: %s",
            payload.model,
            exc,
        )

        raise HTTPException(
            status_code=500,
            detail="Inference failed.",
        ) from exc
