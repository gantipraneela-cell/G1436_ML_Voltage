from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"

# Load the final trained DNN
model = tf.keras.models.load_model(
    MODEL_DIR / "model.keras",
    compile=False
)

# Load saved preprocessing
preprocessor = joblib.load(
    MODEL_DIR / "preprocessor.pkl"
)

input_features = preprocessor["input_features"]
selected_features = preprocessor["selected_features"]
selected_indices = preprocessor["selected_indices"]

imputer = preprocessor["imputer"]
scaler = preprocessor["scaler"]


def predict_voltage(features):

    # Check required input descriptors
    missing = [
        name for name in input_features
        if name not in features
    ]

    if missing:
        raise ValueError(
            f"Missing {len(missing)} required features. "
            f"Examples: {missing[:5]}"
        )

    # Arrange features in training order
    X = pd.DataFrame(
        [features],
        columns=input_features
    )

    X = X.apply(pd.to_numeric, errors="raise")

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if X.isna().all(axis=1).any():
        raise ValueError("No valid input descriptors.")

    # Apply original preprocessing
    X = imputer.transform(X)
    X = scaler.transform(X)

    # Select the final 250 features
    X = X[:, selected_indices]

    X = X.astype(np.float32)

    # Predict voltage
    prediction = model.predict(X, verbose=0)

    voltage = float(prediction.reshape(-1)[0])

    return {
        "model": "DNN",
        "working_ion": "Li",
        "predicted_voltage": voltage,
        "unit": "V",
        "within_training_voltage_range": (
            0 <= voltage < 6
        )
    }


if __name__ == "__main__":

    print("DNN model loaded successfully.")
    print("Required descriptors:", len(input_features))
    print("Selected features:", len(selected_features))
    print("Model input shape:", model.input_shape)
    print("Model output shape:", model.output_shape)
    print("Prediction module ready.")
    