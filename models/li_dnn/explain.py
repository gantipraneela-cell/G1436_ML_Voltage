import numpy as np
import pandas as pd
import shap

from functools import lru_cache

from predict import (
    ROOT,
    model,
    input_features,
    selected_features,
    selected_indices,
    imputer,
    scaler,
    predict_voltage
)


def transform(frame):

    X = frame[input_features].apply(
        pd.to_numeric, errors="raise"
    )

    X = X.replace(
        [np.inf, -np.inf], np.nan
    )

    X = imputer.transform(X)
    X = scaler.transform(X)

    return X[:, selected_indices].astype(
        np.float32
    )


@lru_cache(maxsize=1)
def get_explainer():

    df = pd.read_csv(
        ROOT / "dataset" / "Li_pairs_v7.csv"
    )

    splits = np.load(
        ROOT / "dataset" / "li_v4_splits.npz"
    )

    train = df.iloc[splits["train_idx"]]

    train = train[
        (train["average_voltage"] >= 0)
        & (train["average_voltage"] < 6)
    ]

    background = train.sample(
        n=200,
        random_state=21
    )

    background = transform(background)

    explainer = shap.GradientExplainer(
        model,
        background
    )

    base_value = float(
        model.predict(
            background,
            verbose=0
        ).mean()
    )

    return explainer, base_value


def explain_voltage(features, top_k=10):

    prediction = predict_voltage(features)

    frame = pd.DataFrame(
        [features],
        columns=input_features
    )

    X = transform(frame)

    explainer, base_value = get_explainer()

    values = explainer.shap_values(
        X,
        nsamples=2000,
        rseed=21
    )

    values = np.asarray(values).reshape(-1)

    assert len(values) == len(selected_features)
    assert np.isfinite(values).all()

    order = np.argsort(
        np.abs(values)
    )[::-1][:top_k]

    explanations = []

    for i in order:

        explanations.append({
            "feature": selected_features[i],

            "shap_value": float(values[i]),

            "effect": (
                "increases_voltage"
                if values[i] > 0
                else "decreases_voltage"
                if values[i] < 0
                else "neutral"
            )
        })

    reconstructed = float(
        base_value + values.sum()
    )

    return {
        **prediction,

        "base_voltage": base_value,

        "top_features": explanations,

        "reconstruction_error": abs(
            prediction["predicted_voltage"]
            - reconstructed
        ),

        "explanation_method": "Gradient SHAP"
    }


if __name__ == "__main__":

    import json

    with open(ROOT / "sample_input.json") as f:

        sample = json.load(f)

    result = explain_voltage(sample)

    print("\nFINAL DNN EXPLAINABILITY TEST\n")

    print(
        "Predicted voltage:",
        round(result["predicted_voltage"], 4),
        "V"
    )

    print(
        "Base voltage:",
        round(result["base_voltage"], 4),
        "V"
    )

    print("\nTop 10 contributing features:\n")

    for item in result["top_features"]:

        print(
            item["feature"],
            ":",
            round(item["shap_value"], 4),
            "V"
        )

    print(
        "\nSHAP reconstruction error:",
        round(result["reconstruction_error"], 4)
    )

    print("\nSHAP explanation test: PASSED")