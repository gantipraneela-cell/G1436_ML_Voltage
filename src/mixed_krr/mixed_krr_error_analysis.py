
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

ROOT = Path(r"C:\CRYSTAL")
RESULTS = ROOT / "results" / "mixed_krr_final_tuning"
TARGET = "average_voltage"


def main():
    print("MIXED KRR WORST-PREDICTION ANALYSIS")

    df = pd.read_csv(ROOT / "battery_mixed_features.csv")
    df.columns = df.columns.astype(str).str.strip()

    selected = pd.read_csv(
        RESULTS / "selected_features.csv"
    )["Selected_Feature"].tolist()

    predictions = pd.read_csv(RESULTS / "predictions.csv")

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])

    X = df[selected].copy()
    y = df[TARGET].copy()

    for col in X.columns:
        if X[col].dtype == "object":
            converted = pd.to_numeric(X[col], errors="coerce")
            if converted.notna().mean() >= 0.9:
                X[col] = converted

    X = X.loc[:, X.nunique(dropna=True) > 1]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42
    )

    if len(predictions) != len(y_test):
        raise ValueError("Test row count mismatch.")

    actual = predictions["Actual"].to_numpy()
    predicted = predictions["Predicted"].to_numpy()

    if not np.allclose(actual, y_test.to_numpy()):
        raise ValueError("Test order mismatch. Stopping.")

    report = X_test.copy()
    report["Actual"] = actual
    report["Predicted"] = predicted
    report["Error"] = actual - predicted
    report["Absolute_Error"] = np.abs(actual - predicted)

    q1 = y.quantile(0.25)
    q3 = y.quantile(0.75)
    upper = q3 + 1.5 * (q3 - q1)

    worst_count = max(1, int(np.ceil(len(report) * 0.05)))
    worst = report.nlargest(worst_count, "Absolute_Error")

    extreme = report[report["Actual"] > upper]
    ordinary = report[report["Actual"] <= upper]

    print("\nERROR GROUP ANALYSIS")
    print("--------------------")
    print("Worst 5% samples:", len(worst))
    print("Potential extreme test samples:", len(extreme))
    print("Upper IQR boundary:", round(upper, 4))

    print("\nWORST 35 PREDICTIONS")
    print("--------------------")
    print(
        worst[["Actual", "Predicted", "Error", "Absolute_Error"]]
        .to_string(index=False)
    )

    print("\nERROR BY EXTREME TARGET GROUP")
    print("-----------------------------")
    if len(extreme):
        print("Extreme group MAE:", extreme["Absolute_Error"].mean())
    if len(ordinary):
        print("Other group MAE:", ordinary["Absolute_Error"].mean())

    print("\nFEATURE VALUES OF WORST PREDICTIONS")
    print("-----------------------------------")
    print(worst[selected[:10]].head(10).to_string(index=False))

    output = ROOT / "results" / "mixed_krr_error_analysis"
    output.mkdir(parents=True, exist_ok=True)

    worst.to_csv(output / "worst_predictions_with_features.csv")
    extreme.to_csv(output / "extreme_target_test_rows.csv")
    report.to_csv(output / "complete_test_data_with_features.csv")

    print("\nSaved diagnostic files in:")
    print(output)


if __name__ == "__main__":
    main()

