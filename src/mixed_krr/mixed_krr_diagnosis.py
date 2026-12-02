
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\CRYSTAL")
RESULTS = ROOT / "results" / "mixed_krr_final_tuning"
TARGET = "average_voltage"


def main():
    print("MIXED KRR PERFORMANCE DIAGNOSIS")

    data = pd.read_csv(ROOT / "battery_mixed_features.csv")
    selected = pd.read_csv(
        RESULTS / "selected_features.csv"
    )["Selected_Feature"].tolist()

    predictions = pd.read_csv(RESULTS / "predictions.csv")

    data.columns = data.columns.astype(str).str.strip()
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna(subset=[TARGET])

    X = data[selected].copy()
    y = data[TARGET].copy()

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
        raise ValueError("Prediction and test row counts do not match.")

    actual = predictions["Actual"].to_numpy()
    predicted = predictions["Predicted"].to_numpy()

    # Confirm that predictions correspond to the same test split.
    if not np.allclose(actual, y_test.to_numpy(), rtol=1e-8, atol=1e-8):
        raise ValueError(
            "Test row order does not match. Stopping to avoid incorrect analysis."
        )

    report = pd.DataFrame({
        "Actual": actual,
        "Predicted": predicted
    })

    report["Error"] = report["Actual"] - report["Predicted"]
    report["Absolute_Error"] = report["Error"].abs()
    report["Squared_Error"] = report["Error"] ** 2

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    print("\nOVERALL TEST PERFORMANCE")
    print("------------------------")
    print("Test rows:", len(report))
    print(f"MAE: {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R2: {r2:.6f} ({r2 * 100:.2f}%)")

    print("\nTARGET DISTRIBUTION")
    print("-------------------")
    print(data[TARGET].describe().round(4))

    # Performance across target-value ranges.
    report["Target_Range"] = pd.qcut(
        report["Actual"],
        q=5,
        duplicates="drop"
    )

    range_results = report.groupby(
        "Target_Range", observed=True
    ).agg(
        Samples=("Actual", "size"),
        Mean_Actual=("Actual", "mean"),
        Mean_Predicted=("Predicted", "mean"),
        MAE=("Absolute_Error", "mean"),
        RMSE=("Squared_Error", lambda x: np.sqrt(x.mean()))
    ).reset_index()

    print("\nPERFORMANCE BY ACTUAL VOLTAGE RANGE")
    print("-----------------------------------")
    print(range_results.to_string(index=False))

    # Identify extreme target values using the IQR rule.
    q1 = data[TARGET].quantile(0.25)
    q3 = data[TARGET].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = data[
        (data[TARGET] < lower) | (data[TARGET] > upper)
    ]

    print("\nTARGET OUTLIER CHECK")
    print("--------------------")
    print("IQR lower boundary:", round(lower, 4))
    print("IQR upper boundary:", round(upper, 4))
    print("Potential outlier rows:", len(outliers))
    print("These rows are being identified only, NOT removed.")

    # Contribution of the largest errors to total squared error.
    worst_count = max(1, int(np.ceil(len(report) * 0.05)))
    worst = report.nlargest(worst_count, "Absolute_Error")

    contribution = (
        worst["Squared_Error"].sum()
        / report["Squared_Error"].sum()
    ) * 100

    print("\nLARGEST ERROR CONTRIBUTION")
    print("--------------------------")
    print("Worst 5% of test predictions:", worst_count)
    print(f"Share of total squared error: {contribution:.2f}%")

    output = ROOT / "results" / "mixed_krr_diagnosis"
    output.mkdir(parents=True, exist_ok=True)

    report.to_csv(output / "all_test_errors.csv", index=False)
    range_results.to_csv(
        output / "performance_by_voltage_range.csv", index=False
    )
    worst.to_csv(output / "worst_5_percent_predictions.csv", index=False)

    print("\nDIAGNOSTIC FILES SAVED:")
    print(output)
    print("1. all_test_errors.csv")
    print("2. performance_by_voltage_range.csv")
    print("3. worst_5_percent_predictions.csv")

    print("\nDiagnosis completed.")


if __name__ == "__main__":
    main()
