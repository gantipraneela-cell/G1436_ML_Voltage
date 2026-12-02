
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(r"C:\CRYSTAL")
RESULTS = ROOT / "results" / "mixed_krr_final_tuning"

def main():
    print("MIXED KRR FINAL MODEL EVALUATION")

    file = RESULTS / "predictions.csv"

    if not file.exists():
        print("ERROR: predictions.csv not found.")
        return

    df = pd.read_csv(file)
    actual = df["Actual"]
    predicted = df["Predicted"]
    residuals = actual - predicted

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    print("\nFINAL TEST METRICS")
    print("------------------")
    print(f"Test samples: {len(df)}")
    print(f"MAE: {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R2: {r2:.6f}")
    print(f"R2 percentage: {r2 * 100:.2f}%")

    # Graph 1: Actual vs Predicted
    plt.figure(figsize=(8, 6))
    plt.scatter(actual, predicted, alpha=0.5)
    minimum = min(actual.min(), predicted.min())
    maximum = max(actual.max(), predicted.max())
    plt.plot([minimum, maximum], [minimum, maximum], linestyle="--")
    plt.xlabel("Actual Voltage")
    plt.ylabel("Predicted Voltage")
    plt.title("Mixed KRR: Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(RESULTS / "actual_vs_predicted.png", dpi=300)
    plt.close()

    # Graph 2: Residual distribution
    plt.figure(figsize=(8, 6))
    plt.hist(residuals, bins=40)
    plt.xlabel("Prediction Error (Actual - Predicted)")
    plt.ylabel("Frequency")
    plt.title("Mixed KRR: Residual Distribution")
    plt.tight_layout()
    plt.savefig(RESULTS / "residual_distribution.png", dpi=300)
    plt.close()

    # Graph 3: Residuals vs Predicted
    plt.figure(figsize=(8, 6))
    plt.scatter(predicted, residuals, alpha=0.5)
    plt.axhline(y=0, linestyle="--")
    plt.xlabel("Predicted Voltage")
    plt.ylabel("Residual")
    plt.title("Mixed KRR: Residuals vs Predicted")
    plt.tight_layout()
    plt.savefig(RESULTS / "residuals_vs_predicted.png", dpi=300)
    plt.close()

    print("\nGRAPHS SAVED:")
    print("1. actual_vs_predicted.png")
    print("2. residual_distribution.png")
    print("3. residuals_vs_predicted.png")

    print("\nEvaluation completed successfully.")
    print("Results folder:", RESULTS)


if __name__ == "__main__":
    main()
