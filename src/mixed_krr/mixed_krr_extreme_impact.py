import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

p = "results/mixed_krr_final_tuning/predictions.csv"
d = pd.read_csv(p)

def metrics(data, name):
    mae = mean_absolute_error(data.Actual, data.Predicted)
    rmse = np.sqrt(mean_squared_error(data.Actual, data.Predicted))
    r2 = r2_score(data.Actual, data.Predicted)

    print(f"\n{name}")
    print("-" * 40)
    print(f"Samples: {len(data)}")
    print(f"MAE: {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R2: {r2:.6f}")

d["Absolute_Error"] = (d.Actual - d.Predicted).abs()

metrics(d, "ALL TEST RECORDS")

# Diagnostic only: exclude actual voltages above 8 V.
normal = d[d.Actual <= 8]

metrics(normal, "DIAGNOSTIC: ACTUAL VOLTAGE <= 8 V")

print("\nNumber of records above 8 V:", (d.Actual > 8).sum())
print("Number of records below -2 V:", (d.Actual < -2).sum())
print("Maximum absolute error:", d.Absolute_Error.max())