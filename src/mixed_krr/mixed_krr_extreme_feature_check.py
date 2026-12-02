from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"

def main():
    print("MIXED KRR - EXTREME FEATURE DISTRIBUTION CHECK")

    df = pd.read_csv(ROOT / "battery_mixed_features.csv")
    df.columns = df.columns.astype(str).str.strip()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])

    excluded = {
        "average_voltage", "energy_grav", "energy_vol",
        "capacity_grav", "capacity_vol", "max_voltage_step",
        "num_steps", "max_delta_volume"
    }

    leakage = (
        "voltage", "energy", "capacity",
        "discharge", "charge", "current", "cycle"
    )

    features = [
        c for c in df.columns
        if c not in excluded
        and not any(term in c.lower() for term in leakage)
    ]

    X = df[features].copy()
    y = df[TARGET].copy()

    for c in X.columns:
        if X[c].dtype == "object":
            converted = pd.to_numeric(X[c], errors="coerce")
            if converted.notna().mean() >= 0.9:
                X[c] = converted

    X = X.loc[:, X.nunique(dropna=True) > 1]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42
    )

    selected_file = (
        ROOT / "results" / "mixed_krr_final_tuning"
        / "selected_features.csv"
    )
    selected = pd.read_csv(selected_file)["Selected_Feature"].tolist()
    selected = [c for c in selected if c in X_train.columns]

    extreme_mask = (y_test > 8) | (y_test < -2)
    extreme_indices = y_test.index[extreme_mask]

    print("\nTraining rows:", len(X_train))
    print("Test rows:", len(X_test))
    print("Selected features available:", len(selected))
    print("Extreme test records:", len(extreme_indices))

    summary = []

    for idx in extreme_indices:
        row = X_test.loc[idx]
        actual = y_test.loc[idx]
        ion = row.get("working_ion", "Unknown")

        print("\n" + "=" * 65)
        print("SOURCE ROW:", idx)
        print("WORKING ION:", ion)
        print("ACTUAL VOLTAGE:", actual)

        outside = []
        unknown = []
        deviations = []

        for col in selected:
            train_col = X_train[col]
            value = row[col]

            if pd.isna(value):
                continue

            if pd.api.types.is_numeric_dtype(train_col):
                vals = pd.to_numeric(train_col, errors="coerce").dropna()

                if len(vals) == 0:
                    continue

                low = vals.min()
                high = vals.max()
                q1 = vals.quantile(0.25)
                q3 = vals.quantile(0.75)
                iqr = q3 - q1

                if value < low or value > high:
                    outside.append(
                        (col, value, low, high)
                    )

                distance = max(low - value, value - high, 0)
                scale = iqr if iqr > 1e-12 else vals.std()

                if pd.notna(scale) and scale > 1e-12:
                    deviations.append(
                        (col, distance / scale, value, low, high)
                    )
            else:
                known = set(train_col.dropna().astype(str))
                if str(value) not in known:
                    unknown.append((col, value))

        print("Selected numeric features outside training min/max:",
              len(outside))
        print("Unseen categorical feature values:", len(unknown))

        if outside:
            print("\nOUT-OF-RANGE FEATURES:")
            for item in outside[:20]:
                print(item)

        if unknown:
            print("\nUNSEEN CATEGORICAL VALUES:")
            for item in unknown:
                print(item)

        deviations.sort(key=lambda x: x[1], reverse=True)

        print("\nLARGEST FEATURE DEVIATIONS:")
        for item in deviations[:10]:
            print(item)

        summary.append({
            "Source_Row_Index": idx,
            "Working_Ion": ion,
            "Actual_Voltage": actual,
            "Out_of_Range_Features": len(outside),
            "Unseen_Categorical_Values": len(unknown)
        })

    output = (
        ROOT / "results" / "mixed_krr_final_tuning"
        / "extreme_feature_check.csv"
    )

    pd.DataFrame(summary).to_csv(output, index=False)

    print("\nSUMMARY")
    print(pd.DataFrame(summary).to_string(index=False))
    print("\nSaved:", output)

if __name__ == "__main__":
    main()