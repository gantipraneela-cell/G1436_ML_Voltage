from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"

def main():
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

    for c in X.columns:
        if X[c].dtype == "object":
            converted = pd.to_numeric(X[c], errors="coerce")
            if converted.notna().mean() >= 0.9:
                X[c] = converted

    X = X.loc[:, X.nunique(dropna=True) > 1]

    selected_file = (
        ROOT / "results" / "mixed_krr_final_tuning"
        / "selected_features.csv"
    )

    selected = pd.read_csv(selected_file)[
        "Selected_Feature"
    ].tolist()

    selected = [c for c in selected if c in X.columns]

    pairs = [(4917, 4907), (6639, 6641)]

    for row_a, row_b in pairs:
        print("\n" + "=" * 60)
        print("COMPARING ROWS:", row_a, "AND", row_b)

        print("Target A:", df.loc[row_a, TARGET])
        print("Target B:", df.loc[row_b, TARGET])

        for label, columns in [
            ("ALL FEATURES", X.columns.tolist()),
            ("SELECTED FEATURES", selected)
        ]:
            a = X.loc[row_a, columns]
            b = X.loc[row_b, columns]

            equal = a.eq(b) | (a.isna() & b.isna())
            different = ~equal

            print("\n", label)
            print("Total features:", len(columns))
            print("Identical:", int(equal.sum()))
            print("Different:", int(different.sum()))

            if different.any():
                differences = pd.DataFrame({
                    "Row_A": a[different],
                    "Row_B": b[different]
                })
                print("\nDIFFERING FEATURES:")
                print(differences.to_string())

if __name__ == "__main__":
    main()