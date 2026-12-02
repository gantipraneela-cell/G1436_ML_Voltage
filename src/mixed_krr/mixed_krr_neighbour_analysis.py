from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import NearestNeighbors

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"

EXTREME_ROWS = [4917, 852, 6639, 592]


def main():
    print("MIXED KRR - NEAREST NEIGHBOUR ANALYSIS")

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

    selected = pd.read_csv(selected_file)[
        "Selected_Feature"
    ].tolist()

    selected = [c for c in selected if c in X_train.columns]

    numeric = X_train[selected].select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical = [
        c for c in selected if c not in numeric
    ]

    transformers = []

    if numeric:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric
        ))

    if categorical:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )),
                ("scaler", StandardScaler())
            ]),
            categorical
        ))

    preprocessing = ColumnTransformer(transformers)

    train_transformed = preprocessing.fit_transform(
        X_train[selected]
    )

    test_transformed = preprocessing.transform(
        X_test[selected]
    )

    nn = NearestNeighbors(
        n_neighbors=10,
        metric="euclidean",
        n_jobs=-1
    )

    nn.fit(train_transformed)

    distances, positions = nn.kneighbors(test_transformed)

    summaries = []
    neighbour_records = []

    for source_idx in EXTREME_ROWS:
        if source_idx not in X_test.index:
            print("Missing test row:", source_idx)
            continue

        test_position = X_test.index.get_loc(source_idx)
        actual = y_test.loc[source_idx]
        ion = X_test.loc[source_idx].get("working_ion", "Unknown")

        print("\n" + "=" * 65)
        print("SOURCE ROW:", source_idx)
        print("WORKING ION:", ion)
        print("ACTUAL VOLTAGE:", actual)

        rows = []

        for rank, (dist, pos) in enumerate(
            zip(distances[test_position], positions[test_position]),
            start=1
        ):
            train_idx = X_train.index[pos]
            neighbour_voltage = y_train.loc[train_idx]

            rows.append({
                "Rank": rank,
                "Training_Row": train_idx,
                "Distance": dist,
                "Working_Ion": X_train.loc[
                    train_idx
                ].get("working_ion", "Unknown"),
                "Training_Voltage": neighbour_voltage
            })

        result = pd.DataFrame(rows)
        print("\n10 NEAREST TRAINING RECORDS")
        print(result.to_string(index=False))

        neighbour_voltages = result["Training_Voltage"]

        summaries.append({
            "Test_Row": source_idx,
            "Actual_Voltage": actual,
            "Nearest_Distance": distances[test_position][0],
            "Neighbour_Median_Voltage": neighbour_voltages.median(),
            "Neighbour_Min_Voltage": neighbour_voltages.min(),
            "Neighbour_Max_Voltage": neighbour_voltages.max()
        })

        for row in rows:
            row["Test_Row"] = source_idx
            neighbour_records.append(row)

    output = ROOT / "results" / "mixed_krr_final_tuning"

    pd.DataFrame(summaries).to_csv(
        output / "neighbour_summary.csv", index=False
    )

    pd.DataFrame(neighbour_records).to_csv(
        output / "nearest_training_records.csv", index=False
    )

    print("\nFINAL NEIGHBOUR SUMMARY")
    print(pd.DataFrame(summaries).to_string(index=False))
    print("\nSaved neighbour analysis files.")


if __name__ == "__main__":
    main()