
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"

ALPHA = 0.1
GAMMA = 0.003


def main():
    print("EXTRA TREES FEATURE SELECTION + MIXED KRR")
    print("90:10 split | No PCA | No MinMax")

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

    numeric = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X_train.columns if c not in numeric]

    # Prepare numeric data for Extra Trees feature ranking.
    num_imputer = SimpleImputer(strategy="median")
    X_num = pd.DataFrame(
        num_imputer.fit_transform(X_train[numeric]),
        columns=numeric,
        index=X_train.index
    )

    # One-hot encode categorical data for Extra Trees.
    if categorical:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        X_cat_values = cat_imputer.fit_transform(X_train[categorical])

        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
        X_cat_values = encoder.fit_transform(X_cat_values)

        cat_names = encoder.get_feature_names_out(categorical)
        X_cat = pd.DataFrame(
            X_cat_values,
            columns=cat_names,
            index=X_train.index
        )
    else:
        X_cat = pd.DataFrame(index=X_train.index)

    X_rank = pd.concat([X_num, X_cat], axis=1)

    print("Training Extra Trees for feature importance...")
    extra_trees = ExtraTreesRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=2
    )
    extra_trees.fit(X_rank, y_train)

    importance = pd.DataFrame({
        "feature": X_rank.columns,
        "importance": extra_trees.feature_importances_
    }).sort_values("importance", ascending=False)

    # Aggregate one-hot importance back to original columns.
    original_importance = []
    for feature in X.columns:
        if feature in numeric:
            score = importance.loc[
                importance["feature"] == feature, "importance"
            ].sum()
        else:
            score = importance.loc[
                importance["feature"].str.startswith(feature + "_"),
                "importance"
            ].sum()

        original_importance.append({
            "feature": feature,
            "importance": score
        })

    ranking = pd.DataFrame(original_importance).sort_values(
        "importance", ascending=False
    )

    output = ROOT / "results" / "mixed_krr_extra_trees"
    output.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(output / "feature_importance.csv", index=False)

    results = []

    for count in [25, 50, 75, 100, len(X.columns)]:
        selected = ranking.head(min(count, len(X.columns)))["feature"].tolist()

        selected_numeric = [
            c for c in selected if c in numeric
        ]
        selected_categorical = [
            c for c in selected if c in categorical
        ]

        transformers = []

        if selected_numeric:
            transformers.append((
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]),
                selected_numeric
            ))

        if selected_categorical:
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
                selected_categorical
            ))

        preprocessing = ColumnTransformer(transformers)

        model = Pipeline([
            ("preprocessing", preprocessing),
            ("krr", KernelRidge(
                kernel="rbf",
                alpha=ALPHA,
                gamma=GAMMA
            ))
        ])

        model.fit(X_train[selected], y_train)
        predictions = model.predict(X_test[selected])

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        results.append({
            "Selected_Features": len(selected),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "R2_Percentage": r2 * 100
        })

        print(
            f"\nFeatures: {len(selected)}"
            f"\nMAE: {mae:.6f}"
            f"\nRMSE: {rmse:.6f}"
            f"\nR2: {r2:.6f} ({r2 * 100:.2f}%)"
        )

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        output / "extra_trees_mixed_krr_results.csv",
        index=False
    )

    print("\n========== FINAL HYBRID RESULTS ==========")
    print(results_df.to_string(index=False))
    print("\nSaved in:", output)


if __name__ == "__main__":
    main()
