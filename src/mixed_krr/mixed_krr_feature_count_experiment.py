
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"

FEATURE_COUNTS = [50, 75, 100, 119]
ALPHA = 0.1
GAMMA = 0.003


def main():
    print("MIXED KRR - FEATURE COUNT EXPERIMENT")
    print("Training-only feature screening")
    print("90:10 split | 5-fold CV")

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

    numeric = X_train.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical = [
        c for c in X_train.columns if c not in numeric
    ]

    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Available features:", len(X_train.columns))

    # Feature ranking using training data only.
    num_values = SimpleImputer(
        strategy="median"
    ).fit_transform(X_train[numeric])

    X_rank = pd.DataFrame(
        num_values,
        columns=numeric,
        index=X_train.index
    )

    if categorical:
        cat_values = SimpleImputer(
            strategy="most_frequent"
        ).fit_transform(X_train[categorical])

        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        cat_values = encoder.fit_transform(cat_values)

        X_cat = pd.DataFrame(
            cat_values,
            columns=encoder.get_feature_names_out(categorical),
            index=X_train.index
        )

        X_rank = pd.concat([X_rank, X_cat], axis=1)

    forest = ExtraTreesRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    forest.fit(X_rank, y_train)

    importance = pd.Series(
        forest.feature_importances_,
        index=X_rank.columns
    )

    original_scores = {}

    for feature in X_train.columns:
        if feature in numeric:
            score = importance.get(feature, 0)
        else:
            score = importance[
                importance.index.str.startswith(feature + "_")
            ].sum()

        original_scores[feature] = score

    ranking = sorted(
        original_scores,
        key=original_scores.get,
        reverse=True
    )

    print("Feature ranking completed.")

    # Use the same tuning sample for every feature count.
    sample_size = min(2000, len(X_train))

    X_tune_all = X_train.sample(
        n=sample_size, random_state=42
    )
    y_tune = y_train.loc[X_tune_all.index]

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []

    for count in FEATURE_COUNTS:
        selected = ranking[:min(count, len(ranking))]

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

        print(
            f"\nTesting {len(selected)} features "
            f"with 5-fold CV..."
        )

        scores = cross_val_score(
            model,
            X_tune_all[selected],
            y_tune,
            scoring="neg_mean_absolute_error",
            cv=cv,
            n_jobs=1
        )

        cv_mae = -scores.mean()

        print("Feature count:", len(selected))
        print("Fold MAE:", np.round(-scores, 6))
        print("Mean CV MAE:", cv_mae)

        results.append({
            "Features": len(selected),
            "Alpha": ALPHA,
            "Gamma": GAMMA,
            "CV_MAE": cv_mae
        })

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("CV_MAE")

    output = ROOT / "results" / "mixed_krr_final_tuning"
    output.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        output / "feature_count_comparison.csv",
        index=False
    )

    print("\n========== FEATURE COUNT RESULTS ==========")
    print(results_df.to_string(index=False))

    best_count = int(results_df.iloc[0]["Features"])
    best_features = ranking[:best_count]

    print("\nBEST FEATURE COUNT:", best_count)

    # Final fit on all training rows; test set used only here.
    selected_numeric = [
        c for c in best_features if c in numeric
    ]

    selected_categorical = [
        c for c in best_features if c in categorical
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

    final_model = Pipeline([
        ("preprocessing", ColumnTransformer(transformers)),
        ("krr", KernelRidge(
            kernel="rbf",
            alpha=ALPHA,
            gamma=GAMMA
        ))
    ])

    final_model.fit(
        X_train[best_features],
        y_train
    )

    predictions = final_model.predict(
        X_test[best_features]
    )

    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score
    )

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("\n========== FINAL TEST RESULTS ==========")
    print("Selected features:", best_count)
    print("Alpha:", ALPHA)
    print("Gamma:", GAMMA)
    print("Test MAE:", mae)
    print("Test RMSE:", rmse)
    print("Test R2:", r2)
    print("Test R2 Percentage:", r2 * 100)

    pd.DataFrame({
        "Selected_Feature": best_features
    }).to_csv(
        output / "best_feature_count_features.csv",
        index=False
    )

    pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": predictions
    }).to_csv(
        output / "feature_count_predictions.csv",
        index=False
    )

    print("\nSaved all experiment results.")


if __name__ == "__main__":
    main()
