
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"


def main():
    print("FINAL MIXED KRR TUNING - EXTRA TREES TOP 100")
    print("90:10 split | 5-fold CV | No PCA | No MinMax")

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

    # Extra Trees feature ranking on training data only.
    num_values = SimpleImputer(strategy="median").fit_transform(
        X_train[numeric]
    )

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

    encoded_importance = pd.Series(
        forest.feature_importances_,
        index=X_rank.columns
    )

    original_scores = {}

    for feature in X_train.columns:
        if feature in numeric:
            score = encoded_importance.get(feature, 0)
        else:
            score = encoded_importance[
                encoded_importance.index.str.startswith(feature + "_")
            ].sum()

        original_scores[feature] = score

    ranking = sorted(
        original_scores,
        key=original_scores.get,
        reverse=True
    )

    selected = ranking[:min(100, len(ranking))]

    print("Selected features:", len(selected))

    selected_numeric = [c for c in selected if c in numeric]
    selected_categorical = [c for c in selected if c in categorical]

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
        ("krr", KernelRidge(kernel="rbf"))
    ])

    param_grid = {
        "krr__alpha": [0.0001, 0.001, 0.01, 0.1, 1, 10],
        "krr__gamma": [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
    }

    sample_size = min(2000, len(X_train))
    X_tune = X_train.sample(n=sample_size, random_state=42)[selected]
    y_tune = y_train.loc[X_tune.index]

    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    search = GridSearchCV(
        model,
        param_grid,
        scoring="neg_mean_absolute_error",
        cv=cv,
        n_jobs=1,
        verbose=1,
        pre_dispatch=1
    )

    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Tuning rows:", sample_size)
    print("Parameter combinations:", 42)
    print("Total CV fits:", 210)

    search.fit(X_tune, y_tune)

    print("\nBEST PARAMETERS:", search.best_params_)
    print("BEST CV MAE:", -search.best_score_)

    best_model = search.best_estimator_
    best_model.fit(X_train[selected], y_train)

    predictions = best_model.predict(X_test[selected])

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("\n========== FINAL TEST RESULTS ==========")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)
    print("R2 percentage:", r2 * 100)

    output = ROOT / "results" / "mixed_krr_final_tuning"
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{
        "Features": len(selected),
        "Alpha": best_model.named_steps["krr"].alpha,
        "Gamma": best_model.named_steps["krr"].gamma,
        "CV_MAE": -search.best_score_,
        "Test_MAE": mae,
        "Test_RMSE": rmse,
        "Test_R2": r2,
        "Test_R2_Percentage": r2 * 100
    }]).to_csv(output / "final_tuning_results.csv", index=False)

    pd.DataFrame({"Selected_Feature": selected}).to_csv(
        output / "selected_features.csv", index=False
    )

    pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": predictions
    }).to_csv(output / "predictions.csv", index=False)

    print("\nSaved in:", output)


if __name__ == "__main__":
    main()
