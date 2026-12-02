
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, KFold
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"


def get_ranking(X, y):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    parts = []

    if numeric:
        num = SimpleImputer(strategy="median").fit_transform(X[numeric])
        parts.append(pd.DataFrame(num, columns=numeric, index=X.index))

    if categorical:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        cat = cat_imputer.fit_transform(X[categorical])

        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
        cat = encoder.fit_transform(cat)
        names = encoder.get_feature_names_out(categorical)

        parts.append(pd.DataFrame(cat, columns=names, index=X.index))

    encoded = pd.concat(parts, axis=1)

    forest = ExtraTreesRegressor(
        n_estimators=100,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    forest.fit(encoded, y)

    importance = pd.Series(
        forest.feature_importances_,
        index=encoded.columns
    )

    original_scores = {}

    for feature in X.columns:
        if feature in numeric:
            score = importance.get(feature, 0)
        else:
            score = importance[
                importance.index.str.startswith(feature + "_")
            ].sum()

        original_scores[feature] = score

    return sorted(
        original_scores,
        key=original_scores.get,
        reverse=True
    )


def build_model(selected, numeric, categorical):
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

    return Pipeline([
        ("preprocessing", ColumnTransformer(transformers)),
        ("krr", KernelRidge(
            kernel="rbf",
            alpha=0.1,
            gamma=0.003
        ))
    ])


def main():
    print("VALIDATING EXTRA TREES TOP-100 + MIXED KRR")
    print("5-fold CV | Training data only")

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

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.10, random_state=42
    )

    sample_size = min(2000, len(X_train))
    X_sample = X_train.sample(n=sample_size, random_state=42)
    y_sample = y_train.loc[X_sample.index]

    numeric = X_sample.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X_sample.columns if c not in numeric]

    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    scores = {
        "ExtraTrees_Top100": [],
        "All_119_Features": []
    }

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_sample), start=1
    ):
        X_fold_train = X_sample.iloc[train_idx]
        X_fold_val = X_sample.iloc[val_idx]
        y_fold_train = y_sample.iloc[train_idx]
        y_fold_val = y_sample.iloc[val_idx]

        ranking = get_ranking(X_fold_train, y_fold_train)
        top100 = ranking[:min(100, len(ranking))]

        for name, selected in [
            ("ExtraTrees_Top100", top100),
            ("All_119_Features", list(X_sample.columns))
        ]:
            model = build_model(selected, numeric, categorical)
            model.fit(X_fold_train[selected], y_fold_train)
            pred = model.predict(X_fold_val[selected])

            mae = mean_absolute_error(y_fold_val, pred)
            rmse = np.sqrt(mean_squared_error(y_fold_val, pred))
            r2 = r2_score(y_fold_val, pred)

            scores[name].append({
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2
            })

        print(f"Completed fold {fold}/5")

    rows = []

    for name, fold_scores in scores.items():
        rows.append({
            "Model": name,
            "Mean_MAE": np.mean([s["MAE"] for s in fold_scores]),
            "Mean_RMSE": np.mean([s["RMSE"] for s in fold_scores]),
            "Mean_R2": np.mean([s["R2"] for s in fold_scores]),
            "Mean_R2_Percentage": 100 * np.mean(
                [s["R2"] for s in fold_scores]
            )
        })

    results = pd.DataFrame(rows)

    print("\n========== 5-FOLD VALIDATION RESULTS ==========")
    print(results.to_string(index=False))

    output = ROOT / "results" / "mixed_krr_top100_validation"
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "validation_results.csv", index=False)

    print("\nSaved in:", output)


if __name__ == "__main__":
    main()
