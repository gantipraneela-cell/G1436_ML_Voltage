
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"


def main():
    print("90:10 MIXED KRR BASELINE STARTED")

    files = list(ROOT.rglob("battery_mixed_features.csv"))

    if not files:
        raise FileNotFoundError("Dataset not found")

    df = pd.read_csv(files[0])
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
        and not any(word in c.lower() for word in leakage)
    ]

    X = df[features].copy()
    y = df[TARGET].copy()

    for c in X.columns:
        if X[c].dtype == "object":
            converted = pd.to_numeric(X[c], errors="coerce")
            if converted.notna().mean() >= 0.9:
                X[c] = converted

    X = X.loc[:, X.nunique(dropna=True) > 1]

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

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
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", encoder),
                ("scaler", StandardScaler())
            ]),
            categorical
        ))

    preprocessing = ColumnTransformer(transformers)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("krr", KernelRidge(kernel="rbf", alpha=1.0))
    ])

    print("Rows:", len(df))
    print("Features before encoding:", X.shape[1])
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Categorical columns:", categorical)
    print("Training Mixed KRR...")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    output = ROOT / "results" / "mixed_krr_90_10_baseline"
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{
        "Model": "Mixed KRR RBF 90:10 Baseline",
        "Alpha": 1.0,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }]).to_csv(output / "metrics.csv", index=False)

    pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": predictions
    }).to_csv(output / "predictions.csv", index=False)

    print("\n========== 90:10 BASELINE RESULTS ==========")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)
    print("Saved in:", output)


if __name__ == "__main__":
    main()

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"


def main():
    print("90:10 MIXED KRR BASELINE STARTED")

    files = list(ROOT.rglob("battery_mixed_features.csv"))

    if not files:
        raise FileNotFoundError("Dataset not found")

    df = pd.read_csv(files[0])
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
        and not any(word in c.lower() for word in leakage)
    ]

    X = df[features].copy()
    y = df[TARGET].copy()

    for c in X.columns:
        if X[c].dtype == "object":
            converted = pd.to_numeric(X[c], errors="coerce")
            if converted.notna().mean() >= 0.9:
                X[c] = converted

    X = X.loc[:, X.nunique(dropna=True) > 1]

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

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
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", encoder),
                ("scaler", StandardScaler())
            ]),
            categorical
        ))

    preprocessing = ColumnTransformer(transformers)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("krr", KernelRidge(kernel="rbf", alpha=1.0))
    ])

    print("Rows:", len(df))
    print("Features before encoding:", X.shape[1])
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Categorical columns:", categorical)
    print("Training Mixed KRR...")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    output = ROOT / "results" / "mixed_krr_90_10_baseline"
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{
        "Model": "Mixed KRR RBF 90:10 Baseline",
        "Alpha": 1.0,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }]).to_csv(output / "metrics.csv", index=False)

    pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": predictions
    }).to_csv(output / "predictions.csv", index=False)

    print("\n========== 90:10 BASELINE RESULTS ==========")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)
    print("Saved in:", output)


if __name__ == "__main__":
    main()

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"


def main():
    print("90:10 MIXED KRR BASELINE STARTED")

    files = list(ROOT.rglob("battery_mixed_features.csv"))

    if not files:
        raise FileNotFoundError("Dataset not found")

    df = pd.read_csv(files[0])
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
        and not any(word in c.lower() for word in leakage)
    ]

    X = df[features].copy()
    y = df[TARGET].copy()

    for c in X.columns:
        if X[c].dtype == "object":
            converted = pd.to_numeric(X[c], errors="coerce")
            if converted.notna().mean() >= 0.9:
                X[c] = converted

    X = X.loc[:, X.nunique(dropna=True) > 1]

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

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
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", encoder),
                ("scaler", StandardScaler())
            ]),
            categorical
        ))

    preprocessing = ColumnTransformer(transformers)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("krr", KernelRidge(kernel="rbf", alpha=1.0))
    ])

    print("Rows:", len(df))
    print("Features before encoding:", X.shape[1])
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Categorical columns:", categorical)
    print("Training Mixed KRR...")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    output = ROOT / "results" / "mixed_krr_90_10_baseline"
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{
        "Model": "Mixed KRR RBF 90:10 Baseline",
        "Alpha": 1.0,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }]).to_csv(output / "metrics.csv", index=False)

    pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": predictions
    }).to_csv(output / "predictions.csv", index=False)

    print("\n========== 90:10 BASELINE RESULTS ==========")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)
    print("Saved in:", output)


if __name__ == "__main__":
    main()

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"


def main():
    print("90:10 MIXED KRR BASELINE STARTED")

    files = list(ROOT.rglob("battery_mixed_features.csv"))

    if not files:
        raise FileNotFoundError("Dataset not found")

    df = pd.read_csv(files[0])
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
        and not any(word in c.lower() for word in leakage)
    ]

    X = df[features].copy()
    y = df[TARGET].copy()

    for c in X.columns:
        if X[c].dtype == "object":
            converted = pd.to_numeric(X[c], errors="coerce")
            if converted.notna().mean() >= 0.9:
                X[c] = converted

    X = X.loc[:, X.nunique(dropna=True) > 1]

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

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
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", encoder),
                ("scaler", StandardScaler())
            ]),
            categorical
        ))

    preprocessing = ColumnTransformer(transformers)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("krr", KernelRidge(kernel="rbf", alpha=1.0))
    ])

    print("Rows:", len(df))
    print("Features before encoding:", X.shape[1])
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Categorical columns:", categorical)
    print("Training Mixed KRR...")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    output = ROOT / "results" / "mixed_krr_90_10_baseline"
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{
        "Model": "Mixed KRR RBF 90:10 Baseline",
        "Alpha": 1.0,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }]).to_csv(output / "metrics.csv", index=False)

    pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": predictions
    }).to_csv(output / "predictions.csv", index=False)

    print("\n========== 90:10 BASELINE RESULTS ==========")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)
    print("Saved in:", output)


if __name__ == "__main__":
    main()

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"


def main():
    print("90:10 MIXED KRR BASELINE STARTED")

    files = list(ROOT.rglob("battery_mixed_features.csv"))

    if not files:
        raise FileNotFoundError("Dataset not found")

    df = pd.read_csv(files[0])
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
        and not any(word in c.lower() for word in leakage)
    ]

    X = df[features].copy()
    y = df[TARGET].copy()

    for c in X.columns:
        if X[c].dtype == "object":
            converted = pd.to_numeric(X[c], errors="coerce")
            if converted.notna().mean() >= 0.9:
                X[c] = converted

    X = X.loc[:, X.nunique(dropna=True) > 1]

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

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
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", encoder),
                ("scaler", StandardScaler())
            ]),
            categorical
        ))

    preprocessing = ColumnTransformer(transformers)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("krr", KernelRidge(kernel="rbf", alpha=1.0))
    ])

    print("Rows:", len(df))
    print("Features before encoding:", X.shape[1])
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Categorical columns:", categorical)
    print("Training Mixed KRR...")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    output = ROOT / "results" / "mixed_krr_90_10_baseline"
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{
        "Model": "Mixed KRR RBF 90:10 Baseline",
        "Alpha": 1.0,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }]).to_csv(output / "metrics.csv", index=False)

    pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": predictions
    }).to_csv(output / "predictions.csv", index=False)

    print("\n========== 90:10 BASELINE RESULTS ==========")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)
    print("Saved in:", output)


if __name__ == "__main__":
    main()

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"


def main():
    print("90:10 MIXED KRR BASELINE STARTED")

    files = list(ROOT.rglob("battery_mixed_features.csv"))

    if not files:
        raise FileNotFoundError("Dataset not found")

    df = pd.read_csv(files[0])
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
        and not any(word in c.lower() for word in leakage)
    ]

    X = df[features].copy()
    y = df[TARGET].copy()

    for c in X.columns:
        if X[c].dtype == "object":
            converted = pd.to_numeric(X[c], errors="coerce")
            if converted.notna().mean() >= 0.9:
                X[c] = converted

    X = X.loc[:, X.nunique(dropna=True) > 1]

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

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
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", encoder),
                ("scaler", StandardScaler())
            ]),
            categorical
        ))

    preprocessing = ColumnTransformer(transformers)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("krr", KernelRidge(kernel="rbf", alpha=1.0))
    ])

    print("Rows:", len(df))
    print("Features before encoding:", X.shape[1])
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Categorical columns:", categorical)
    print("Training Mixed KRR...")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    output = ROOT / "results" / "mixed_krr_90_10_baseline"
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{
        "Model": "Mixed KRR RBF 90:10 Baseline",
        "Alpha": 1.0,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }]).to_csv(output / "metrics.csv", index=False)

    pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": predictions
    }).to_csv(output / "predictions.csv", index=False)

    print("\n========== 90:10 BASELINE RESULTS ==========")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)
    print("Saved in:", output)


if __name__ == "__main__":
    main()

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"


def main():
    print("90:10 MIXED KRR BASELINE STARTED")

    files = list(ROOT.rglob("battery_mixed_features.csv"))

    if not files:
        raise FileNotFoundError("Dataset not found")

    df = pd.read_csv(files[0])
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
        and not any(word in c.lower() for word in leakage)
    ]

    X = df[features].copy()
    y = df[TARGET].copy()

    for c in X.columns:
        if X[c].dtype == "object":
            converted = pd.to_numeric(X[c], errors="coerce")
            if converted.notna().mean() >= 0.9:
                X[c] = converted

    X = X.loc[:, X.nunique(dropna=True) > 1]

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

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
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", encoder),
                ("scaler", StandardScaler())
            ]),
            categorical
        ))

    preprocessing = ColumnTransformer(transformers)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("krr", KernelRidge(kernel="rbf", alpha=1.0))
    ])

    print("Rows:", len(df))
    print("Features before encoding:", X.shape[1])
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Categorical columns:", categorical)
    print("Training Mixed KRR...")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    output = ROOT / "results" / "mixed_krr_90_10_baseline"
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{
        "Model": "Mixed KRR RBF 90:10 Baseline",
        "Alpha": 1.0,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }]).to_csv(output / "metrics.csv", index=False)

    pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": predictions
    }).to_csv(output / "predictions.csv", index=False)

    print("\n========== 90:10 BASELINE RESULTS ==========")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)
    print("Saved in:", output)


if __name__ == "__main__":
    main()

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"


def main():
    print("90:10 MIXED KRR BASELINE STARTED")

    files = list(ROOT.rglob("battery_mixed_features.csv"))

    if not files:
        raise FileNotFoundError("Dataset not found")

    df = pd.read_csv(files[0])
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
        and not any(word in c.lower() for word in leakage)
    ]

    X = df[features].copy()
    y = df[TARGET].copy()

    for c in X.columns:
        if X[c].dtype == "object":
            converted = pd.to_numeric(X[c], errors="coerce")
            if converted.notna().mean() >= 0.9:
                X[c] = converted

    X = X.loc[:, X.nunique(dropna=True) > 1]

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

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
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", encoder),
                ("scaler", StandardScaler())
            ]),
            categorical
        ))

    preprocessing = ColumnTransformer(transformers)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("krr", KernelRidge(kernel="rbf", alpha=1.0))
    ])

    print("Rows:", len(df))
    print("Features before encoding:", X.shape[1])
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Categorical columns:", categorical)
    print("Training Mixed KRR...")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    output = ROOT / "results" / "mixed_krr_90_10_baseline"
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{
        "Model": "Mixed KRR RBF 90:10 Baseline",
        "Alpha": 1.0,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }]).to_csv(output / "metrics.csv", index=False)

    pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": predictions
    }).to_csv(output / "predictions.csv", index=False)

    print("\n========== 90:10 BASELINE RESULTS ==========")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)
    print("Saved in:", output)


if __name__ == "__main__":
    main()

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"


def main():
    print("90:10 MIXED KRR BASELINE STARTED")

    files = list(ROOT.rglob("battery_mixed_features.csv"))

    if not files:
        raise FileNotFoundError("Dataset not found")

    df = pd.read_csv(files[0])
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
        and not any(word in c.lower() for word in leakage)
    ]

    X = df[features].copy()
    y = df[TARGET].copy()

    for c in X.columns:
        if X[c].dtype == "object":
            converted = pd.to_numeric(X[c], errors="coerce")
            if converted.notna().mean() >= 0.9:
                X[c] = converted

    X = X.loc[:, X.nunique(dropna=True) > 1]

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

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
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", encoder),
                ("scaler", StandardScaler())
            ]),
            categorical
        ))

    preprocessing = ColumnTransformer(transformers)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("krr", KernelRidge(kernel="rbf", alpha=1.0))
    ])

    print("Rows:", len(df))
    print("Features before encoding:", X.shape[1])
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Categorical columns:", categorical)
    print("Training Mixed KRR...")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    output = ROOT / "results" / "mixed_krr_90_10_baseline"
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{
        "Model": "Mixed KRR RBF 90:10 Baseline",
        "Alpha": 1.0,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }]).to_csv(output / "metrics.csv", index=False)

    pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": predictions
    }).to_csv(output / "predictions.csv", index=False)

    print("\n========== 90:10 BASELINE RESULTS ==========")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)
    print("Saved in:", output)


if __name__ == "__main__":
    main()

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"


def main():
    print("90:10 MIXED KRR BASELINE STARTED")

    files = list(ROOT.rglob("battery_mixed_features.csv"))

    if not files:
        raise FileNotFoundError("Dataset not found")

    df = pd.read_csv(files[0])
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
        and not any(word in c.lower() for word in leakage)
    ]

    X = df[features].copy()
    y = df[TARGET].copy()

    for c in X.columns:
        if X[c].dtype == "object":
            converted = pd.to_numeric(X[c], errors="coerce")
            if converted.notna().mean() >= 0.9:
                X[c] = converted

    X = X.loc[:, X.nunique(dropna=True) > 1]

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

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
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", encoder),
                ("scaler", StandardScaler())
            ]),
            categorical
        ))

    preprocessing = ColumnTransformer(transformers)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("krr", KernelRidge(kernel="rbf", alpha=1.0))
    ])

    print("Rows:", len(df))
    print("Features before encoding:", X.shape[1])
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Categorical columns:", categorical)
    print("Training Mixed KRR...")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    output = ROOT / "results" / "mixed_krr_90_10_baseline"
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{
        "Model": "Mixed KRR RBF 90:10 Baseline",
        "Alpha": 1.0,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }]).to_csv(output / "metrics.csv", index=False)

    pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": predictions
    }).to_csv(output / "predictions.csv", index=False)

    print("\n========== 90:10 BASELINE RESULTS ==========")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)
    print("Saved in:", output)


if __name__ == "__main__":
    main()

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"


def main():
    print("90:10 MIXED KRR BASELINE STARTED")

    files = list(ROOT.rglob("battery_mixed_features.csv"))

    if not files:
        raise FileNotFoundError("Dataset not found")

    df = pd.read_csv(files[0])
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
        and not any(word in c.lower() for word in leakage)
    ]

    X = df[features].copy()
    y = df[TARGET].copy()

    for c in X.columns:
        if X[c].dtype == "object":
            converted = pd.to_numeric(X[c], errors="coerce")
            if converted.notna().mean() >= 0.9:
                X[c] = converted

    X = X.loc[:, X.nunique(dropna=True) > 1]

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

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
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", encoder),
                ("scaler", StandardScaler())
            ]),
            categorical
        ))

    preprocessing = ColumnTransformer(transformers)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("krr", KernelRidge(kernel="rbf", alpha=1.0))
    ])

    print("Rows:", len(df))
    print("Features before encoding:", X.shape[1])
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Categorical columns:", categorical)
    print("Training Mixed KRR...")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    output = ROOT / "results" / "mixed_krr_90_10_baseline"
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{
        "Model": "Mixed KRR RBF 90:10 Baseline",
        "Alpha": 1.0,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }]).to_csv(output / "metrics.csv", index=False)

    pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": predictions
    }).to_csv(output / "predictions.csv", index=False)

    print("\n========== 90:10 BASELINE RESULTS ==========")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)
    print("Saved in:", output)


if __name__ == "__main__":
    main()

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\CRYSTAL")
TARGET = "average_voltage"


def main():
    print("90:10 MIXED KRR BASELINE STARTED")

    files = list(ROOT.rglob("battery_mixed_features.csv"))

    if not files:
        raise FileNotFoundError("Dataset not found")

    df = pd.read_csv(files[0])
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
        and not any(word in c.lower() for word in leakage)
    ]

    X = df[features].copy()
    y = df[TARGET].copy()

    for c in X.columns:
        if X[c].dtype == "object":
            converted = pd.to_numeric(X[c], errors="coerce")
            if converted.notna().mean() >= 0.9:
                X[c] = converted

    X = X.loc[:, X.nunique(dropna=True) > 1]

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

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
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", encoder),
                ("scaler", StandardScaler())
            ]),
            categorical
        ))

    preprocessing = ColumnTransformer(transformers)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("krr", KernelRidge(kernel="rbf", alpha=1.0))
    ])

    print("Rows:", len(df))
    print("Features before encoding:", X.shape[1])
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Categorical columns:", categorical)
    print("Training Mixed KRR...")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    output = ROOT / "results" / "mixed_krr_90_10_baseline"
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{
        "Model": "Mixed KRR RBF 90:10 Baseline",
        "Alpha": 1.0,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }]).to_csv(output / "metrics.csv", index=False)

    pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": predictions
    }).to_csv(output / "predictions.csv", index=False)

    print("\n========== 90:10 BASELINE RESULTS ==========")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)
    print("Saved in:", output)


if __name__ == "__main__":
    main()
