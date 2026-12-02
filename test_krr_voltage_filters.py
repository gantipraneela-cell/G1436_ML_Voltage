import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X_train = pd.read_csv("data/preprocessed/mixed_X_train_pca.csv").values
X_test = pd.read_csv("data/preprocessed/mixed_X_test_pca.csv").values
y_train = pd.read_csv("data/preprocessed/mixed_y_train.csv").values.ravel()
y_test = pd.read_csv("data/preprocessed/mixed_y_test.csv").values.ravel()

def eval_subset(name, x_tr, y_tr, x_te, y_te):
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("krr", KernelRidge()),
    ])
    param_grid = {
        "krr__kernel": ["rbf", "laplacian"],
        "krr__alpha": [0.01, 0.05, 0.1, 0.2, 0.5, 1.0],
        "krr__gamma": [0.001, 0.005, 0.01, 0.02, 0.05, 0.1],
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(pipe, param_grid, scoring="neg_mean_absolute_error", cv=cv, n_jobs=-1)
    grid.fit(x_tr, y_tr)
    pred = grid.best_estimator_.predict(x_te)
    mae = mean_absolute_error(y_te, pred)
    rmse = np.sqrt(mean_squared_error(y_te, pred))
    r2 = r2_score(y_te, pred)
    print(f"[{name}] best={grid.best_params_} | Test MAE={mae:.4f} V | RMSE={rmse:.4f} V | R^2={r2:.4f}")

# 1. All data
eval_subset("All rows", X_train, y_train, X_test, y_test)

# 2. Filter extreme voltages outside [-1, 7] V
tr_m = (y_train >= -1.0) & (y_train <= 7.0)
te_m = (y_test >= -1.0) & (y_test <= 7.0)
print(f"Filtered [-1, 7] V: kept {tr_m.sum()}/{len(y_train)} train, {te_m.sum()}/{len(y_test)} test")
eval_subset("[-1, 7] V", X_train[tr_m], y_train[tr_m], X_test[te_m], y_test[te_m])

# 3. Filter voltages outside [0, 6] V
tr_m2 = (y_train >= 0.0) & (y_train <= 6.0)
te_m2 = (y_test >= 0.0) & (y_test <= 6.0)
print(f"Filtered [0, 6] V : kept {tr_m2.sum()}/{len(y_train)} train, {te_m2.sum()}/{len(y_test)} test")
eval_subset("[0, 6] V", X_train[tr_m2], y_train[tr_m2], X_test[te_m2], y_test[te_m2])
