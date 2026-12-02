import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

# 1. Load pre-split Mixed PCA features and target voltages
X_train = pd.read_csv("data/preprocessed/mixed_X_train_pca.csv").values
X_test = pd.read_csv("data/preprocessed/mixed_X_test_pca.csv").values
y_train = pd.read_csv("data/preprocessed/mixed_y_train.csv").values.ravel()
y_test = pd.read_csv("data/preprocessed/mixed_y_test.csv").values.ravel()

# Drop any rows with NaN/Inf if present
train_mask = np.isfinite(X_train).all(axis=1) & np.isfinite(y_train)
test_mask = np.isfinite(X_test).all(axis=1) & np.isfinite(y_test)
X_train, y_train = X_train[train_mask], y_train[train_mask]
X_test, y_test = X_test[test_mask], y_test[test_mask]

print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
print(f"y_train shape: {y_train.shape}, y_test shape: {y_test.shape}")

# 2. Pipeline: scale features to [-1, 1] inside each fold (no data leakage) + KRR
pipe = Pipeline([
    ("scaler", MinMaxScaler(feature_range=(-1, 1))),
    ("krr", KernelRidge(kernel="rbf")),
])

# Log-spaced grid centered around Joshi et al.'s alpha=0.01, gamma=0.1
param_grid = {
    "krr__alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
    "krr__gamma": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
}

cv = KFold(n_splits=10, shuffle=True, random_state=42)
grid = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    scoring="neg_mean_absolute_error",
    cv=cv,
    n_jobs=-1,
)

print("Tuning Mixed KRR with 10-fold CV...")
grid.fit(X_train, y_train)

best_alpha = grid.best_params_["krr__alpha"]
best_gamma = grid.best_params_["krr__gamma"]
best_cv_mae = -grid.best_score_

print(f"Best params: alpha={best_alpha}, gamma={best_gamma}")
print(f"10-fold CV MAE (train set): {best_cv_mae:.4f} V")

# 3. Evaluate best model on holdout test set
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

test_mae = mean_absolute_error(y_test, y_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
test_r2 = r2_score(y_test, y_pred)

print("\n--- Holdout Test Set Results (Mixed KRR) ---")
print(f"MAE : {test_mae:.4f} V")
print(f"RMSE: {test_rmse:.4f} V")
print(f"R^2 : {test_r2:.4f}")
