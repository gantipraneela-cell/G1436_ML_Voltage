import os
import pandas as pd
import numpy as np
import joblib
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def fine_tune_and_evaluate_krr():
    print("==================================================")
    print("    ADVANCED FINE-TUNING & TEST EVALUATION        ")
    print("==================================================")

    data_dir = "preprocessing"
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)

    # 1. Load training and test datasets
    print("\n[1/4] Loading mixed-metal datasets...")
    X_train = pd.read_csv(os.path.join(data_dir, "mixed_X_train_pca.csv"))
    X_test = pd.read_csv(os.path.join(data_dir, "mixed_X_test_pca.csv"))
    y_train = pd.read_csv(os.path.join(data_dir, "mixed_y_train.csv")).squeeze()
    y_test = pd.read_csv(os.path.join(data_dir, "mixed_y_test.csv")).squeeze()

    # 2. Scale features
    print("[2/4] Scaling features using StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. Focused high-resolution grid centered around previous best (alpha=0.2, gamma=0.02, laplacian)
    param_grid = {
        'kernel': ['laplacian', 'rbf'],
        'alpha': [0.1, 0.15, 0.2, 0.25, 0.3, 0.4],
        'gamma': [0.015, 0.018, 0.02, 0.025, 0.03, 0.04]
    }

    print("[3/4] Running fine-grained GridSearchCV (5-fold CV)...")
    grid_search = GridSearchCV(
        KernelRidge(), 
        param_grid, 
        cv=5, 
        scoring='r2', 
        verbose=1,
        n_jobs=-1
    )
    
    grid_search.fit(X_train_scaled, y_train)

    print("\n" + "=" * 50)
    print("          OPTIMIZED HYPERPARAMETERS            ")
    print("=" * 50)
    print(f" Best Parameters : {grid_search.best_params_}")
    print(f" Best CV R² Score: {grid_search.best_score_ * 100:.2f}%")
    print("=" * 50)

    # 4. Evaluate the best estimator directly on the test set
    print("\n[4/4] Evaluating best model on test set & saving artifacts...")
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test_scaled)

    test_r2 = r2_score(y_test, y_pred)
    test_mae = mean_absolute_error(y_test, y_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print("\n" + "=" * 50)
    print("            FINAL TEST SET RESULTS             ")
    print("=" * 50)
    print(f" Test R² Score : {test_r2:.4f} ({test_r2 * 100:.2f}%)")
    print(f" Test MAE      : {test_mae:.4f} V")
    print(f" Test RMSE     : {test_rmse:.4f} V")
    print("=" * 50)

    # Save the optimized model and scaler
    model_path = os.path.join(models_dir, "krr_mixed_model.pkl")
    scaler_path = os.path.join(models_dir, "scaler_X_mixed.pkl")

    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)

    print(f" -> Best model saved to:  {model_path}")
    print(f" -> Scaler saved to: {scaler_path}")
    print("\nFine-tuning and evaluation completed successfully!\n")

if __name__ == "__main__":
    fine_tune_and_evaluate_krr()