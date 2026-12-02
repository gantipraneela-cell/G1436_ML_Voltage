import os
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV

def tune_krr_mixed():
    print("==================================================")
    print("      TUNING KRR MIXED-METAL HYPERPARAMETERS      ")
    print("==================================================")

    # 1. Load data from preprocessing folder
    data_dir = "preprocessing"
    x_train_path = os.path.join(data_dir, "mixed_X_train_pca.csv")
    y_train_path = os.path.join(data_dir, "mixed_y_train.csv")

    print("\n[1/3] Loading training data...")
    X_train = pd.read_csv(x_train_path)
    y_train = pd.read_csv(y_train_path).squeeze()

    # 2. Scale features
    print("[2/3] Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # 3. Define Grid Search parameters
    param_grid = {
        'alpha': [1e-4, 1e-3, 0.01, 0.1, 1.0],
        'gamma': [1e-4, 0.001, 0.005, 0.01, 0.05, 0.1]
    }

    print("[3/3] Running GridSearchCV (this may take a minute)...")
    grid_search = GridSearchCV(
        KernelRidge(kernel='rbf'), 
        param_grid, 
        cv=3, 
        scoring='r2', 
        verbose=1,
        n_jobs=-1
    )
    
    grid_search.fit(X_train_scaled, y_train)

    print("\n" + "=" * 50)
    print("              TUNING RESULTS                ")
    print("=" * 50)
    print(f" Best Parameters : {grid_search.best_params_}")
    print(f" Best CV R² Score: {grid_search.best_score_ * 100:.2f}%")
    print("=" * 50)

if __name__ == "__main__":
    tune_krr_mixed()