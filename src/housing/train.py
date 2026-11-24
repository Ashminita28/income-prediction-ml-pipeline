import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.housing.regressors import get_regressors
from src.common.metrics import evaluate_regression
from src.common.utils import save_artifact

def train_and_compare_regressors(X_train, y_train, X_test, y_test, output_dir="reports/tables/housing", model_dir="models/housing"):
    """Train 5 regressors, evaluate metrics, and save comparison table and best model."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    
    # Scale features for linear/regularized models
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    regressors = get_regressors()
    results = []
    trained_models = {}
    
    for name, model in regressors.items():
        print(f"Training {name}...")
        # Linear models use scaled data; tree models can use raw or scaled
        if "Regression" in name:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
        metrics = evaluate_regression(y_test, y_pred)
        metrics["Model"] = name
        results.append(metrics)
        trained_models[name] = model
        
        filename = f"{name.lower().replace(' ', '_')}.joblib"
        save_artifact(model, os.path.join(model_dir, filename))
        
    df_results = pd.DataFrame(results)
    cols = ["Model", "MAE", "MSE", "RMSE", "R2"]
    df_results = df_results[cols].sort_values(by="R2", ascending=False).reset_index(drop=True)
    
    csv_path = os.path.join(output_dir, "regression_comparison.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"Saved regression comparison table to '{csv_path}'")
    
    # Save best regressor
    best_model_name = df_results.iloc[0]["Model"]
    save_artifact(trained_models[best_model_name], os.path.join(model_dir, "best_regressor.joblib"))
    print(f"Best regressor: {best_model_name} (R2 = {df_results.iloc[0]['R2']:.4f})")
    
    return df_results, trained_models

