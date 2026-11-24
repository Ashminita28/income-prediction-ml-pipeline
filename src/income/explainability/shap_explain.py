import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

def run_shap_analysis(model, X_train, X_test, feature_names=None, sample_size=500, output_dir="reports/figures/income"):
    """Compute SHAP values, plot global importance, beeswarm summary, and local individual predictions."""
    os.makedirs(output_dir, exist_ok=True)
    
    if feature_names is None:
        feature_names = X_test.columns.tolist() if hasattr(X_test, "columns") else [f"f_{i}" for i in range(X_test.shape[1])]
        
    X_test_df = pd.DataFrame(X_test, columns=feature_names)
    
    # Subsample for fast SHAP computation
    if len(X_test_df) > sample_size:
        X_sample = X_test_df.iloc[:sample_size]
    else:
        X_sample = X_test_df
        
    print(f"Computing TreeSHAP values for {len(X_sample)} samples...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)
    
    # 1. Global Feature Importance Bar Chart
    plt.figure(figsize=(10, 6))
    shap.plots.bar(shap_values, max_display=15, show=False)
    plt.title("SHAP Global Feature Importance (Mean |SHAP Value|)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    bar_path = os.path.join(output_dir, "shap_global_importance.png")
    plt.savefig(bar_path, dpi=300)
    plt.close()
    
    # 2. SHAP Beeswarm Summary Plot (Direction of Impact)
    plt.figure(figsize=(10, 6))
    shap.plots.beeswarm(shap_values, max_display=15, show=False)
    plt.title("SHAP Beeswarm Summary Plot (Feature Value Impact)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    beeswarm_path = os.path.join(output_dir, "shap_beeswarm_summary.png")
    plt.savefig(beeswarm_path, dpi=300)
    plt.close()
    
    # 3. Local Waterfall Predictions
    # Find a high-income (>50K) and low-income (<=50K) prediction
    preds = model.predict(X_sample)
    idx_high = int(np.where(preds == 1)[0][0])
    idx_low = int(np.where(preds == 0)[0][0])
    
    # Waterfall for >50K
    plt.figure(figsize=(9, 6))
    shap.plots.waterfall(shap_values[idx_high], max_display=12, show=False)
    plt.title("SHAP Local Explanation: Individual Predicted as >50K", fontsize=12, fontweight="bold")
    plt.tight_layout()
    high_path = os.path.join(output_dir, "shap_local_prediction_high_income.png")
    plt.savefig(high_path, dpi=300)
    plt.close()
    
    # Waterfall for <=50K
    plt.figure(figsize=(9, 6))
    shap.plots.waterfall(shap_values[idx_low], max_display=12, show=False)
    plt.title("SHAP Local Explanation: Individual Predicted as <=50K", fontsize=12, fontweight="bold")
    plt.tight_layout()
    low_path = os.path.join(output_dir, "shap_local_prediction_low_income.png")
    plt.savefig(low_path, dpi=300)
    plt.close()
    
    print(f"Saved SHAP plots to '{output_dir}/'")
    return explainer, shap_values

