import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lime import lime_tabular

def run_lime_explanation(model, X_train, X_test, feature_names=None, sample_idx=0, output_dir="reports/figures/income"):
    """Generate and save local prediction explanation using LIME."""
    os.makedirs(output_dir, exist_ok=True)
    
    if feature_names is None:
        feature_names = X_train.columns.tolist() if hasattr(X_train, "columns") else [f"f_{i}" for i in range(X_train.shape[1])]
        
    X_train_arr = np.array(X_train)
    X_test_arr = np.array(X_test)
    
    explainer = lime_tabular.LimeTabularExplainer(
        training_data=X_train_arr,
        feature_names=feature_names,
        class_names=["<=50K", ">50K"],
        mode="classification",
        random_state=42
    )
    
    exp = explainer.explain_instance(
        data_row=X_test_arr[sample_idx],
        predict_fn=model.predict_proba,
        num_features=10
    )
    
    fig = exp.as_pyplot_figure()
    plt.title(f"LIME Local Explanation (Instance #{sample_idx})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_path = os.path.join(output_dir, f"lime_explanation_instance_{sample_idx}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    print(f"Saved LIME local explanation to '{save_path}'")
    return exp

