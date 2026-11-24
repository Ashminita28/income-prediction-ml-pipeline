import os
import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_classif, SelectKBest, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

def compute_feature_importances(X, y, random_state=42, output_dir="reports/tables/income"):
    """Compute feature importance rankings using Tree-based (Random Forest) and Mutual Information methods."""
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Tree-based Importance (Random Forest)
    rf = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=random_state, n_jobs=-1)
    rf.fit(X, y)
    tree_importances = rf.feature_importances_
    
    # 2. Mutual Information (computed on sample for speed if large)
    sample_size = min(10000, len(X))
    sample_idx = np.random.RandomState(random_state).choice(len(X), sample_size, replace=False)
    mi_scores = mutual_info_classif(X.iloc[sample_idx] if hasattr(X, "iloc") else X[sample_idx], 
                                   y.iloc[sample_idx] if hasattr(y, "iloc") else y[sample_idx], 
                                   random_state=random_state)
    
    feature_names = X.columns if hasattr(X, "columns") else [f"feature_{i}" for i in range(X.shape[1])]
    
    df_importance = pd.DataFrame({
        "Feature": feature_names,
        "Tree_Importance": tree_importances,
        "Mutual_Information": mi_scores
    })
    
    df_importance["Combined_Rank"] = (
        df_importance["Tree_Importance"].rank(ascending=False) + 
        df_importance["Mutual_Information"].rank(ascending=False)
    ) / 2
    
    df_importance = df_importance.sort_values(by="Combined_Rank", ascending=True).reset_index(drop=True)
    
    csv_path = os.path.join(output_dir, "feature_importance.csv")
    df_importance.to_csv(csv_path, index=False)
    print(f"Saved feature importance rankings to '{csv_path}'")
    return df_importance

