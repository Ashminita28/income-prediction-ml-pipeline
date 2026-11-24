import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from src.income.unsupervised.clustering import run_kmeans_clustering
from src.income.unsupervised.pca import run_pca_analysis

def main():
    print("=== Unsupervised Learning & PCA on Adult Income ===")
    df = pd.read_csv("data/income/interim/adult_cleaned.csv")
    X = df.drop(columns=["income"])
    y = (df["income"] == ">50K").astype(int)
    
    # Numerical features for clustering & PCA
    num_cols = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
    X_num = X[num_cols]
    
    print("\n--- Running K-Means (K=2 to 6) ---")
    metrics_df = run_kmeans_clustering(X_num)
    print(metrics_df.to_string(index=False))
    
    print("\n--- Running PCA Analysis ---")
    pca_results = run_pca_analysis(X_num, y=y)
    print(f"Components for 90% variance: {pca_results['n_components_90']}")
    print(f"Components for 95% variance: {pca_results['n_components_95']}")
    print("\nUnsupervised & PCA analysis complete!")

if __name__ == "__main__":
    main()

