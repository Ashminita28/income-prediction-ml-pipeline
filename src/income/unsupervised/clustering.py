import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

def run_kmeans_clustering(X, k_range=(2, 3, 4, 5, 6), sample_size=10000, random_state=42, output_dir="reports/figures/income"):
    """Run K-Means clustering across K values, compute Elbow inertia and Silhouette scores."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Scale numerical/continuous features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Subsample for efficient silhouette calculation if large
    if len(X_scaled) > sample_size:
        indices = np.random.RandomState(random_state).choice(len(X_scaled), sample_size, replace=False)
        X_eval = X_scaled[indices]
    else:
        X_eval = X_scaled

    inertias = []
    silhouette_scores = []
    
    for k in k_range:
        print(f"Fitting KMeans with K={k}...")
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
        
        # Silhouette score on evaluation sample
        sil = silhouette_score(X_eval, kmeans.predict(X_eval))
        silhouette_scores.append(sil)
        print(f"  K={k} -> Inertia: {kmeans.inertia_:.1f}, Silhouette: {sil:.4f}")
        
    metrics_df = pd.DataFrame({
        "K": list(k_range),
        "Inertia": inertias,
        "Silhouette_Score": silhouette_scores
    })
    
    # Plot Elbow Curve and Silhouette Scores
    fig, ax1 = plt.subplots(figsize=(8, 5))
    color = "tab:blue"
    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_ylabel("Inertia (Elbow Method)", color=color)
    ax1.plot(k_range, inertias, marker="o", color=color, linewidth=2)
    ax1.tick_params(axis="y", labelcolor=color)
    
    ax2 = ax1.twinx()
    color = "tab:red"
    ax2.set_ylabel("Silhouette Score", color=color)
    ax2.plot(k_range, silhouette_scores, marker="s", color=color, linestyle="--", linewidth=2)
    ax2.tick_params(axis="y", labelcolor=color)
    
    plt.title("K-Means Clustering: Elbow Method & Silhouette Scores")
    fig.tight_layout()
    save_path = os.path.join(output_dir, "kmeans_elbow_silhouette.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    print(f"Saved clustering evaluation plot to '{save_path}'")
    return metrics_df
