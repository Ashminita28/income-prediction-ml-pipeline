import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def run_pca_analysis(X, y=None, variance_threshold=0.95, output_dir="reports/figures/income"):
    """Perform PCA, plot cumulative variance, determine 90-95% variance components, and visualize 2D projection."""
    os.makedirs(output_dir, exist_ok=True)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Fit full PCA
    pca = PCA(random_state=42)
    pca.fit(X_scaled)
    
    exp_var = pca.explained_variance_ratio_
    cum_var = np.cumsum(exp_var)
    
    # Find components needed for 90% and 95%
    n_90 = int(np.argmax(cum_var >= 0.90) + 1)
    n_95 = int(np.argmax(cum_var >= 0.95) + 1)
    
    # Plot cumulative explained variance
    plt.figure(figsize=(9, 5))
    plt.plot(range(1, len(cum_var) + 1), cum_var * 100, marker="o", markersize=3, color="#2980b9", linewidth=2)
    plt.axhline(y=90, color="orange", linestyle="--", label=f"90% Variance ({n_90} PCs)")
    plt.axhline(y=95, color="red", linestyle="--", label=f"95% Variance ({n_95} PCs)")
    plt.xlabel("Number of Principal Components", fontsize=11)
    plt.ylabel("Cumulative Explained Variance (%)", fontsize=11)
    plt.title("PCA Cumulative Explained Variance Curve", fontsize=13, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()
    var_plot_path = os.path.join(output_dir, "pca_cumulative_variance.png")
    plt.savefig(var_plot_path, dpi=300)
    plt.close()
    
    # Reduce to 2D for visualization
    pca_2d = PCA(n_components=2, random_state=42)
    X_2d = pca_2d.fit_transform(X_scaled)
    
    plt.figure(figsize=(8, 6))
    if y is not None:
        scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap="coolwarm", alpha=0.3, s=10)
        plt.colorbar(scatter, label="Income (>50K = 1, <=50K = 0)")
    else:
        plt.scatter(X_2d[:, 0], X_2d[:, 1], alpha=0.3, s=10, color="#3498db")
    plt.xlabel(f"PC 1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}% variance)")
    plt.ylabel(f"PC 2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}% variance)")
    plt.title("2D Projection of Census Income Data via PCA", fontsize=13, fontweight="bold")
    plt.tight_layout()
    proj_plot_path = os.path.join(output_dir, "pca_2d_projection.png")
    plt.savefig(proj_plot_path, dpi=300)
    plt.close()
    
    print(f"Components for 90% variance: {n_90}, for 95% variance: {n_95}")
    print(f"Saved PCA plots to '{var_plot_path}' and '{proj_plot_path}'")
    
    return {
        "n_components_90": n_90,
        "n_components_95": n_95,
        "explained_variance_ratio": exp_var,
        "X_2d": X_2d
    }

