import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def evaluate_threshold_tradeoffs(y_true, y_probs, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7), output_dir="reports/tables/income"):
    """Evaluate performance across different classification thresholds."""
    os.makedirs(output_dir, exist_ok=True)
    
    records = []
    for th in thresholds:
        y_pred = (y_probs >= th).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        records.append({
            "Threshold": th,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-score": round(f1, 4),
            "TP (High Earners Caught)": tp,
            "FN (High Earners Missed)": fn,
            "FP (False Alarms)": fp,
            "TN (Correct Low Earners)": tn
        })
        
    df_thresholds = pd.DataFrame(records)
    csv_path = os.path.join(output_dir, "threshold_tradeoffs.csv")
    df_thresholds.to_csv(csv_path, index=False)
    print(f"Saved threshold evaluation to '{csv_path}'")
    
    # Plot Threshold Curves
    plt.figure(figsize=(8, 5))
    plt.plot(df_thresholds["Threshold"], df_thresholds["Precision"], marker="o", label="Precision", linewidth=2, color="#2980b9")
    plt.plot(df_thresholds["Threshold"], df_thresholds["Recall"], marker="s", label="Recall", linewidth=2, color="#e74c3c")
    plt.plot(df_thresholds["Threshold"], df_thresholds["F1-score"], marker="^", label="F1-Score", linewidth=2, color="#27ae60")
    plt.axvline(x=0.4, color="gray", linestyle="--", alpha=0.7, label="Recommended Threshold (0.40)")
    plt.xlabel("Classification Probability Threshold", fontsize=11)
    plt.ylabel("Metric Score", fontsize=11)
    plt.title("Precision-Recall Trade-off Across Classification Thresholds", fontsize=13, fontweight="bold")
    plt.legend(loc="lower left")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plot_path = os.path.join("reports/figures/income", "threshold_tradeoffs.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    return df_thresholds

