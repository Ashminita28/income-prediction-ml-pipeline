import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from src.income.models.train import train_and_compare_classifiers
from src.common.plots import plot_roc_curves, plot_precision_recall_curves

def main():
    print("=== Training 5 Baseline Classifiers on Adult Income ===")
    train_df = pd.read_csv("data/income/processed/train.csv")
    test_df = pd.read_csv("data/income/processed/test.csv")
    
    X_train = train_df.drop(columns=["income"])
    y_train = train_df["income"]
    X_test = test_df.drop(columns=["income"])
    y_test = test_df["income"]
    
    df_results, models, test_probs = train_and_compare_classifiers(X_train, y_train, X_test, y_test)
    print("\nModel Comparison Table:")
    print(df_results.to_string(index=False))
    
    # Plot curves
    plot_roc_curves(test_probs, y_test, title="ROC Curves: 5 Classification Models", save_path="reports/figures/income/roc_curves_baseline.png")
    plot_precision_recall_curves(test_probs, y_test, title="Precision-Recall Curves: 5 Classification Models", save_path="reports/figures/income/pr_curves_baseline.png")
    print("\nAll baseline models trained and evaluated successfully!")

if __name__ == "__main__":
    main()

