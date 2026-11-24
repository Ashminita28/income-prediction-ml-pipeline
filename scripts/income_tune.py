import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from src.income.models.tune import compare_tuning_stages

def main():
    print("=== Hyperparameter Optimization: Default vs. GridSearchCV vs. Optuna ===")
    train_df = pd.read_csv("data/income/processed/train.csv")
    test_df = pd.read_csv("data/income/processed/test.csv")
    
    # Use a representative sample for fast, robust tuning
    X_train = train_df.drop(columns=["income"])
    y_train = train_df["income"]
    X_test = test_df.drop(columns=["income"])
    y_test = test_df["income"]
    
    df_compare, best_model = compare_tuning_stages(X_train, y_train, X_test, y_test)
    print("\nTuning Performance Comparison:")
    print(df_compare.to_string(index=False))
    print("\nHyperparameter tuning complete!")

if __name__ == "__main__":
    main()

