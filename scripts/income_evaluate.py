import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from src.common.utils import load_artifact
from src.income.explainability.shap_explain import run_shap_analysis
from src.income.explainability.lime_explain import run_lime_explanation
from src.income.evaluation.thresholds import evaluate_threshold_tradeoffs
from src.common.plots import plot_confusion_matrix
from src.income.pipeline import train_and_export_pipeline

def main():
    print("=== Final Model Evaluation, Explainability & Pipeline Packaging ===")
    train_df = pd.read_csv("data/income/processed/train.csv")
    test_df = pd.read_csv("data/income/processed/test.csv")
    
    X_train = train_df.drop(columns=["income"])
    y_train = train_df["income"]
    X_test = test_df.drop(columns=["income"])
    y_test = test_df["income"]
    
    # Load best model
    model_path = "models/income/best_tuned_classifier.joblib"
    if not os.path.exists(model_path):
        model_path = "models/income/xgboost.joblib"
    model = load_artifact(model_path)
    
    print("\n--- 1. Evaluating Threshold Trade-offs ---")
    y_probs = model.predict_proba(X_test)[:, 1]
    df_thresh = evaluate_threshold_tradeoffs(y_test, y_probs)
    print(df_thresh.to_string(index=False))
    
    # Confusion matrix at default and 0.4 threshold
    plot_confusion_matrix(y_test, (y_probs >= 0.5).astype(int), 
                          title="Confusion Matrix (Threshold = 0.50)", 
                          save_path="reports/figures/income/confusion_matrix_th_50.png")
    plot_confusion_matrix(y_test, (y_probs >= 0.4).astype(int), 
                          title="Confusion Matrix (Recall-Optimized Threshold = 0.40)", 
                          save_path="reports/figures/income/confusion_matrix_th_40.png")
    
    print("\n--- 2. Running SHAP Analysis ---")
    run_shap_analysis(model, X_train, X_test)
    
    print("\n--- 3. Running LIME Explanation ---")
    run_lime_explanation(model, X_train, X_test, sample_idx=0)
    
    print("\n--- 4. Building & Serializing End-to-End Production Pipeline ---")
    raw_clean = pd.read_csv("data/income/interim/adult_cleaned.csv")
    X_raw = raw_clean.drop(columns=["income"])
    y_raw = (raw_clean["income"] == ">50K").astype(int)
    cat_cols = X_raw.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X_raw.select_dtypes(include=["int64", "float64"]).columns.tolist()
    
    train_and_export_pipeline(X_raw, y_raw, num_cols, cat_cols, save_path="models/income/final_pipeline.joblib")
    print("\nAll evaluation, explainability, and pipeline tasks completed successfully!")

if __name__ == "__main__":
    main()

