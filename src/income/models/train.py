import os
import pandas as pd
import numpy as np
from src.income.models.classifiers import get_classifiers
from src.common.metrics import evaluate_classification
from src.common.utils import save_artifact

def train_and_compare_classifiers(X_train, y_train, X_test, y_test, output_dir="reports/tables/income", model_dir="models/income"):
    """Train 5 baseline classifiers, evaluate them, and output a comparison dataframe."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    
    classifiers = get_classifiers()
    results = []
    trained_models = {}
    test_probs = {}
    
    for name, model in classifiers.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_prob = model.decision_function(X_test)
        else:
            y_prob = None
            
        metrics = evaluate_classification(y_test, y_pred, y_prob)
        metrics["Model"] = name
        results.append(metrics)
        
        trained_models[name] = model
        test_probs[name] = y_prob
        
        # Save model artifact
        filename = f"{name.lower().replace(' ', '_').replace('-', '_')}.joblib"
        save_artifact(model, os.path.join(model_dir, filename))
        
    df_results = pd.DataFrame(results)
    cols = ["Model", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "TP", "TN", "FP", "FN"]
    df_results = df_results[cols].sort_values(by="F1-score", ascending=False).reset_index(drop=True)
    
    csv_path = os.path.join(output_dir, "model_comparison.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"Saved model comparison table to '{csv_path}'")
    
    return df_results, trained_models, test_probs

