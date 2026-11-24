import os
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from xgboost import XGBClassifier

def build_production_pipeline(num_features, cat_features, model_params=None):
    """Construct an end-to-end, leak-free Scikit-Learn Pipeline with ColumnTransformer."""
    if model_params is None:
        model_params = {
            "n_estimators": 150,
            "max_depth": 6,
            "learning_rate": 0.08,
            "random_state": 42,
            "eval_metric": "logloss",
            "n_jobs": -1
        }
        
    # Numerical sub-pipeline: Median Imputation -> Robust Scaling
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler())
    ])
    
    # Categorical sub-pipeline: Constant 'Unknown' Imputation -> One-Hot Encoding
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    # Unified preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_features),
            ("cat", categorical_transformer, cat_features)
        ],
        remainder="drop"
    )
    
    # Complete end-to-end pipeline
    full_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(**model_params))
    ])
    
    return full_pipeline

def train_and_export_pipeline(X_train, y_train, num_features, cat_features, save_path="models/income/final_pipeline.joblib"):
    """Fit full pipeline on training data and serialize to joblib."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    pipeline = build_production_pipeline(num_features, cat_features)
    
    print("Fitting production pipeline...")
    pipeline.fit(X_train, y_train)
    
    joblib.dump(pipeline, save_path)
    print(f"Saved production pipeline to '{save_path}'")
    return pipeline

