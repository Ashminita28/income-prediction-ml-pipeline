import os
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

def load_and_split_housing_data(test_size: float = 0.20, random_state: int = 42, output_dir: str = "data/housing/processed"):
    """Load California Housing dataset from Scikit-Learn and export train/test splits."""
    os.makedirs(output_dir, exist_ok=True)
    
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    
    X = df.drop(columns=["MedHouseVal"])
    y = df["MedHouseVal"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    train_df = X_train.copy()
    train_df["MedHouseVal"] = y_train
    
    test_df = X_test.copy()
    test_df["MedHouseVal"] = y_test
    
    train_path = os.path.join(output_dir, "train.csv")
    test_path = os.path.join(output_dir, "test.csv")
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"Saved California Housing train ({train_df.shape}) and test ({test_df.shape}) datasets.")
    return X_train, X_test, y_train, y_test

