import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.housing.load_data import load_and_split_housing_data
from src.housing.train import train_and_compare_regressors

def main():
    print("=== Training California Housing Regressors ===")
    X_train, X_test, y_train, y_test = load_and_split_housing_data()
    df_results, models = train_and_compare_regressors(X_train, y_train, X_test, y_test)
    print("\nRegression Model Comparison:")
    print(df_results.to_string(index=False))
    print("\nHousing regression training complete!")

if __name__ == "__main__":
    main()

