# Employee Income Prediction & Machine Learning Project

This project explores machine learning workflows using two datasets:
1. **Adult Census Income Dataset (Classification):** Predicting whether a person earns more than $50K/year (`>50K` vs. `<=50K`) based on census demographics.
2. **California Housing Dataset (Regression):** Predicting median district house values in California.

---

## Folder Structure

```
employee_income/
├── app.py               # Streamlit web app for testing predictions
├── requirements.txt     # Python packages needed
├── config/              # YAML config files for dataset settings
├── data/                # Raw, interim, and processed CSV datasets
├── notebooks/           # Jupyter notebooks for each task
│   ├── income/          # Step-by-step notebooks (EDA, models, tuning, SHAP, etc.)
│   ├── housing/         # California housing regression notebook
│   └── final_report.ipynb # Complete walkthrough in a single master notebook
├── src/                 # Reusable Python modules (cleaning, modeling, plotting)
├── scripts/             # Standalone Python scripts to run tasks from the terminal
├── models/              # Saved model files (.joblib)
└── reports/             # Generated figures and comparison tables
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Explore the Notebooks
You can open and run the notebooks in Jupyter:
- Step-by-step notebooks are located in `notebooks/income/` and `notebooks/housing/`.
- `notebooks/final_report.ipynb` covers the complete end-to-end analysis from data cleaning to model explainability.

### 3. Run Standalone Scripts (Optional)
If you prefer running from the command line instead of opening notebooks:
```bash
# Train the 5 income classification models
python scripts/income_train.py

# Train the California housing regression models
python scripts/housing_train.py

# Run K-Means clustering and PCA
python scripts/income_cluster.py

# Run hyperparameter tuning (GridSearch vs. Optuna)
python scripts/income_tune.py

# Run SHAP/LIME explainability and export the final pipeline
python scripts/income_evaluate.py
```

### 4. Run the Streamlit Web App
To test predictions interactively in your browser:
```bash
streamlit run app.py
```
Open `http://localhost:8501` to test custom inputs, try sample profiles, and view model explanations.

---

## Main Results Summary

- **Income Classification (Adult Census):**
  - **Best Model:** Tuned XGBoost Classifier
  - **Accuracy:** ~86.4%
  - **F1-Score:** 0.7223 (at 0.40 probability threshold)
  - **Top Features (from SHAP):** Capital gains, marital status, education level, hours worked per week, and age.

- **House Price Regression (California Housing):**
  - **Best Model:** XGBoost Regressor
  - **R² Score:** 0.8287
  - **RMSE:** 0.4739 ($100k scale)
