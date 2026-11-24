import os
import pandas as pd
import optuna
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from xgboost import XGBClassifier
from src.common.metrics import evaluate_classification
from src.common.utils import save_artifact

# Suppress Optuna verbose logs
optuna.logging.set_verbosity(optuna.logging.WARNING)

def tune_grid_search(X_train, y_train, random_state=42):
    """Tune XGBoost using GridSearchCV over core hyperparameters."""
    param_grid = {
        "max_depth": [4, 6, 8],
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1],
        "min_child_weight": [1, 3]
    }
    xgb = XGBClassifier(random_state=random_state, eval_metric="logloss", n_jobs=-1)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    
    grid = GridSearchCV(xgb, param_grid, cv=cv, scoring="f1", n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)
    return grid.best_estimator_, grid.best_params_, grid.best_score_

def tune_optuna(X_train, y_train, n_trials=25, random_state=42, db_path="models/income/optuna_study.db"):
    """Optimize XGBoost hyperparameters using Optuna (Bayesian optimization)."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    
    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "n_estimators": trial.suggest_int("n_estimators", 80, 250),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 7),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "random_state": random_state,
            "eval_metric": "logloss",
            "n_jobs": -1
        }
        
        from sklearn.model_selection import cross_val_score
        clf = XGBClassifier(**params)
        scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
        return scores.mean()
        
    study = optuna.create_study(
        study_name="xgb_income_tuning",
        direction="maximize",
        storage=f"sqlite:///{db_path}",
        load_if_exists=True
    )
    study.optimize(objective, n_trials=n_trials)
    
    best_params = study.best_params
    best_params["random_state"] = random_state
    best_params["eval_metric"] = "logloss"
    best_params["n_jobs"] = -1
    
    best_model = XGBClassifier(**best_params)
    best_model.fit(X_train, y_train)
    return best_model, study.best_params, study.best_value

def compare_tuning_stages(X_train, y_train, X_test, y_test, random_state=42, output_dir="reports/tables/income"):
    """Compare Default Model -> GridSearchCV -> Optuna."""
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Default XGBoost
    print("Evaluating Default XGBoost...")
    default_model = XGBClassifier(random_state=random_state, eval_metric="logloss", n_jobs=-1)
    default_model.fit(X_train, y_train)
    def_pred = default_model.predict(X_test)
    def_prob = default_model.predict_proba(X_test)[:, 1]
    res_def = evaluate_classification(y_test, def_pred, def_prob)
    res_def["Approach"] = "Default Model"
    
    # 2. GridSearchCV
    print("Running GridSearchCV...")
    grid_model, grid_params, _ = tune_grid_search(X_train, y_train, random_state=random_state)
    grid_pred = grid_model.predict(X_test)
    grid_prob = grid_model.predict_proba(X_test)[:, 1]
    res_grid = evaluate_classification(y_test, grid_pred, grid_prob)
    res_grid["Approach"] = "GridSearchCV"
    
    # 3. Optuna
    print("Running Optuna Bayesian Optimization...")
    opt_model, opt_params, _ = tune_optuna(X_train, y_train, n_trials=20, random_state=random_state)
    opt_pred = opt_model.predict(X_test)
    opt_prob = opt_model.predict_proba(X_test)[:, 1]
    res_opt = evaluate_classification(y_test, opt_pred, opt_prob)
    res_opt["Approach"] = "Optuna"
    
    df_compare = pd.DataFrame([res_def, res_grid, res_opt])
    cols = ["Approach", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    df_compare = df_compare[cols]
    
    csv_path = os.path.join(output_dir, "tuning_comparison.csv")
    df_compare.to_csv(csv_path, index=False)
    print(f"Saved tuning comparison to '{csv_path}'")
    
    # Save the best tuned model
    save_artifact(opt_model, "models/income/best_tuned_classifier.joblib")
    return df_compare, opt_model

