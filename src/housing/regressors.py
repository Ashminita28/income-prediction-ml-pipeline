from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

def get_regressors(random_state: int = 42) -> dict:
    """Return dictionary of the 5 required regression algorithms."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=random_state),
        "Lasso Regression": Lasso(alpha=0.01, random_state=random_state, max_iter=2000),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            random_state=random_state,
            n_jobs=-1
        ),
        "XGBoost Regressor": XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=random_state,
            n_jobs=-1
        )
    }

