import numpy as np
import pandas as pd

def create_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create 5+ domain-specific engineered features and transformations for Adult Census Income."""
    df_out = df.copy()
    
    # 1. capital_net: Net wealth accumulation
    df_out["capital_net"] = df_out["capital_gain"] - df_out["capital_loss"]
    
    # 2. age_group: Life-cycle earning stages
    # Binning age into standard macroeconomic brackets
    df_out["age_group"] = pd.cut(
        df_out["age"],
        bins=[0, 25, 35, 50, 65, 100],
        labels=["Youth_Under25", "EarlyCareer_25_35", "PrimeCareer_36_50", "LateCareer_51_65", "Retiree_Over65"],
        right=True
    ).astype(str)
    
    # 3. hours_per_week_category: Work commitment tiers
    df_out["hours_per_week_category"] = pd.cut(
        df_out["hours_per_week"],
        bins=[0, 34, 40, 55, 100],
        labels=["PartTime", "Standard", "Overtime", "ExtremeOvertime"],
        right=True
    ).astype(str)
    
    # 4. education_level: Grouped educational attainment tiers
    edu_tiers = {
        1: "Primary", 2: "Primary", 3: "Primary", 4: "Primary",
        5: "Primary", 6: "Primary", 7: "Primary", 8: "Primary",
        9: "HighSchool", 10: "SomeCollege", 11: "AssocVoc",
        12: "AssocAcad", 13: "Bachelors", 14: "Masters",
        15: "ProfSchool", 16: "Doctorate"
    }
    df_out["education_level"] = df_out["education_num"].map(edu_tiers).fillna("Other")
    
    # 5. work_intensity: Working hours normalized by estimated adulthood years
    adulthood_years = np.maximum(df_out["age"] - 18, 1)
    df_out["work_intensity"] = df_out["hours_per_week"] / adulthood_years
    
    # 6. Log transformations for heavily right-skewed capital gains/losses
    df_out["log1p_capital_gain"] = np.log1p(np.maximum(df_out["capital_gain"], 0))
    df_out["log1p_capital_loss"] = np.log1p(np.maximum(df_out["capital_loss"], 0))
    
    # 7. Binary investment activity indicators
    df_out["has_capital_gain"] = (df_out["capital_gain"] > 0).astype(int)
    df_out["has_capital_loss"] = (df_out["capital_loss"] > 0).astype(int)
    
    return df_out

