# Observations & Analysis: Data Understanding & Preprocessing

### Task 2: Justification for Preprocessing Decisions

| Cleaning Action | Technique Chosen | Rationale & Justification |
| :--- | :--- | :--- |
| **Missing Values** | Imputed with `"Unknown"` category | Missing values only existed in categorical features (`workclass`, `occupation`, `native_country`). Dropping rows would discard ~7% of valid data (~3,000+ records), and missingness itself can carry informational signal. |
| **Duplicate Records** | Dropped identical rows (`drop_duplicates`) | Identical demographic profiles across 14 distinct dimensions are likely duplicate survey entries. Removing them prevents data leakage and bias towards over-represented records. |
| **Target Normalization** | Stripped whitespace & trailing periods | Merged test-set variants (e.g. `>50K.` vs `>50K`) into consistent binary classes. |
| **`fnlwgt` Removal** | Dropped | `fnlwgt` is a demographic expansion weight used by the Census Bureau to indicate how many citizens a sample represents. It has no causal or predictive relationship with individual earning power and adds noise. |
| **`education` Removal** | Dropped in favor of `education_num` | `education` (e.g. "Bachelors") and `education_num` (e.g. 13) represent the exact same feature. Keeping both creates strict multicollinearity and unnecessary one-hot dimensions. |
| **Outlier Handling** | Retained (no clipping yet) | Extreme values in `capital_gain` (including `99999`) and `hours_per_week` (up to 99) represent valid, true-world observations of high earners. Tree-based models handle these natively; for distance-based models, we will apply **Robust Scaling** in Task 4. |
