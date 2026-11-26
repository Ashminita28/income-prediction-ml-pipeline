# Observations & Analysis: Encoding & Feature Scaling

# Part 1: Encoding & Feature Scaling 

## Overview
- **Task 3: Categorical Encoding:** Compare One-Hot Encoding vs. Ordinal Encoding, analyze dimensionality, and justify final encoding strategy.
- **Task 4: Feature Scaling:** Experiment with `StandardScaler`, `MinMaxScaler`, and `RobustScaler`, visualize resistance to outliers, and select the optimal scaler.

---

---

## Task 3: Categorical Encoding
In this task, we:
1. Separate features and target, and perform a **Stratified Train/Test Split (80/20)** to prevent **Data Leakage**.
2. Compare **One-Hot Encoding** vs. **Ordinal Encoding** on all categorical columns.
3. Document dimensionality expansion, sparsity, and mathematical appropriateness.
4. Formulate the final encoding strategy.

---

### Task 3: Final Encoding Strategy & Justification

1. **One-Hot vs. Ordinal Encoding Evaluation:**
   - **Ordinal Encoding** converts categories into sequential integers ($0, 1, 2, \dots$). While it preserves low dimensionality (7 columns), it imposes an **unintended linear order**. For example, assigning `Federal-gov = 0`, `Local-gov = 1`, and `Private = 2` falsely tells linear and distance-based algorithms that `Private` is twice the value of `Local-gov`.
   - **One-Hot Encoding** creates independent indicator variables, treating all demographic levels as equidistant without imposing false hierarchies.

2. **Final Strategy:**
   - **One-Hot Encoding with `handle_unknown='ignore'`** is selected for all nominal categorical columns.
   - The ordinal nature of educational attainment is already natively encoded by **`education_num`** (1 to 16 years).
   - `handle_unknown='ignore'` ensures that any rare categories appearing in unseen test or production data are gracefully mapped to all zeros without crashing the pipeline.

---

---

## Task 4: Feature Scaling
In this task, we:
1. Experiment with three fundamental scaling methods on continuous numerical features:
   - **`StandardScaler`**: $z = \frac{x - \mu}{\sigma}$
   - **`MinMaxScaler`**: $x_{scaled} = \frac{x - x_{min}}{x_{max} - x_{min}}$
   - **`RobustScaler`**: $x_{scaled} = \frac{x - \text{median}}{IQR}$
2. Evaluate their behavior under extreme outliers in `capital_gain` and `capital_loss`.
3. Select the best scaler and export the final preprocessed datasets.

---

### Task 4: Feature Scaler Selection & Justification

| Scaler | Mathematical Formula | Sensitivity to Outliers | Suitability for this Dataset |
| :--- | :--- | :--- | :--- |
| **`StandardScaler`** | $z = \frac{x - \mu}{\sigma}$ | **High** | Both mean ($\mu$) and standard deviation ($\sigma$) are strongly distorted by extreme values (e.g., `capital_gain = 99,999`). As a result, 92%+ of non-gain earners are compressed into a tight negative cluster. |
| **`MinMaxScaler`** | $x_{scaled} = \frac{x - x_{min}}{x_{max} - x_{min}}$ | **Very High** | Compresses values into $[0, 1]$. Because the maximum of `capital_gain` is 99,999 while the 75th percentile is 0, normal earners are squashed into $[0, 0.01]$, destroying relative variance. |
| **`RobustScaler` (Selected)** | $x_{scaled} = \frac{x - \text{median}}{IQR}$ | **Robust** | Uses the **median** ($50^{th}$ percentile) and **Interquartile Range** ($Q_3 - Q_1$). Since the median and IQR of `capital_gain` and `capital_loss` are zero-bounded, it preserves relative distance without allowing the 99,999 top-coded cap to warp the scaling of regular earners. |

**Final Selection:**  
**`RobustScaler`** is our primary scaler for distance-sensitive algorithms (KNN, Logistic Regression), while tree-based ensembles (Decision Tree, Random Forest, XGBoost) remain invariant to monotonic scaling.
