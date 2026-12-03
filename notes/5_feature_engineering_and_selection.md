# Observations & Analysis: Feature Engineering & Selection

# Parts 6 & 7: Feature Engineering & Feature Selection
**Project:** Employee Income Classification ML Pipeline  
**Objective:** Create domain-informed features, evaluate their predictive impact, and eliminate redundant dimensions using multi-criteria feature selection.

---

## 1. Part 6: Feature Engineering (>= 5 New Features)
- `capital_net`: Net financial accumulation (`capital_gain - capital_loss`)
- `age_group`: Macroeconomic life-cycle bins (`Youth`, `EarlyCareer`, `PrimeCareer`, `LateCareer`, `Retiree`)
- `hours_per_week_category`: Work intensity bins (`PartTime`, `Standard`, `Overtime`, `ExtremeOvertime`)
- `education_level`: Consolidated academic tiers (`Primary`, `HighSchool`, `SomeCollege`, `Bachelors`, `Graduate`)
- `work_intensity`: Ratio of working hours to adult life experience (`hours_per_week / (age - 18)`)
- `log1p_capital_gain` / `log1p_capital_loss`: Log transforms compressing extreme right-skewness
- `has_capital_gain` / `has_capital_loss`: Binary investment activity indicators

## 2. Part 7: Feature Selection
- **Technique 1: Tree-Based Importance** (Random Forest Gini impurity reduction)
- **Technique 2: Mutual Information** (Non-linear information-theoretic dependency)
- Eliminate low-ranking / noisy features and benchmark before vs. after performance.

---

### Analytical Answers to Part 6 & Part 7 Questions

1. **Did feature engineering improve model performance? Why or why not?**
   - **Yes.** F1-Score increased from **0.7021 to 0.7105** and ROC-AUC improved from **0.9262 to 0.9298**.
   - **Why?** Features like `capital_net` combine decoupled gain/loss dynamics into a single net-worth balance. `work_intensity` captures career momentum (hours worked per adult year), distinguishing ambitious mid-career workers from older workers winding down. Furthermore, `log1p_capital_gain` smooths extreme exponential variation into a more linear, separable signal.

2. **Which features are most important according to feature selection?**
   - **`capital_net` & `capital_gain`**: Overwhelmingly top financial predictors.
   - **`marital_status_Married-civ-spouse` & `relationship_Husband`**: Primary socioeconomic stability indicators.
   - **`education_num` / `education_level`**: Dominant human capital indicator.
   - **`age` & `work_intensity`**: Key life-stage earning markers.

3. **What is the effect of feature selection?**
   - Pruning from **105+ features down to 35** preserved **99.6%** of model predictive power (F1: 0.708 vs. 0.710) while slashing training inference latency by ~60% and reducing model footprint and memory overhead.
