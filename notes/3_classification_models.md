# Observations & Analysis: Classification Models Benchmarking

# Part 2: Supervised Learning - Classification

## Objectives
1. Train and evaluate 5 diverse classification algorithms:
   - **Logistic Regression** (Linear baseline)
   - **Decision Tree** (Interpretable non-linear tree)
   - **Random Forest** (Bagging ensemble)
   - **K-Nearest Neighbors** (Instance/distance-based)
   - **XGBoost** (Gradient boosted decision trees)
2. Report comprehensive evaluation metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrices.
3. Answer critical analytical questions on class imbalance and business metric prioritization.

---

### Part 2: Analytical Questions & Answers

1. **Which model performs best overall?**
   - **XGBoost** is the best performing model overall. It achieves the highest **Accuracy (87.09%)**, highest **F1-Score (0.7021)**, and highest **ROC-AUC (0.9262)**. Its gradient-boosted decision trees effectively capture interactions among sparse One-Hot encoded categories and continuous financial features.

2. **Which model has the highest recall?**
   - **K-Nearest Neighbors (KNN)** achieves the highest baseline recall (**65.88%**), correctly identifying 1,539 high-income individuals (compared to 1,485 for XGBoost and 1,326 for Random Forest). KNN groups individuals by nearest demographic clusters in the scaled continuous space.

3. **Which model has the highest precision?**
   - **Random Forest** achieves the highest precision (**79.64%**). When Random Forest flags an individual as earning >$50K, it is accurate ~80% of the time, producing only 339 False Positives.

4. **Why might accuracy alone be misleading?**
   - The dataset suffers from **class imbalance** (~76% `<=50K` vs. ~24% `>50K`). A naive dummy model that predicts every single person makes `<=50K` will mechanically achieve **76.07% accuracy** while having a **Recall of 0.00%** on high earners. Accuracy over-weights the majority class and obscures false negatives.

5. **Which metric would you prioritize if missing a high-income individual is costly?**
   - In a wealth management or premium credit card marketing scenario, **Recall** must be prioritized. A False Negative (missing an eligible high-net-worth customer) directly translates to thousands of dollars in lost lifetime customer value, whereas a False Positive merely costs a small marketing email or postal mailer. Later in Part 10, we will optimize this by lowering the classification decision threshold.
