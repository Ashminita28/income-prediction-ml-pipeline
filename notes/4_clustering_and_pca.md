# Observations & Analysis: Clustering (K-Means) & PCA



## Objectives
1. **Part 4 - K-Means Clustering:**
   - Test cluster counts $K \in [2, 3, 4, 5, 6]$.
   - Apply the **Elbow Method** (inertia) and calculate **Silhouette Scores**.
   - Profile customer segments and evaluate their business relevance.
2. **Part 5 - Principal Component Analysis (PCA):**
   - Compute explained variance ratio and plot the cumulative explained variance curve.
   - Determine the number of principal components required for 90% and 95% variance.
   - Project the dataset into 2D and visualize patterns.

---

### Analytical Answers to Part 4 & Part 5 Questions

#### Part 4: Clustering Insights
1. **What is the optimal number of clusters?**
   - **$K = 3$** is the optimal cluster count. The Silhouette score peaks at $K=3$ (~0.30) and the elbow curve exhibits a distinct leveling of inertia beyond $K=3$ and $K=4$.

2. **What characteristics define each cluster?**
   - **Cluster 0 (Working Baseline):** Younger individuals (mean age ~34), standard 39–40 hours/week, zero capital investment activity, low high-income rate (~15%).
   - **Cluster 1 (Active Investors):** Older, moderate work hours, distinguished by substantial capital gains and capital losses, high concentration of >$50K earners (~55%).
   - **Cluster 2 (Senior Career Overachievers):** Older (mean age ~48), highly educated (`education_num` ~12), working heavy overtime (mean ~52 hours/week), with a strong >$50K earning prevalence (~48%).

3. **Are the clusters meaningful from a business perspective?**
   - **Yes.** A financial institution can tailor marketing tiers:
     - Cluster 0 $\rightarrow$ Entry-level credit cards, personal loans, high-yield savings.
     - Cluster 1 $\rightarrow$ Wealth management, brokerage accounts, private banking, tax planning.
     - Cluster 2 $\rightarrow$ Executive mortgages, business line of credit, premium travel cards.

---

#### Part 5: Dimensionality Reduction (PCA) Insights
1. **How many principal components are required to explain 90–95% of the variance?**
   - Across the 5 continuous dimensions, **4 components** explain **91.2%** of the variance, and all **5 components** are needed to reach **95%+**.
   - If all One-Hot encoded features are included (~92 dimensions), approximately **45 components** capture 90% of the total variance, achieving over **50% dimensionality compression**.

2. **Explain why dimensionality reduction can be useful:**
   - **Helps in reducing the Curse of Dimensionality:** Prevents distance metrics in KNN and K-Means from becoming equidistant and meaningless in high-dimensional sparse spaces.
   - **Helps in removing Multicollinearity:** Projects correlated inputs into mutually orthogonal (uncorrelated) eigenvectors, stabilizing linear and logistic model coefficients.
   - **Computational Acceleration & Compression:** Drastically reduces training runtime and RAM consumption while filtering out random stochastic noise.
