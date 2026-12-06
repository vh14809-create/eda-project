# Exploratory Data Analysis Report: Wine Chemical Analysis

## 1. Objective
Explore the chemical profile of 178 wines grown in the same region of Italy from three different grape cultivars, to uncover patterns, correlations and the factors that best distinguish one cultivar from another.

## 2. Dataset Overview
| Item | Value |
|---|---|
| Rows / Columns | 178 / 14 (13 chemical features + cultivar) |
| Missing values | 0 |
| Duplicate rows | 0 |
| Class balance | Cultivar 1: 71, Cultivar 0: 59, Cultivar 2: 48 (fairly balanced) |

The data is clean, so no imputation was needed. Full statistics are in `outputs/summary_statistics.csv`.

## 3. Statistical Summary
- Features sit on very different scales (proline ranges in the hundreds to over 1,600, while hue is about 1), so **scaling is required** before distance-based or linear models.
- **Magnesium (skew 1.10)**, **malic acid (1.04)** and **color intensity (0.87)** are the most right-skewed.
- Outliers (IQR rule) are few: at most 4 per feature (magnesium, alcalinity of ash, color intensity), so none were removed.

![Distributions](outputs/01_distributions.png)

## 4. Correlation Analysis
Strongest relationships between features:

| Pair | r |
|---|---|
| flavanoids vs total phenols | **0.865** |
| OD280/OD315 vs flavanoids | 0.787 |
| OD280/OD315 vs total phenols | 0.700 |
| proanthocyanins vs flavanoids | 0.653 |
| proline vs alcohol | 0.644 |

**Insight:** the phenol-related features (total phenols, flavanoids, OD280/OD315, proanthocyanins) move together, which signals **multicollinearity**. Keep this in mind for regression models.

![Heatmap](outputs/02_correlation_heatmap.png)

## 5. Key Influencing Factors
I ran a one-way ANOVA of each feature against the cultivar, and used eta-squared as the share of variance explained by cultivar.

| Rank | Feature | F-statistic | Eta-squared |
|---|---|---|---|
| 1 | Flavanoids | 233.9 | 0.728 |
| 2 | Proline | 207.9 | 0.704 |
| 3 | OD280/OD315 | 190.0 | 0.685 |
| 4 | Alcohol | 135.1 | 0.607 |
| 5 | Color intensity | 120.7 | 0.580 |

All 13 features differ significantly between cultivars. Group means for the top factors:

| Cultivar | Flavanoids | Proline | OD280/OD315 | Alcohol |
|---|---|---|---|---|
| 0 | 2.98 | 1115.7 | 3.16 | 13.74 |
| 1 | 2.08 | 519.5 | 2.79 | 12.28 |
| 2 | 0.78 | 629.9 | 1.68 | 13.15 |

![Key factors](outputs/03_key_factors.png)
![Boxplots](outputs/04_top_factors_boxplots.png)

## 6. Multivariate View
- The pair plot shows distinct clusters in the top factors.
- PCA on standardized data: the first two components explain **55.4%** of variance, and the three cultivars separate cleanly.

![PCA](outputs/06_pca.png)

## 7. Conclusions
1. The data is clean, with no missing values or duplicates.
2. **Flavanoids and proline** are the strongest single indicators of cultivar.
3. **Cultivar 0** is high in proline and alcohol. **Cultivar 2** is very low in flavanoids. **Cultivar 1** has the lowest alcohol.
4. Phenol-related features are highly correlated, so redundant features can be dropped or combined (for example with PCA).
5. The cultivars are well separated, so a classifier should perform very well on this data.

## 8. Limitations
Only 178 samples, and an association found by ANOVA does not prove causation.
