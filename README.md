# Exploratory Data Analysis (EDA) Project: Wine Chemical Analysis

EDA of 178 wines (13 chemical features, 3 cultivars) using statistical summaries, visualizations and correlation analysis.

**Read the full structured report: [EDA_Report.md](EDA_Report.md)**

![PCA](outputs/06_pca.png)

## Highlights
- Clean dataset: 0 missing values, 0 duplicates
- Strongest correlation: flavanoids vs total phenols (r = 0.865)
- Top influencing factors: flavanoids, proline, OD280/OD315, alcohol
- Cultivars separate cleanly in PCA space

## Structure
```
├── data/        wine.csv
├── src/         eda.py
├── outputs/     charts, summary_statistics.csv, feature_importance_anova.csv, eda_findings.txt
├── EDA_Report.md
├── requirements.txt
└── README.md
```

## Run
```bash
pip install -r requirements.txt
python src/eda.py
```

## Tech Stack
Python, Pandas, NumPy, Matplotlib, Seaborn, SciPy, scikit-learn (dataset + PCA)
