"""Exploratory Data Analysis: Wine Chemical Analysis dataset (178 wines, 3 cultivars, 13 chemical features)."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sns.set_theme(style="whitegrid")
OUT = "outputs/"
w = load_wine(as_frame=True)
df = w.data.copy()
df["cultivar"] = pd.Series(w.target).map({0: "Cultivar 0", 1: "Cultivar 1", 2: "Cultivar 2"})
df.to_csv("data/wine.csv", index=False)
features = list(w.data.columns)
pal = {"Cultivar 0": "#440154", "Cultivar 1": "#21918c", "Cultivar 2": "#fde725"}
R = []  # report lines

# ---------- 1. OVERVIEW ----------
R.append(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
R.append(f"Missing values: {int(df.isna().sum().sum())} | Duplicate rows: {int(df.duplicated().sum())}")
R.append("Class balance:\n" + df.cultivar.value_counts().to_string())

# ---------- 2. STATISTICAL SUMMARY ----------
desc = df[features].describe().T
desc["skew"] = df[features].skew()
desc["cv_%"] = desc["std"] / desc["mean"] * 100
desc.round(2).to_csv(OUT + "summary_statistics.csv")
R.append("Most skewed features:\n" + desc["skew"].abs().nlargest(3).round(2).to_string())

# Outliers (IQR rule)
out = {}
for f in features:
    q1, q3 = df[f].quantile([.25, .75]); i = q3 - q1
    out[f] = int(((df[f] < q1 - 1.5 * i) | (df[f] > q3 + 1.5 * i)).sum())
out = pd.Series(out).sort_values(ascending=False)
R.append("Outlier counts (IQR) - top 3:\n" + out.head(3).to_string())

# ---------- 3. DISTRIBUTIONS ----------
fig, axes = plt.subplots(4, 4, figsize=(16, 12)); axes = axes.ravel()
for ax, f in zip(axes, features):
    sns.histplot(df[f], kde=True, ax=ax, color="#3b528b"); ax.set_title(f"{f} (skew {df[f].skew():.2f})", fontsize=10)
for ax in axes[len(features):]: ax.axis("off")
plt.suptitle("Feature Distributions", fontsize=16, fontweight="bold"); plt.tight_layout()
plt.savefig(OUT + "01_distributions.png", dpi=130); plt.close()

# ---------- 4. CORRELATIONS ----------
corr = df[features].corr()
plt.figure(figsize=(11, 9))
sns.heatmap(corr, mask=np.triu(np.ones_like(corr, bool)), annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 8})
plt.title("Correlation Heatmap", fontsize=14, fontweight="bold"); plt.tight_layout()
plt.savefig(OUT + "02_correlation_heatmap.png", dpi=140); plt.close()
pairs = corr.where(np.tril(np.ones(corr.shape), -1).astype(bool)).stack().rename("r")
top_pairs = pairs.reindex(pairs.abs().sort_values(ascending=False).index).head(5).round(3)
R.append("Strongest correlated pairs:\n" + top_pairs.to_string())

# ---------- 5. KEY INFLUENCING FACTORS (feature vs cultivar) ----------
rows = []
for f in features:
    groups = [g[f].values for _, g in df.groupby("cultivar")]
    F, p = stats.f_oneway(*groups)
    ss_b = sum(len(g) * (g.mean() - df[f].mean()) ** 2 for g in groups)
    ss_t = ((df[f] - df[f].mean()) ** 2).sum()
    rows.append({"feature": f, "F_stat": F, "p_value": p, "eta_squared": ss_b / ss_t})
anova = pd.DataFrame(rows).sort_values("eta_squared", ascending=False).reset_index(drop=True).round(4)
anova.to_csv(OUT + "feature_importance_anova.csv", index=False)
R.append("Top factors separating cultivars (eta-squared = share of variance explained by cultivar):\n" +
         anova.head(5)[["feature", "F_stat", "eta_squared"]].to_string(index=False))

plt.figure(figsize=(8, 6)); sns.barplot(data=anova, y="feature", x="eta_squared", color="#3b528b")
plt.title("Key Influencing Factors (variance explained by cultivar)"); plt.xlabel("Eta-squared"); plt.ylabel("")
plt.tight_layout(); plt.savefig(OUT + "03_key_factors.png", dpi=140); plt.close()

top4 = list(anova.feature[:4])
fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
for ax, f in zip(axes, top4):
    sns.boxplot(data=df, x="cultivar", y=f, hue="cultivar", palette=pal, ax=ax, legend=False); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=15)
plt.suptitle("Top 4 Factors by Cultivar", fontsize=15, fontweight="bold"); plt.tight_layout()
plt.savefig(OUT + "04_top_factors_boxplots.png", dpi=140); plt.close()

# ---------- 6. MULTIVARIATE ----------
g = sns.pairplot(df[top4 + ["cultivar"]], hue="cultivar", palette=pal, corner=True, plot_kws={"alpha": .7, "s": 35})
g.figure.suptitle("Pair Plot of Top 4 Factors", y=1.01, fontsize=14, fontweight="bold")
g.savefig(OUT + "05_pairplot.png", dpi=120); plt.close("all")

pca = PCA(n_components=2).fit(StandardScaler().fit_transform(df[features]))
Z = pca.transform(StandardScaler().fit_transform(df[features]))
plt.figure(figsize=(7.5, 6))
sns.scatterplot(x=Z[:, 0], y=Z[:, 1], hue=df.cultivar, palette=pal, s=60, edgecolor="k")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})"); plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
plt.title("PCA: Wines Separate Cleanly into Cultivars"); plt.tight_layout(); plt.savefig(OUT + "06_pca.png", dpi=140); plt.close()
R.append(f"PCA: first two components explain {pca.explained_variance_ratio_.sum():.1%} of variance")

# Group means
gm = df.groupby("cultivar")[top4].mean().round(2)
R.append("Group means of top factors:\n" + gm.to_string())

text = "\n\n".join(R)
open(OUT + "eda_findings.txt", "w").write(text)
print(text)
