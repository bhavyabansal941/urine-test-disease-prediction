import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

df = pd.read_csv("data/updated_ckd_dataset_with_stages.csv")

stage_labels = {0: "No CKD", 1: "Stage 1", 2: "Stage 2", 3: "Stage 3", 4: "Stage 4", 5: "Stage 5"}
df["stage_label"] = df["ckd_stage"].map(stage_labels)

# 1. Class distribution — how many patients per stage
plt.figure(figsize=(8, 5))
order = [stage_labels[i] for i in range(6)]
sns.countplot(data=df, x="stage_label", order=order, palette="viridis")
plt.title("Number of Patients per CKD Stage")
plt.xlabel("CKD Stage")
plt.ylabel("Patient Count")
plt.tight_layout()
plt.savefig("eda_stage_distribution.png", dpi=150)
plt.close()

# 2. Key clinical markers by stage — boxplots (the "why" behind the model's decisions)
key_features = ["gfr", "serum_creatinine", "bun", "blood_pressure"]
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for ax, feature in zip(axes.flat, key_features):
    sns.boxplot(data=df, x="stage_label", y=feature, order=order, ax=ax, palette="viridis")
    ax.set_title(f"{feature} across CKD Stages")
    ax.set_xlabel("")
    ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig("eda_clinical_markers_by_stage.png", dpi=150)
plt.close()

# 3. Correlation heatmap — numeric features only
numeric_df = df.select_dtypes(include=["float64", "int64"]).drop(columns=["ckd_stage"], errors="ignore")
plt.figure(figsize=(10, 8))
corr = numeric_df.corr()
sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, square=True)
plt.title("Correlation Heatmap — Numeric Features")
plt.tight_layout()
plt.savefig("eda_correlation_heatmap.png", dpi=150)
plt.close()

# 4. Lifestyle factor breakdown — does stage vary by smoking/diet/stress?
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
sns.countplot(data=df, x="smoking", hue="stage_label", ax=axes[0], palette="viridis")
axes[0].set_title("Stage Distribution by Smoking")
sns.countplot(data=df, x="stress_level", hue="stage_label", ax=axes[1], palette="viridis")
axes[1].set_title("Stage Distribution by Stress Level")
axes[1].legend_.remove()
sns.countplot(data=df, x="diet", hue="stage_label", ax=axes[2], palette="viridis")
axes[2].set_title("Stage Distribution by Diet")
axes[2].legend_.remove()
plt.tight_layout()
plt.savefig("eda_lifestyle_factors.png", dpi=150)
plt.close()

print("Saved 4 EDA visualizations:")
print("- eda_stage_distribution.png")
print("- eda_clinical_markers_by_stage.png")
print("- eda_correlation_heatmap.png")
print("- eda_lifestyle_factors.png")

# Print a few useful summary stats too, for the README
print("\nSummary statistics for key clinical markers by stage:")
print(df.groupby("stage_label")[key_features].mean().round(2))

print(df[["gfr", "serum_creatinine", "bun", "serum_calcium"]].std())
print(df[["gfr", "serum_creatinine", "bun", "serum_calcium"]].isnull().sum())

import numpy as np

# Check for infinite values
print("Infinite values per column:")
print(np.isinf(df.select_dtypes(include=["float64", "int64"])).sum())

# Check for duplicate column names
print("\nDuplicate columns:", df.columns[df.columns.duplicated()].tolist())

# Directly test gfr's correlation with one other column
print("\nDirect gfr vs bun correlation:", df["gfr"].corr(df["bun"]))
print("gfr min/max:", df["gfr"].min(), df["gfr"].max())