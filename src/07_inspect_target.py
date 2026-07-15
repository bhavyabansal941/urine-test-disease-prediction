import pandas as pd

df = pd.read_csv("data/updated_ckd_dataset_with_stages.csv")

print("Unique values in ckd_stage:")
print(df["ckd_stage"].value_counts().sort_index())

print("\nUnique values in ckd_pred:")
print(df["ckd_pred"].value_counts())

print("\nUnique values in cluster:")
print(df["cluster"].value_counts().sort_index())

# Check if ckd_pred and cluster are suspiciously perfectly correlated with ckd_stage
print("\nCross-tab: ckd_pred vs ckd_stage")
print(pd.crosstab(df["ckd_pred"], df["ckd_stage"]))

print("\nCross-tab: cluster vs ckd_stage")
print(pd.crosstab(df["cluster"], df["ckd_stage"]))