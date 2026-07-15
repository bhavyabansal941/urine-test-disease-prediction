import pandas as pd
import numpy as np

# Load raw data
df = pd.read_csv("data/kidney_disease.csv")

# Drop the id column — not a real feature
df = df.drop(columns=["id"])

# Strip whitespace from column names (some have trailing spaces)
df.columns = df.columns.str.strip()

# Fix numeric columns that got loaded as text due to stray characters
for col in ["pcv", "wc", "rc"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Strip whitespace from all text/categorical columns
# (this dataset has values like 'yes ' or '\tno' due to formatting issues)
text_cols = df.select_dtypes(include="object").columns
for col in text_cols:
    df[col] = df[col].astype(str).str.strip()
    df[col] = df[col].replace("nan", np.nan)  # restore real NaNs lost in the str conversion

# Standardize the target column (some rows say 'ckd\t' instead of 'ckd')
df["classification"] = df["classification"].replace({"ckd\t": "ckd", "notckd": "not ckd"})

print("Shape after cleaning:", df.shape)
print("\nUnique values in classification:", df["classification"].unique())
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# Save cleaned version for the next step
df.to_csv("data/kidney_disease_clean.csv", index=False)
print("\nSaved cleaned data to data/kidney_disease_clean.csv")