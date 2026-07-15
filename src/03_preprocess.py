import pandas as pd
import numpy as np

df = pd.read_csv("data/kidney_disease_clean.csv")

# Separate numeric and categorical columns (excluding target)
numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns.tolist()
categorical_cols = df.select_dtypes(include="object").columns.tolist()
categorical_cols.remove("classification")  # target isn't a feature

print("Numeric columns:", numeric_cols)
print("Categorical columns:", categorical_cols)

# Impute numeric missing values with the median (robust to outliers, common clinical-data practice)
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# Impute categorical missing values with the mode (most frequent value)
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Confirm no missing values remain
print("\nRemaining missing values:", df.isnull().sum().sum())

# Encode categorical columns as numbers (models need numeric input)
# Most of these are binary (yes/no, normal/abnormal) so simple mapping works well
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Encode target: ckd = 1, not ckd = 0
df_encoded["classification"] = df_encoded["classification"].map({"ckd": 1, "not ckd": 0})

print("\nFinal shape after encoding:", df_encoded.shape)
print("\nClass balance:")
print(df_encoded["classification"].value_counts())

df_encoded.to_csv("data/kidney_disease_processed.csv", index=False)
print("\nSaved processed data to data/kidney_disease_processed.csv")