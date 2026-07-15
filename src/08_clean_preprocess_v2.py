import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("../data/raw/updated_ckd_dataset_with_stages.csv")

#Drop leaked/derived columns — confirmed via cross-tab that these
# encode the answer itself rather than being real clinical inputs
df= df.drop(columns=["ckd_pred", "cluster"])

# Identify categorical (text) columns to encode
categorical_cols = df.select_dtypes(include="object").columns.tolist()
print("Categorical columns to encode:", categorical_cols)

for col in categorical_cols:
    print(f"\n{col} unique values:" , df[col].unique())
    print(df[col].value_counts())

# One-hot encode categorical features (diet, smoking, alcohol, etc.)
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

print("\nFinal shape after encoding:", df_encoded.shape)
print("\nFinal columns:")
print(df_encoded.columns.tolist())

df_encoded.to_csv("../data/processed/ckd_stages_processed.csv", index=False)
print("\nSaved processed data to ../data/processeddone/ckd_stages_processed.csv")