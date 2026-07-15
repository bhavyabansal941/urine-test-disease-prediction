import pandas as pd

# Load the dataset
df = pd.read_csv("data/kidney_disease.csv")

# First Look
print("Shape of the dataset:" , df.shape)
print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 rows of the dataset:")
print(df.head())

print("\nData types and non-null counts:")
print(df.info())

print("\nMissing values in each column:")
print(df.isnull().sum())