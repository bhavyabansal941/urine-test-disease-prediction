import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

df = pd.read_csv("data/ckd_stages_processed.csv")
X = df.drop(columns=["ckd_stage"])
y = df["ckd_stage"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = joblib.load("best_model_v2.pkl")

# Built-in feature importance from XGBoost (fast, no dependency issues)
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("Top 10 features — XGBoost built-in importance:")
print(importances.head(10))

# Permutation importance — shuffles each feature one at a time and measures
# how much model accuracy drops. A feature that matters a lot causes a big drop.
# This is model-agnostic and doesn't rely on numba/shap internals.
print("\nCalculating permutation importance (this takes a moment)...")
perm_result = permutation_importance(
    model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
)

perm_importance = pd.Series(perm_result.importances_mean, index=X.columns).sort_values(ascending=False)
print("\nTop 10 features — Permutation importance:")
print(perm_importance.head(10))

# Plot
plt.figure(figsize=(8, 6))
perm_importance.head(15).plot(kind="barh")
plt.gca().invert_yaxis()
plt.xlabel("Mean accuracy decrease when feature is shuffled")
plt.title("Permutation Feature Importance — CKD Stage Prediction")
plt.tight_layout()
plt.savefig("permutation_importance_v2.png", dpi=150)
print("\nSaved plot to permutation_importance_v2.png")