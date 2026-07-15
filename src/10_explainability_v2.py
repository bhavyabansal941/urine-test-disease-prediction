import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/ckd_stages_processed.csv")
X = df.drop(columns=["ckd_stage"])
y = df["ckd_stage"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = joblib.load("best_model_v2.pkl")

# Feature importance from XGBoost directly
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("Top 10 most important features:")
print(importances.head(10))

# SHAP for multi-class — use a sample of test data for speed (SHAP can be slow on large sets)
sample = X_test.sample(n=200, random_state=42)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(sample)

# For multi-class XGBoost, shap_values is typically an array of shape (n_samples, n_features, n_classes)
# We'll plot importance averaged across all classes
plt.figure()
if isinstance(shap_values, list):
    # Older SHAP versions: list of arrays, one per class
    mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
else:
    # Newer SHAP versions: single 3D array
    mean_abs_shap = np.abs(shap_values).mean(axis=(0, 2)) if shap_values.ndim == 3 else np.abs(shap_values).mean(axis=0)

shap_importance = pd.Series(mean_abs_shap, index=X.columns).sort_values(ascending=False)
print("\nTop 10 features by mean |SHAP value| across all stages:")
print(shap_importance.head(10))

shap_importance.head(15).plot(kind="barh")
plt.gca().invert_yaxis()
plt.xlabel("Mean |SHAP value| (average impact on stage prediction)")
plt.title("Feature Importance — CKD Stage Prediction")
plt.tight_layout()
plt.savefig("shap_importance_v2.png", dpi=150)
print("\nSaved plot to shap_importance_v2.png")