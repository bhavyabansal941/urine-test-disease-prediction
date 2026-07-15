import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from xgboost import XGBClassifier
import joblib

df = pd.read_csv("data/kidney_disease_processed.csv")

X = df.drop(columns=["classification"])
y = df["classification"]

# Split: 80% train, 20% test, stratified so class balance is preserved in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features — Logistic Regression needs this, tree models don't but it doesn't hurt
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42)
}

results = []

for name, model in models.items():
    # Logistic Regression uses scaled data; tree models use raw data
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        probs = model.predict_proba(X_test_scaled)[:, 1]
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds),
        "Recall": recall_score(y_test, preds),
        "F1": f1_score(y_test, preds),
        "ROC-AUC": roc_auc_score(y_test, probs),
        "CV Accuracy (5-fold)": cv_scores.mean()
    })

    print(f"\n{'='*50}")
    print(f"{name}")
    print(f"{'='*50}")
    print(classification_report(y_test, preds, target_names=["not ckd", "ckd"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))

results_df = pd.DataFrame(results)
print("\n\nModel Comparison Summary:")
print(results_df.to_string(index=False))

results_df.to_csv("data/model_comparison.csv", index=False)

# Save the best model + scaler for the Streamlit app later
best_model_name = results_df.loc[results_df["F1"].idxmax(), "Model"]
print(f"\nBest model by F1 score: {best_model_name}")

if best_model_name == "Logistic Regression":
    joblib.dump(models[best_model_name], "best_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
else:
    joblib.dump(models[best_model_name], "best_model.pkl")

joblib.dump(list(X.columns), "feature_columns.pkl")
print("Saved best model to best_model.pkl")