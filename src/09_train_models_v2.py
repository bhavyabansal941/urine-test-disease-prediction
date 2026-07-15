import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from xgboost import XGBClassifier
import joblib

df = pd.read_csv("data/processed/ckd_stages_processed.csv")

X = df.drop(columns=["ckd_stage"])
y = df["ckd_stage"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
"Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    "XGBoost": XGBClassifier(eval_metric="mlogloss", random_state=42)
}

results = []

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds),
        "Precision (weighted)": precision_score(y_test, preds, average="weighted"),
        "Recall (weighted)": recall_score(y_test, preds, average="weighted"),
        "F1 (weighted)": f1_score(y_test, preds, average="weighted"),
        "CV Accuracy (5-fold)": cv_scores.mean()
    })

    print(f"\n{'='*50}")
    print(name)
    print('='*50)
    print(classification_report(y_test, preds))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))

results_df = pd.DataFrame(results)
print("\n\nModel Comparison Summary:")
print(results_df.to_string(index=False))
results_df.to_csv("data/model_comparison_v2.csv", index=False)

best_model_name = results_df.loc[results_df["F1 (weighted)"].idxmax(), "Model"]
print(f"\nBest model by weighted F1: {best_model_name}")

if best_model_name == "Logistic Regression":
    joblib.dump(models[best_model_name], "best_model_v2.pkl")
    joblib.dump(scaler, "scaler_v2.pkl")
else:
    joblib.dump(models[best_model_name], "best_model_v2.pkl")

joblib.dump(model, "models/best_model_v2.pkl")
print("Saved best model to models/best_model_v2.pkl")