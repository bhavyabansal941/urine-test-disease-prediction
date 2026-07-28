# 🔬 Chronic Kidney Disease Stage Prediction System

A production-ready machine learning pipeline that stages Chronic Kidney Disease (CKD) severity — from Stage 0 (No CKD) through Stage 5 (Kidney Failure) — using clinical biomarkers and lifestyle features. Includes a complete ETL pipeline, target leakage prevention filters, and an interactive Streamlit UI.

---

## 🔗 Project Links
- **GitHub Repository:** [https://github.com/bhavyabansal941/urine-test-disease-prediction](https://github.com/bhavyabansal941/urine-test-disease-prediction)
- **Live Demo App:** Run locally using Streamlit.

---

## 🚀 Key Features

- **Decoupled Data Pipeline:** Pre-processing scripts scale numerical biomarkers and one-hot encode categorical features without Contamination.
- **Leakage Prevention Filters:** Systematic identification and removal of post-diagnostic target-derived features (`ckd_pred`, `cluster`) to guarantee clinical model validity.
- **Explainable Diagnostics:** Features Permutation Importance evaluations demonstrating model-agnostic feature weights.
- **Interactive Staging Panel:** A Streamlit dashboard allowing medical clinicians to input parameters and retrieve diagnostic confidence logs.
- **Multi-Class Evaluation Matrix:** Per-class evaluations accounting for class imbalances across the 6 staging targets.

---

## ⚙️ Pipeline Architecture

```mermaid
graph TD
    A[Raw Patient Records] -->|ETL Cleaning| B[Decouple Target Leakage]
    B -->|Imputation & Encoding| C[Scaled Feature Matrix]
    C -->|Cross-Validation Split| D[Model Training Engine]
    D -->|Hyperparameter Tuning| E[Optimized XGBoost Estimator]
    E -->|Permutation Evaluations| F[Matplotlib Clinical Insights]
    E -->|Local GUI| G[Streamlit Staging Panel]
```

---

## 📁 Repository Directory Structure

```
├── data/
│   ├── raw/                # Original Kaggle clinical records
│   └── processed/          # Cleaned, split, and normalized matrices
├── models/                 # Serialized model bins and encoder pipelines
├── src/                    # Pipeline scripts (ETL, modeling, metrics)
├── visuals/                # Permutation plots and correlation graphs
├── app.py                  # Streamlit graphical interface
├── requirements.txt      # Python dependencies
└── README.md             # Documentation
```

---

## 🛠️ Tech Stack & Libraries

- **Language:** Python
- **Libraries:** Scikit-Learn, XGBoost, Pandas, NumPy
- **Visuals:** Matplotlib, Seaborn
- **GUI:** Streamlit

---

## 🖥️ Local Installation Guide

1. **Clone the repository and build virtual environment:**
   ```bash
   git clone https://github.com/bhavyabansal941/urine-test-disease-prediction.git
   cd urine-test-disease-prediction
   python -m venv venv
   venv\Scripts\activate
   ```

2. **Install requirements:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit interface:**
   ```bash
   streamlit run app.py
   ```

---

## 📊 Performance & Staging Benchmarks

The models were evaluated using 5-fold cross-validation on stratified splits:

| Model Estimator | Baseline Accuracy | Weighted F1-Score | 5-Fold CV Accuracy |
|---|---|---|---|
| Logistic Regression | 93.75% | 0.937 | 0.940 |
| Random Forest | 98.63% | 0.985 | 0.984 |
| **XGBoost (Tuned)** | **98.75%** | **0.987** | **0.985** |

---

## 🔬 Clinical Explainability Insight
Permutation importance identified **GFR (Glomerular Filtration Rate)** as the dominant predictor by a wide margin, followed by C3/C4 complement levels, BUN, and blood pressure — all established clinical kidney function markers. This matches real-world CKD staging definitions (where GFR represents the primary criterion for functional classification).

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.