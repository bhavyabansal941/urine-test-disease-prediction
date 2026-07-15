# Chronic Kidney Disease Stage Prediction

A machine learning system that predicts CKD (Chronic Kidney Disease) stage — from no disease through Stage 5 (kidney failure) — using clinical measurements and lifestyle factors. Includes a full data pipeline, model comparison, explainability analysis, and an interactive Streamlit demo app.

## Live Demo
Run locally with:
```bash
streamlit run app.py
```

## Problem Statement
Early and accurate staging of chronic kidney disease is critical for treatment planning. This project builds a multi-class classifier that predicts one of six CKD stages (0 = No CKD, 1-5 = increasing severity) from 21 clinical and lifestyle features, including key urinalysis and blood markers (GFR, serum creatinine, BUN, urine pH, hematuria, and more).

## Dataset
- **Source:** [CKD Dataset with Stages](https://www.kaggle.com/datasets/aryannandanwar/ckdchronic-kidney-disease-dataset-with-stages) (Kaggle)
- **Size:** 4,000 patient records, 23 original features
- **Note:** This dataset is synthetically generated (confirmed by the complete absence of missing values across all 4,000 rows, which is highly atypical for real clinical data). It is used here for educational and portfolio purposes, not as a claim of real-world clinical validation.

## Data Quality & Leakage Detection
Before modeling, two columns (`ckd_pred`, `cluster`) were identified as **data leakage** — they were derived from the target variable itself rather than being genuine input features. Cross-tabulation confirmed `ckd_pred` perfectly separated Stage 0 from all other stages, meaning any model trained on it would achieve artificially inflated scores without learning real signal. Both columns were dropped before training.

## Methodology
1. **Data cleaning:** Verified zero missing values, checked for infinite values and duplicate columns, confirmed clean categorical encodings.
2. **Preprocessing:** One-hot encoding for categorical lifestyle features (diet, smoking, stress level, etc.); leakage columns removed.
3. **Model comparison:** Logistic Regression, Random Forest, and XGBoost, evaluated with stratified 80/20 train-test split and 5-fold cross-validation.
4. **Evaluation:** Weighted precision, recall, F1, and per-class confusion matrices (appropriate for a 6-class, moderately imbalanced target).
5. **Explainability:** Permutation importance (model-agnostic; used in place of SHAP due to an environment-level dependency conflict with `numba` on the development machine).

## Results

| Model | Accuracy | Weighted F1 | 5-Fold CV Accuracy |
|---|---|---|---|
| Logistic Regression | 93.75% | 0.937 | 0.940 |
| Random Forest | 98.63% | 0.985 | 0.984 |
| **XGBoost (best)** | **98.75%** | **0.987** | **0.985** |

Nearly all misclassifications occurred between adjacent stages (e.g., Stage 0 vs. Stage 1), while the model almost never confused early-stage and late-stage patients — a pattern consistent with real clinical difficulty in distinguishing early disease boundaries.

## Explainability & Clinical Validation
Permutation importance identified **GFR (Glomerular Filtration Rate)** as the dominant predictor by a wide margin, followed by C3/C4 complement levels, BUN, and blood pressure — all established clinical kidney function markers. This was cross-validated against the raw data: mean GFR declined smoothly and monotonically across all six stages (111 → 7), directly matching real-world CKD progression. Lifestyle factors (smoking, diet, stress) showed minimal influence on predictions, consistent with their weak visual separation across stages in EDA.

![Feature Importance](visuals/permutation_importance_v2.png)

## Exploratory Data Analysis
![Clinical Markers by Stage](visuals/eda_clinical_markers_by_stage.png)
![Stage Distribution](visuals/eda_stage_distribution.png)

## Interactive App
A Streamlit app (`app.py`) allows users to input patient values and receive:
- Predicted CKD stage
- Prediction confidence across all 6 stages
- A live feature importance chart

**Disclaimer:** This tool is built for educational and portfolio purposes only. It is not a medical diagnostic device and should not be used for real clinical decision-making.

## Project Structure
├── app.py                  # Streamlit demo app
├── requirements.txt
├── data/
│   ├── raw/                # Original datasets
│   └── processed/          # Cleaned/encoded datasets
├── models/                 # Trained model + encoder artifacts
├── src/                    # Pipeline scripts (exploration → cleaning → training → explainability)
└── visuals/                # EDA and model explainability plots

## Tech Stack
Python, pandas, scikit-learn, XGBoost, Streamlit, matplotlib, seaborn

## Setup
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```