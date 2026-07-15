import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Load model and feature list
model = joblib.load("models/best_model_v2.pkl")
feature_columns = joblib.load("models/feature_columns_v2.pkl")

stage_labels = {
    0: "No CKD",
    1: "Stage 1 (Mild)",
    2: "Stage 2 (Mild-Moderate)",
    3: "Stage 3 (Moderate)",
    4: "Stage 4 (Severe)",
    5: "Stage 5 (Kidney Failure)"
}

st.set_page_config(page_title="CKD Stage Predictor", layout="centered")
st.title("Chronic Kidney Disease — Stage Prediction")
st.write("Enter patient clinical values and lifestyle factors to predict CKD stage.")

st.header("Clinical Measurements")
col1, col2 = st.columns(2)

with col1:
    serum_creatinine = st.number_input("Serum Creatinine (mg/dL)", 0.0, 15.0, 1.2, 0.1)
    gfr = st.number_input("GFR (mL/min/1.73m²)", 0.0, 150.0, 90.0, 1.0)
    bun = st.number_input("Blood Urea Nitrogen (mg/dL)", 0.0, 200.0, 15.0, 1.0)
    serum_calcium = st.number_input("Serum Calcium (mg/dL)", 0.0, 15.0, 9.5, 0.1)
    ana = st.selectbox("ANA (Antinuclear Antibody) Positive?", [0, 1])
    c3_c4 = st.number_input("C3/C4 Complement Level", 0.0, 200.0, 100.0, 1.0)

with col2:
    hematuria = st.selectbox("Hematuria (blood in urine)?", [0, 1])
    oxalate_levels = st.number_input("Oxalate Levels (mg/day)", 0.0, 100.0, 30.0, 1.0)
    urine_ph = st.number_input("Urine pH", 4.0, 9.0, 6.0, 0.1)
    blood_pressure = st.number_input("Blood Pressure (mmHg)", 60.0, 220.0, 120.0, 1.0)
    water_intake = st.number_input("Water Intake (liters/day)", 0.0, 10.0, 2.0, 0.1)
    months = st.number_input("Months Since Diagnosis Tracking Began", 0, 120, 12, 1)

st.header("Lifestyle Factors")
col3, col4 = st.columns(2)

with col3:
    physical_activity = st.selectbox("Physical Activity", ["daily", "weekly", "rarely"])
    diet = st.selectbox("Diet", ["balanced", "high protein", "low salt"])
    smoking = st.selectbox("Smoking", ["no", "yes"])
    alcohol = st.selectbox("Alcohol Consumption", ["daily", "never", "occasionally"])

with col4:
    painkiller_usage = st.selectbox("Regular Painkiller Usage", ["no", "yes"])
    family_history = st.selectbox("Family History of CKD", ["no", "yes"])
    weight_changes = st.selectbox("Recent Weight Changes", ["gain", "loss", "stable"])
    stress_level = st.selectbox("Stress Level", ["high", "low", "moderate"])

if st.button("Predict CKD Stage"):
    # Build a feature row matching training columns exactly, starting all at 0
    input_data = {col: 0 for col in feature_columns}

    # Fill numeric fields
    input_data["serum_creatinine"] = serum_creatinine
    input_data["gfr"] = gfr
    input_data["bun"] = bun
    input_data["serum_calcium"] = serum_calcium
    input_data["ana"] = ana
    input_data["c3_c4"] = c3_c4
    input_data["hematuria"] = hematuria
    input_data["oxalate_levels"] = oxalate_levels
    input_data["urine_ph"] = urine_ph
    input_data["blood_pressure"] = blood_pressure
    input_data["water_intake"] = water_intake
    input_data["months"] = months

    # Fill one-hot encoded fields (only set to 1 if not the dropped baseline category)
    if physical_activity == "rarely":
        input_data["physical_activity_rarely"] = 1
    elif physical_activity == "weekly":
        input_data["physical_activity_weekly"] = 1

    if diet == "high protein":
        input_data["diet_high protein"] = 1
    elif diet == "low salt":
        input_data["diet_low salt"] = 1

    if smoking == "yes":
        input_data["smoking_yes"] = 1

    if alcohol == "never":
        input_data["alcohol_never"] = 1
    elif alcohol == "occasionally":
        input_data["alcohol_occasionally"] = 1

    if painkiller_usage == "yes":
        input_data["painkiller_usage_yes"] = 1

    if family_history == "yes":
        input_data["family_history_yes"] = 1

    if weight_changes == "loss":
        input_data["weight_changes_loss"] = 1
    elif weight_changes == "stable":
        input_data["weight_changes_stable"] = 1

    if stress_level == "low":
        input_data["stress_level_low"] = 1
    elif stress_level == "moderate":
        input_data["stress_level_moderate"] = 1

    # Build dataframe in exact column order the model expects
    input_df = pd.DataFrame([input_data])[feature_columns]

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    st.subheader("Prediction Result")
    st.success(f"Predicted: **{stage_labels[prediction]}**")

    st.write("Confidence across all stages:")
    prob_df = pd.DataFrame({
        "Stage": [stage_labels[i] for i in range(len(probabilities))],
        "Probability": probabilities
    })
    st.bar_chart(prob_df.set_index("Stage"))

    st.subheader("What drives this model's predictions?")
    importances = pd.Series(model.feature_importances_, index=feature_columns).sort_values(ascending=False).head(10)
    fig, ax = plt.subplots()
    importances.plot(kind="barh", ax=ax)
    ax.invert_yaxis()
    ax.set_xlabel("Feature Importance")
    ax.set_title("Top 10 Features (Global Model Importance)")
    st.pyplot(fig)

    st.caption("Note: This tool is trained on a public/synthetic dataset for educational and portfolio purposes. It is not a medical diagnostic device.")