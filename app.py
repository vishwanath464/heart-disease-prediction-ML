from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="centered")

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "KNN_heart.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    columns = joblib.load(BASE_DIR / "columns.pkl")
    return model, scaler, columns


model, scaler, expected_columns = load_artifacts()

st.title("Heart Disease Prediction")
st.write("Enter the patient details below to predict heart disease risk using the trained KNN model.")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=54, step=1)
    sex = st.selectbox("Sex", ["M", "F"])
    chest_pain = st.selectbox(
        "Chest Pain Type",
        ["ATA", "NAP", "TA", "ASY"],
        help="ATA: Atypical Angina, NAP: Non-Anginal Pain, TA: Typical Angina, ASY: Asymptomatic",
    )
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=220, value=130, step=1)
    cholesterol = st.number_input("Cholesterol (mg/dL)", min_value=50, max_value=650, value=223, step=1)
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")

with col2:
    resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    max_hr = st.number_input("Max Heart Rate", min_value=50, max_value=220, value=138, step=1)
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["N", "Y"])
    oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=-3.0, max_value=7.0, value=0.6, step=0.1)
    st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

if st.button("Predict", type="primary", use_container_width=True):
    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        f"Sex_{sex}": 1,
        f"ChestPainType_{chest_pain}": 1,
        f"RestingECG_{resting_ecg}": 1,
        f"ExerciseAngina_{exercise_angina}": 1,
        f"ST_Slope_{st_slope}": 1,
    }

    input_df = pd.DataFrame([raw_input]).reindex(columns=expected_columns, fill_value=0)
    scaled_input = scaler.transform(input_df)

    prediction = model.predict(scaled_input)[0]
    risk_prob = model.predict_proba(scaled_input)[0][1]

    if prediction == 1:
        st.error(f"High Risk of Heart Disease (Estimated probability: {risk_prob:.1%})")
    else:
        st.success(f"Low Risk of Heart Disease (Estimated probability: {risk_prob:.1%})")

st.caption("Educational ML demo only — not a medical diagnosis.")