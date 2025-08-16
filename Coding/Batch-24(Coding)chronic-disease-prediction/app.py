import streamlit as st
import numpy as np
import joblib

model_path = r"C:\Users\peddi\Desktop\chronic-disease-prediction\rf_model.joblib" 
model = joblib.load(model_path)

st.title("ChronicDisease Prediction")
st.write("Enter the patient details below:")

age = st.number_input("Age", min_value=0, max_value=120, value=48)
blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=80)
specific_gravity = st.selectbox("Specific Gravity", options=[1.005, 1.010, 1.015, 1.020, 1.025], index=3)
albumin = st.slider("Albumin", min_value=0, max_value=5, value=1)
blood_glucose_random = st.number_input("Blood Glucose Random", min_value=0.0, max_value=500.0, value=121.0)
blood_urea = st.number_input("Blood Urea", min_value=0.0, max_value=300.0, value=36.0)
serum_creatinine = st.number_input("Serum Creatinine", min_value=0.0, max_value=10.0, value=1.2)
haemoglobin = st.number_input("Haemoglobin", min_value=0.0, max_value=20.0, value=15.4)
diabetes_mellitus = st.selectbox("Diabetes Mellitus", options=["No", "Yes"])

input_data = np.array([
    age, blood_pressure, specific_gravity, albumin,
    blood_glucose_random, blood_urea, serum_creatinine,
    haemoglobin, 1 if diabetes_mellitus == "Yes" else 0
]).reshape(1, -1)

if st.button("Predict"):
    try:
        prediction = model.predict(input_data)
        if prediction[0] == 1:
            st.error("The patient is likely to have chronic disease.")
        else:
            st.success("The patient is unlikely to have chronic disease.")
    except Exception as e:
        st.error(f"Error during prediction: {e}")
