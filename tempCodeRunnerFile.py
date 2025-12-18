import streamlit as st
import pickle
import numpy as np

# Load the model
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

# App title
st.title("🩺 Diabetes Prediction App")
st.write("Enter the patient's health details below:")

# User input
pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
glucose = st.number_input("Glucose", min_value=0, max_value=200, value=120)
blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=150, value=70)
skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
insulin = st.number_input("Insulin", min_value=0, max_value=1000, value=80)
bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=28.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=2.5, value=0.5)
age = st.number_input("Age", min_value=1, max_value=120, value=33)

# Predict button
if st.button("Predict"):
    # Collect features in the same order used during model training
    input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])

    try:
        prediction = model.predict(input_data)
        if prediction[0] == 1:
            st.error("⚠️ The model predicts this person is likely to have diabetes.")
        else:
            st.success("✅ The model predicts this person is NOT likely to have diabetes.")
    except Exception as e:
        st.error(f"❌ Prediction error: {e}")
