import streamlit as st
import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Diabetes Prediction App", layout="centered")
st.title("🩺 Diabetes Prediction App")

# Load the trained model
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

# Load dataset for visualization
df = pd.read_csv("diabetes.csv")  # Make sure this matches the training dataset

# Sidebar – Visualizations
st.sidebar.header("📊 Data Visualizations")

viz_option = st.sidebar.selectbox("Choose a visualization", [
    "Correlation Heatmap", 
    "Distribution by Outcome", 
    "Feature Importance (if supported)"
])

if viz_option == "Correlation Heatmap":
    st.subheader("🔗 Feature Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

elif viz_option == "Distribution by Outcome":
    st.subheader("📈 Glucose Distribution by Outcome")
    fig, ax = plt.subplots()
    sns.histplot(data=df, x="Glucose", hue="Outcome", kde=True, element="step", stat="density", common_norm=False)
    st.pyplot(fig)

elif viz_option == "Feature Importance (if supported)":
    st.subheader("🔥 Feature Importance")
    try:
        importances = model.feature_importances_
        feature_names = df.drop("Outcome", axis=1).columns
        feat_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False)
        fig, ax = plt.subplots()
        sns.barplot(x="Importance", y="Feature", data=feat_df, ax=ax, palette="viridis")
        st.pyplot(fig)
    except AttributeError:
        st.warning("This model does not support feature importances.")

# Input form
st.header("🧾 Enter Patient Data Below")

pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, step=1)
glucose = st.number_input("Glucose", min_value=0, max_value=200)
bp = st.number_input("Blood Pressure", min_value=0, max_value=150)
skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100)
insulin = st.number_input("Insulin", min_value=0, max_value=900)
bmi = st.number_input("BMI", min_value=0.0, max_value=100.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=2.5)
age = st.number_input("Age", min_value=0, max_value=120)

if st.button("🔍 Predict"):
    input_data = np.array([[pregnancies, glucose, bp, skin_thickness, insulin, bmi, dpf, age]])

    # DEBUG line - check feature count match
    st.write(f"Input shape: {input_data.shape}")
    try:
        expected_features = model.n_features_in_
        if input_data.shape[1] != expected_features:
            st.error(f"❌ Feature mismatch: Model expects {expected_features} features, but got {input_data.shape[1]}")
        else:
            prediction = model.predict(input_data)

            if prediction[0] == 1:
                st.error("⚠️ The model predicts you are likely to have diabetes.")
                pie_labels = ['Diabetic', 'Non-Diabetic']
                pie_data = [1, 0]
            else:
                st.success("✅ The model predicts you are unlikely to have diabetes.")
                pie_labels = ['Diabetic', 'Non-Diabetic']
                pie_data = [0, 1]

            # Show pie chart
            fig, ax = plt.subplots()
            ax.pie(pie_data, labels=pie_labels, autopct='%1.1f%%', startangle=90, colors=['red', 'green'])
            ax.axis('equal')
            st.pyplot(fig)
    except AttributeError:
        st.error("❗Model is missing attribute 'n_features_in_'. Was it trained properly?")
