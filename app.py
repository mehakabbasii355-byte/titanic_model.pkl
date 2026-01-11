import streamlit as st
import pandas as pd
import joblib

# Load saved objects
model = joblib.load("titanic_model.pkl")
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")

st.title("🚢 Titanic Survival Prediction")

# User inputs
pclass = st.selectbox("Pclass", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", 0, 100, 25)
sibsp = st.number_input("SibSp", 0, 10, 0)
parch = st.number_input("Parch", 0, 10, 0)
fare = st.number_input("Fare", 0.0, 600.0, 50.0)
embarked = st.selectbox("Embarked", ["C", "Q", "S"])

# Prepare input data (same feature order as training)
input_data = pd.DataFrame({
    "Age": [age],
    "SibSp": [sibsp],
    "Parch": [parch],
    "Fare": [fare],
    "Sex_male": [1 if sex == "male" else 0],
    "Embarked_Q": [1 if embarked == "Q" else 0],
    "Embarked_S": [1 if embarked == "S" else 0],
    "Pclass_2": [1 if pclass == 2 else 0],
    "Pclass_3": [1 if pclass == 3 else 0]
})

# Scale and apply PCA
input_scaled = scaler.transform(input_data)
input_pca = pca.transform(input_scaled)

# Prediction
if st.button("Predict"):
    prediction = model.predict(input_pca)[0]
    if prediction == 1:
        st.success("Survived (1)")
    else:
        st.error("Not Survived (0)")
