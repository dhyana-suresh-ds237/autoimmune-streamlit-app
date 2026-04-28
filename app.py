import streamlit as st
import pandas as pd
import joblib

model = joblib.load("autoimmune_model.pkl")
top_features = joblib.load("top_features.pkl")

st.title("Autoimmune Disease Prediction App")

st.write(
    "Enter values for the top 10 important features. "
    "The model will predict the most likely autoimmune disease."
)

input_data = {}

for feature in top_features:
    input_data[feature] = st.number_input(
        label=feature,
        min_value=0.0,
        value=0.0,
        step=0.1
    )

if st.button("Predict Disease"):
    input_df = pd.DataFrame([input_data])
    prediction = model.predict(input_df)[0]
    st.success(f"Predicted Autoimmune Disease: {prediction}")