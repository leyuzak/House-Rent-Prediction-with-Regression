import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="House Rent Prediction", page_icon="🏠", layout="centered")
st.title("🏠 House Rent Prediction")
st.write("Enter the house details below to predict the monthly rent.")

@st.cache_resource
def load_artifacts():
    model = joblib.load("rent_model.pkl")
    encoders = joblib.load("encoders.pkl")
    features = joblib.load("features.pkl")
    use_log = joblib.load("use_log.pkl")
    return model, encoders, features, use_log

model, encoders, features, use_log = load_artifacts()

user_input = {}

for col in features:
    label = col.lower()
    if col in encoders:
        options = list(encoders[col].classes_)
        choice = st.selectbox(label, options)
        user_input[col] = encoders[col].transform([choice])[0]
    else:
        user_input[col] = st.number_input(label, min_value=0.0, step=1.0)

if st.button("Predict Rent"):
    x_input = pd.DataFrame([user_input], columns=features)
    y_pred = model.predict(x_input)[0]
    if use_log:
        y_pred = np.expm1(y_pred)
    st.success(f"Predicted Rent: {y_pred:,.2f}")
