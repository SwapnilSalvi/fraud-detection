import streamlit as st
import pickle
import os
from src.utils import predict_fraud, get_risk_level

# Check files exist
if not os.path.exists('model.pkl'):
    st.error("Model not found. Run training first.")
    st.stop()

# Load model & scalers
model = pickle.load(open('model.pkl', 'rb'))
scaler_time = pickle.load(open('scaler_time.pkl', 'rb'))
scaler_amount = pickle.load(open('scaler_amount.pkl', 'rb'))

# UI
st.set_page_config(page_title="Fraud Detection App")

st.title("💳 Credit Card Fraud Detection")
st.write("Enter transaction details")

# Inputs
time = st.number_input("Transaction Time", value=10000.0)
amount = st.number_input("Transaction Amount", value=100.0)

st.subheader("PCA Features (V1–V28)")
v_features = [st.number_input(f"V{i}", value=0.0) for i in range(1, 29)]

# Predict
if st.button("Predict Fraud"):

    input_data = [time] + v_features + [amount]

    prediction, prob = predict_fraud(
        model,
        scaler_time,
        scaler_amount,
        input_data
    )

    st.subheader("Result")

    if prediction == 1:
        st.error("⚠️ Fraudulent Transaction Detected")
    else:
        st.success("✅ Legitimate Transaction")

    st.write(f"Fraud Probability: {prob:.4f}")
    st.write(f"Risk Level: {get_risk_level(prob)}")