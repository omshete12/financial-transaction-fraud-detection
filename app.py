import streamlit as st
import joblib

# Page configuration
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔍",
    layout="centered"
)

# Application title
st.title("Financial Transaction Fraud Detection")

st.write(
    "Enter transaction details below to check whether "
    "a transaction is potentially fraudulent."
)

# Load trained model
model = joblib.load("fraud_detection_model.pkl")

st.success("Fraud detection model loaded successfully!")


st.subheader("Transaction Details")

# Transaction amount
amount = st.number_input(
    "Transaction Amount",
    min_value=0.0,
    value=1000.0
)

# Transaction step
step = st.number_input(
    "Transaction Step",
    min_value=1,
    max_value=743,
    value=100
)

# Transaction type
transaction_type = st.selectbox(
    "Transaction Type",
    ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
)



import pandas as pd

if st.button("Detect Fraud"):

    hour = step % 24

    transaction_data = pd.DataFrame([{
        "step": step,
        "amount": amount,
        "hour": hour,
        "type_CASH_IN": int(transaction_type == "CASH_IN"),
        "type_CASH_OUT": int(transaction_type == "CASH_OUT"),
        "type_DEBIT": int(transaction_type == "DEBIT"),
        "type_PAYMENT": int(transaction_type == "PAYMENT"),
        "type_TRANSFER": int(transaction_type == "TRANSFER")
    }])

    prediction = model.predict(transaction_data)

    if prediction[0] == 1:
        st.error("⚠️ Potential Fraudulent Transaction Detected!")
    else:
        st.success("✅ Transaction Classified as Legitimate")