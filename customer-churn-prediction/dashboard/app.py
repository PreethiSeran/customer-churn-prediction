"""
app.py
------
Streamlit dashboard for the Customer Churn Prediction project.

Run with:
    streamlit run dashboard/app.py
"""

import pickle
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import streamlit as st

from src.preprocess import clean_data, load_data, CATEGORICAL_COLS, NUMERIC_COLS

st.set_page_config(page_title="Customer Churn Dashboard", layout="wide")

st.title("📊 Customer Churn Prediction Dashboard")
st.caption("Explore churn patterns and predict churn risk for a sample customer.")


@st.cache_data
def get_data():
    return clean_data(load_data())


@st.cache_resource
def get_model():
    with open("outputs/best_model.pkl", "rb") as f:
        return pickle.load(f)


df = get_data()
bundle = get_model()
model = bundle["model"]
scaler = bundle["scaler"]
encoders = bundle["encoders"]
feature_cols = bundle["feature_cols"]

tab1, tab2 = st.tabs(["📈 Overview", "🔮 Predict Churn"])

with tab1:
    col1, col2, col3 = st.columns(3)
    churn_rate = (df["Churn"] == "Yes").mean() * 100
    col1.metric("Total Customers", len(df))
    col2.metric("Churn Rate", f"{churn_rate:.1f}%")
    col3.metric("Avg Monthly Charges", f"${df['MonthlyCharges'].mean():.2f}")

    st.subheader("Churn by Contract Type")
    st.bar_chart(df.groupby(["Contract", "Churn"]).size().unstack(fill_value=0))

    st.subheader("Monthly Charges Distribution")
    st.bar_chart(df["MonthlyCharges"].round(-1).value_counts().sort_index())

with tab2:
    st.subheader("Enter customer details to predict churn risk")

    input_data = {}
    c1, c2 = st.columns(2)

    with c1:
        input_data["gender"] = st.selectbox("Gender", ["Male", "Female"])
        input_data["Partner"] = st.selectbox("Has Partner", ["Yes", "No"])
        input_data["Dependents"] = st.selectbox("Has Dependents", ["Yes", "No"])
        input_data["PhoneService"] = st.selectbox("Phone Service", ["Yes", "No"])
        input_data["InternetService"] = st.selectbox(
            "Internet Service", ["DSL", "Fiber optic", "No"]
        )

    with c2:
        input_data["OnlineSecurity"] = st.selectbox(
            "Online Security", ["Yes", "No", "No internet service"]
        )
        input_data["TechSupport"] = st.selectbox(
            "Tech Support", ["Yes", "No", "No internet service"]
        )
        input_data["Contract"] = st.selectbox(
            "Contract", ["Month-to-month", "One year", "Two year"]
        )
        input_data["PaperlessBilling"] = st.selectbox("Paperless Billing", ["Yes", "No"])
        input_data["PaymentMethod"] = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        )

    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0)
    total_charges = st.number_input("Total Charges ($)", value=monthly_charges * tenure)
    senior = st.checkbox("Senior Citizen")

    if st.button("Predict Churn Risk"):
        row = {**input_data}
        row["tenure"] = tenure
        row["MonthlyCharges"] = monthly_charges
        row["TotalCharges"] = total_charges
        row["SeniorCitizen"] = 1 if senior else 0

        encoded_row = []
        for col in CATEGORICAL_COLS:
            le = encoders[col]
            encoded_row.append(le.transform([row[col]])[0])
        for col in NUMERIC_COLS:
            encoded_row.append(row[col])

        X = scaler.transform([encoded_row])
        prob = model.predict_proba(X)[0][1]
        pred = model.predict(X)[0]

        st.metric("Churn Probability", f"{prob * 100:.1f}%")
        if pred == 1:
            st.error("⚠️ High risk of churn")
        else:
            st.success("✅ Low risk of churn")
