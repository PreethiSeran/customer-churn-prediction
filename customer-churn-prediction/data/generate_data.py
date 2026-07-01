"""
generate_data.py
-----------------
Generates a synthetic telecom customer dataset for churn prediction.

Why synthetic data?
Public churn datasets (like the IBM Telco Customer Churn dataset) are widely
used and easily recognized by recruiters/interviewers. Generating our own
synthetic-but-realistic dataset means the analysis, features, and insights
in this project are genuinely original work.

Run this script first to create data/churn_data.csv
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 3000  # number of customers

# --- Core demographic & account fields ---
customer_id = [f"CUST{i:05d}" for i in range(1, N + 1)]
gender = np.random.choice(["Male", "Female"], N)
senior_citizen = np.random.choice([0, 1], N, p=[0.84, 0.16])
partner = np.random.choice(["Yes", "No"], N, p=[0.48, 0.52])
dependents = np.random.choice(["Yes", "No"], N, p=[0.3, 0.7])

tenure_months = np.random.randint(0, 73, N)

phone_service = np.random.choice(["Yes", "No"], N, p=[0.9, 0.1])
internet_service = np.random.choice(["DSL", "Fiber optic", "No"], N, p=[0.35, 0.45, 0.2])
contract = np.random.choice(
    ["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.24, 0.21]
)
paperless_billing = np.random.choice(["Yes", "No"], N, p=[0.6, 0.4])
payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
    N,
)

# Monthly charges depend loosely on internet service type for realism
base_charge = np.where(
    internet_service == "Fiber optic",
    np.random.normal(85, 15, N),
    np.where(internet_service == "DSL", np.random.normal(55, 12, N), np.random.normal(25, 8, N)),
)
monthly_charges = np.clip(base_charge, 18, 120).round(2)
total_charges = (monthly_charges * tenure_months + np.random.normal(0, 20, N)).clip(min=0).round(2)

tech_support = np.random.choice(["Yes", "No", "No internet service"], N, p=[0.29, 0.49, 0.22])
online_security = np.random.choice(["Yes", "No", "No internet service"], N, p=[0.29, 0.49, 0.22])

# --- Build churn probability using realistic-ish business logic ---
# Month-to-month + short tenure + high charges + no tech support -> higher churn risk
churn_score = (
    (contract == "Month-to-month") * 0.35
    + (tenure_months < 12) * 0.25
    + (monthly_charges > 80) * 0.15
    + (tech_support == "No") * 0.10
    + (online_security == "No") * 0.05
    + (payment_method == "Electronic check") * 0.10
    + np.random.normal(0, 0.1, N)
)

churn_prob = 1 / (1 + np.exp(-(churn_score - 0.4) * 6))  # sigmoid squashing
churn = (np.random.rand(N) < churn_prob).astype(int)
churn_label = np.where(churn == 1, "Yes", "No")

df = pd.DataFrame(
    {
        "customerID": customer_id,
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure_months,
        "PhoneService": phone_service,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "TechSupport": tech_support,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Churn": churn_label,
    }
)

output_path = "data/churn_data.csv"
df.to_csv(output_path, index=False)
print(f"Generated {len(df)} rows -> {output_path}")
print(df["Churn"].value_counts(normalize=True))
