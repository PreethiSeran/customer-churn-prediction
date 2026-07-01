"""
preprocess.py
-------------
Loads the raw churn dataset and prepares it for modeling:
- Handles missing/invalid values
- Encodes categorical variables
- Scales numeric features
- Splits into train/test sets
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


CATEGORICAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]


def load_data(path="data/churn_data.csv"):
    df = pd.read_csv(path)
    return df


def clean_data(df):
    df = df.copy()
    # TotalCharges can occasionally be blank for very new customers; fill with 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df = df.drop_duplicates(subset="customerID")
    return df


def encode_features(df):
    df = df.copy()
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    target_le = LabelEncoder()
    df["Churn"] = target_le.fit_transform(df["Churn"])  # No=0, Yes=1
    encoders["Churn"] = target_le

    return df, encoders


def get_train_test_split(df, test_size=0.2, random_state=42):
    feature_cols = CATEGORICAL_COLS + NUMERIC_COLS
    X = df[feature_cols]
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_cols


def run_pipeline(path="data/churn_data.csv"):
    df = load_data(path)
    df = clean_data(df)
    df_encoded, encoders = encode_features(df)
    X_train, X_test, y_train, y_test, scaler, feature_cols = get_train_test_split(df_encoded)
    return {
        "raw_df": df,
        "encoded_df": df_encoded,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "encoders": encoders,
        "feature_cols": feature_cols,
    }


if __name__ == "__main__":
    result = run_pipeline()
    print("Train shape:", result["X_train"].shape)
    print("Test shape:", result["X_test"].shape)
