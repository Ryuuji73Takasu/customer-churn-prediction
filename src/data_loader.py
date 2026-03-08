import os
import pandas as pd


EXPECTED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"
]


def load_data(filepath="data/WA_Fn-UseC_-Telco-Customer-Churn.csv"):
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'.\n"
            "Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
        )

    df = pd.read_csv(filepath)
    print(f"Loaded {df.shape[0]:,} rows, {df.shape[1]} columns")

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    return df


def basic_info(df):
    print(f"Shape: {df.shape}")
    print(f"Churn rate: {df['Churn'].value_counts(normalize=True).get('Yes', 0):.1%}")
    nulls = df.isnull().sum()
    if nulls.any():
        print(f"Nulls:\n{nulls[nulls > 0]}")
