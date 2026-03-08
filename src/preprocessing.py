import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


BINARY_COLS = [
    "gender", "Partner", "Dependents", "PhoneService",
    "PaperlessBilling", "Churn"
]

MULTI_CAT_COLS = [
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaymentMethod"
]

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def clean_data(df):
    df = df.copy()

    # TotalCharges is a string column — new customers (tenure=0) have whitespace
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(0.0, inplace=True)

    df.drop(columns=["customerID"], inplace=True)
    return df


def engineer_features(df):
    df = df.copy()

    df["AvgMonthlySpend"] = df["TotalCharges"] / (df["tenure"] + 1)

    service_cols = [
        "PhoneService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    df["NumServices"] = df[service_cols].apply(
        lambda row: sum(1 for v in row if v in ["Yes", 1, "1"]), axis=1
    )

    df["TenureBucket"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=["0-1yr", "1-2yr", "2-4yr", "4+yr"],
        include_lowest=True
    )

    return df


def encode_features(df):
    df = df.copy()
    le = LabelEncoder()

    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))

    multi_cols_present = [c for c in MULTI_CAT_COLS if c in df.columns]
    df = pd.get_dummies(df, columns=multi_cols_present, drop_first=True)

    if "TenureBucket" in df.columns:
        df = pd.get_dummies(df, columns=["TenureBucket"], drop_first=True)

    return df


def split_and_scale(df, target="Churn", test_size=0.2, random_state=42):
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    numeric_present = [c for c in NUMERIC_COLS + ["AvgMonthlySpend"] if c in X.columns]
    scaler = StandardScaler()
    X_train[numeric_present] = scaler.fit_transform(X_train[numeric_present])
    X_test[numeric_present] = scaler.transform(X_test[numeric_present])

    print(f"Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")
    return X_train, X_test, y_train, y_test, list(X.columns), scaler


def run_preprocessing(df):
    df = clean_data(df)
    df = engineer_features(df)
    df = encode_features(df)
    return split_and_scale(df)
