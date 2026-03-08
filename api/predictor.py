import pandas as pd
import numpy as np

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend"]

BINARY_COLS = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]

MULTI_CAT_COLS = [
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaymentMethod"
]


def preprocess_input(data: dict, scaler, feature_names: list) -> pd.DataFrame:
    """
    Takes a single customer dict (from the API request) and transforms it
    into the exact same format the model was trained on.

    The key challenge: one-hot encoding during training produced 30+ columns.
    A single incoming row won't naturally have all of them.
    So after encoding we align the row to the saved feature_names list —
    adding any missing columns as 0 and dropping any unexpected ones.
    """
    df = pd.DataFrame([data])

    # feature engineering — same as training
    df["AvgMonthlySpend"] = df["TotalCharges"] / (df["tenure"] + 1)

    service_cols = [
        "PhoneService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    df["NumServices"] = df[service_cols].apply(
        lambda row: sum(1 for v in row if v == "Yes"), axis=1
    )

    df["TenureBucket"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=["0-1yr", "1-2yr", "2-4yr", "4+yr"],
        include_lowest=True
    )

    # encode binary columns
    binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = df[col].map(binary_map)

    # one-hot encode — same columns as training
    multi_cols_present = [c for c in MULTI_CAT_COLS if c in df.columns]
    df = pd.get_dummies(df, columns=multi_cols_present, drop_first=True)

    if "TenureBucket" in df.columns:
        df = pd.get_dummies(df, columns=["TenureBucket"], drop_first=True)

    # align to training columns
    # any column the model expects but isn't in this row → add it as 0
    # any column in this row that wasn't in training → drop it
    df = df.reindex(columns=feature_names, fill_value=0)

    # scale numeric columns using the saved scaler (not a new one)
    numeric_present = [c for c in NUMERIC_COLS if c in df.columns]
    df[numeric_present] = scaler.transform(df[numeric_present])

    return df
