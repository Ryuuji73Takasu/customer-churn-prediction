"""
train_and_save.py

Run this once to train the model and save it to disk.
The API will load these files instead of retraining every time.

Usage:
    python train_and_save.py
"""

import sys
import os
import joblib

sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import load_data
from src.preprocessing import clean_data, engineer_features, encode_features, split_and_scale
from xgboost import XGBClassifier

os.makedirs("api/model_artifacts", exist_ok=True)


def train_and_save():
    print("Loading data...")
    df = load_data("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

    print("Preprocessing...")
    df = clean_data(df)
    df = engineer_features(df)
    df = encode_features(df)
    X_train, X_test, y_train, y_test, feature_names, scaler = split_and_scale(df)

    print("Training XGBoost...")
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        scale_pos_weight=3,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Save model, scaler, and feature names
    # Feature names are important — the API needs to build the input
    # in exactly the same column order the model was trained on
    joblib.dump(model, "api/model_artifacts/model.pkl")
    joblib.dump(scaler, "api/model_artifacts/scaler.pkl")
    joblib.dump(feature_names, "api/model_artifacts/feature_names.pkl")

    print(f"\nSaved to api/model_artifacts/")
    print(f"  model.pkl        — trained XGBoost")
    print(f"  scaler.pkl       — fitted StandardScaler")
    print(f"  feature_names.pkl — {len(feature_names)} features in correct order")


if __name__ == "__main__":
    train_and_save()
