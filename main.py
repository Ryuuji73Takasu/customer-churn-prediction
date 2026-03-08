"""
main.py — runs the full pipeline

Usage: python main.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import load_data, basic_info
from src.preprocessing import run_preprocessing, clean_data, engineer_features
from src.model import get_models, cross_validate_models, train_all_models
from src.evaluate import evaluate_all, plot_churn_distribution


def main():
    print("Customer Churn Prediction\n")

    df_raw = load_data("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    basic_info(df_raw)

    plot_churn_distribution(df_raw)

    X_train, X_test, y_train, y_test, feature_names, _ = run_preprocessing(df_raw)

    models = get_models()
    cross_validate_models(models, X_train, y_train, cv_folds=5)

    fitted_models = train_all_models(get_models(), X_train, y_train)

    evaluate_all(fitted_models, X_test, y_test, feature_names)

    print("\nDone. Plots saved to outputs/")


if __name__ == "__main__":
    main()

