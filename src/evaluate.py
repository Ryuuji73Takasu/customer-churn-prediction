import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def print_metrics(model, X_test, y_test, model_name="Model"):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)

    print(f"\n{model_name}")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
    print(f"ROC-AUC: {auc:.4f}")

    return {"y_pred": y_pred, "y_prob": y_prob, "auc": auc}


def plot_confusion_matrix(model, X_test, y_test, model_name="Model"):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, f"confusion_matrix_{model_name.replace(' ', '_')}.png")
    plt.savefig(path, dpi=150)
    plt.close()


def plot_roc_curves(fitted_models, X_test, y_test):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#2196F3", "#4CAF50", "#FF5722"]

    for (name, model), color in zip(fitted_models.items(), colors):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=color, lw=2)

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend(loc="lower right")
    sns.despine()
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, "roc_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()


def plot_feature_importance(model, feature_names, model_name="Model", top_n=15):
    if not hasattr(model, "feature_importances_"):
        return

    importances = pd.Series(model.feature_importances_, index=feature_names)
    top = importances.nlargest(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(8, 6))
    top.plot(kind="barh", ax=ax, color="#2196F3", edgecolor="white")
    ax.set_title(f"Top {top_n} Features — {model_name}")
    ax.set_xlabel("Importance Score")
    sns.despine()
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, f"feature_importance_{model_name.replace(' ', '_')}.png")
    plt.savefig(path, dpi=150)
    plt.close()


def plot_churn_distribution(df_raw):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    churn_counts = df_raw["Churn"].value_counts()
    axes[0].pie(churn_counts, labels=["No Churn", "Churn"],
                autopct="%1.1f%%", colors=["#4CAF50", "#F44336"], startangle=90)
    axes[0].set_title("Overall Churn Rate")

    contract_churn = df_raw.groupby("Contract")["Churn"].apply(
        lambda x: (x == "Yes").mean()
    ).reset_index()
    contract_churn.columns = ["Contract", "ChurnRate"]
    sns.barplot(data=contract_churn, x="Contract", y="ChurnRate", ax=axes[1], palette="Reds_d")
    axes[1].set_title("Churn by Contract Type")
    axes[1].set_ylabel("Churn Rate")
    axes[1].set_ylim(0, 1)

    df_raw[df_raw["Churn"] == "No"]["MonthlyCharges"].plot(
        kind="hist", bins=30, alpha=0.6, label="No Churn", color="#4CAF50", ax=axes[2])
    df_raw[df_raw["Churn"] == "Yes"]["MonthlyCharges"].plot(
        kind="hist", bins=30, alpha=0.6, label="Churn", color="#F44336", ax=axes[2])
    axes[2].set_title("Monthly Charges")
    axes[2].set_xlabel("Monthly Charges ($)")
    axes[2].legend()

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "churn_eda.png")
    plt.savefig(path, dpi=150)
    plt.close()


def evaluate_all(fitted_models, X_test, y_test, feature_names):
    plot_roc_curves(fitted_models, X_test, y_test)
    for name, model in fitted_models.items():
        print_metrics(model, X_test, y_test, model_name=name)
        plot_confusion_matrix(model, X_test, y_test, model_name=name)
        plot_feature_importance(model, feature_names, model_name=name)
