import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from xgboost import XGBClassifier


def get_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            scale_pos_weight=3,  # dataset is imbalanced ~26% churn
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        ),
    }


def cross_validate_models(models, X_train, y_train, cv_folds=5):
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    scoring = ["accuracy", "f1", "roc_auc", "precision", "recall"]
    results = {}

    print(f"\nCross-validation ({cv_folds}-fold)")
    for name, model in models.items():
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        results[name] = {
            metric: (np.mean(scores[f"test_{metric}"]), np.std(scores[f"test_{metric}"]))
            for metric in scoring
        }
        roc = results[name]["roc_auc"]
        f1 = results[name]["f1"]
        print(f"  {name:<25} ROC-AUC: {roc[0]:.4f} ± {roc[1]:.4f}  F1: {f1[0]:.4f} ± {f1[1]:.4f}")

    return results


def train_all_models(models, X_train, y_train):
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
    return fitted
