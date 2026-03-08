import joblib
import os
from fastapi import FastAPI, HTTPException
from api.schema import CustomerFeatures
from api.predictor import preprocess_input

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts whether a telecom customer is likely to churn.",
    version="1.0"
)

# load model artifacts once when the API starts up
# doing this at module level means it only happens once,
# not on every single request
ARTIFACTS_DIR = "api/model_artifacts"

try:
    model = joblib.load(os.path.join(ARTIFACTS_DIR, "model.pkl"))
    scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler.pkl"))
    feature_names = joblib.load(os.path.join(ARTIFACTS_DIR, "feature_names.pkl"))
except FileNotFoundError:
    raise RuntimeError(
        "Model artifacts not found. Run train_and_save.py first."
    )


@app.get("/")
def home():
    return {"status": "running", "model": "XGBoost Churn Classifier"}


@app.post("/predict")
def predict(customer: CustomerFeatures):
    """
    Send customer data as JSON, get back a churn prediction.

    Returns:
    - prediction: 0 (no churn) or 1 (churn)
    - churn_probability: float between 0 and 1
    - risk_level: Low / Medium / High — easier to read in a dashboard
    """
    try:
        input_df = preprocess_input(customer.model_dump(), scaler, feature_names)

        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])

        if probability < 0.4:
            risk = "Low"
        elif probability < 0.7:
            risk = "Medium"
        else:
            risk = "High"

        return {
            "prediction": prediction,
            "churn_probability": round(probability, 4),
            "risk_level": risk
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    # useful for Docker / deployment health checks
    return {"status": "ok"}
