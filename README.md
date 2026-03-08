# Customer Churn Prediction

Predicting customer churn for a telecom company. Built this based on work I did at Robi Axiata — wanted to put together a cleaner version using a public dataset.

Dataset: IBM Telco Churn from Kaggle  
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Download the CSV and drop it in `data/` before running.

---

## What's in here

- `notebooks/churn_analysis.ipynb` — main notebook, start here
- `src/` — modular scripts for loading, preprocessing, training, evaluating
- `main.py` — runs the full pipeline end to end

## Models

Tried three: Logistic Regression as a baseline, Random Forest, and XGBoost. XGBoost came out best on ROC-AUC. Used stratified splits and cross-validation throughout since the dataset is imbalanced (~26% churn).

## Running it

```bash
pip install -r requirements.txt
python main.py
```

Plots and metrics get saved to `outputs/`.

## API

The model is served via a FastAPI endpoint so it can be used outside of the notebook.

**Setup:**
```bash
pip install fastapi uvicorn

# train and save the model first
python train_and_save.py

# start the API
uvicorn api.main:app --reload
```

Then open `http://localhost:8000/docs` — FastAPI generates an interactive docs page automatically where you can test the endpoint in the browser.

**Example request:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 12,
    "MonthlyCharges": 65.5,
    "TotalCharges": 780.0,
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "PhoneService": "Yes",
    "PaperlessBilling": "Yes",
    "gender": "Male",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaymentMethod": "Electronic check"
  }'
```

**Example response:**
```json
{
  "prediction": 1,
  "churn_probability": 0.823,
  "risk_level": "High"
}
```

**Docker:**
```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

## Stack

Python, Pandas, scikit-learn, XGBoost, FastAPI, Docker, Matplotlib, Seaborn
