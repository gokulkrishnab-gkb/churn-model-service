"""Load the churn model and score customers."""
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "churn_model.joblib"
THRESHOLD = 0.28  # cost-based threshold chosen in the churn-prediction project

# The 19 input columns the model was trained on
FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
]

_model = None


def load_model():
    """Load the model once and reuse it on later calls."""
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_proba(customers: pd.DataFrame) -> pd.Series:
    """Churn probability for each customer (one row per customer)."""
    probs = load_model().predict_proba(customers[FEATURES])[:, 1]
    return pd.Series(probs, index=customers.index)


def score_customer(customer: dict) -> dict:
    """Score one customer given as a dictionary of the 19 features."""
    prob = float(predict_proba(pd.DataFrame([customer])).iloc[0])
    return {
        "churn_probability": round(prob, 4),
        "above_threshold": prob >= THRESHOLD,
        "threshold": THRESHOLD,
    }