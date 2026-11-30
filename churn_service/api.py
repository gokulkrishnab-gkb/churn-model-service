"""REST API for the churn model."""
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from churn_service.model import THRESHOLD, load_model, score_customer

YesNo = Literal["Yes", "No"]
ServiceOption = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120, description="Months as a customer")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: ServiceOption
    OnlineBackup: ServiceOption
    DeviceProtection: ServiceOption
    TechSupport: ServiceOption
    StreamingTV: ServiceOption
    StreamingMovies: ServiceOption
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
                "tenure": 8, "PhoneService": "Yes", "MultipleLines": "No",
                "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
                "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
                "StreamingMovies": "No", "Contract": "Month-to-month",
                "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
                "MonthlyCharges": 75.5, "TotalCharges": 604.0,
            }]
        }
    }


class Prediction(BaseModel):
    churn_probability: float
    above_threshold: bool
    threshold: float


app = FastAPI(title="Churn Model Service", version="0.1.0")


@app.get("/health")
def health():
    load_model()  # fails here, not on the first user request, if the model is broken
    return {"status": "ok", "threshold": THRESHOLD}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    return score_customer(customer.model_dump())