# Churn Model Service

*Work in progress.*

A customer-churn model (logistic regression, trained in [churn-prediction](https://github.com/gokulkrishnab-gkb/churn-prediction)) served as a REST API and web app, with tests, Docker and MLflow tracking.

## Goal
Let the retention team enter a customer's details and get the churn probability and whether the customer is above the cost-based threshold (0.28).

## Project structure
- `churn_service/model.py`: loads the saved model once and scores customers (probability and whether it is above the 0.28 threshold)
- `models/churn_model.joblib`: the trained logistic regression pipeline from the churn-prediction project
- `check_model.py`: checks that predictions match the notebook's on 5 real customers
- `requirements.txt`: pinned package versions (a saved model only loads reliably with the versions that created it)

## Model parity check
Predictions from the saved model in this project match the notebook's on 5 held-out customers to within 1e-6 (the remaining difference is JSON rounding), so the service reproduces the research result.