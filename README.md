# Churn Model Service

**Live app:** [app-url](https://churn-model-service-bxxhuzz5dce8pnz7r6eneh.streamlit.app/)  *(free hosting: if the app has been idle it may take a moment to wake up)*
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

## API
Run locally: `uvicorn churn_service.api:app --reload`, then open http://127.0.0.1:8000/docs.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Confirms the service is up and the model loads |
| `POST /predict` | Takes a customer's 19 fields and returns the churn probability and whether it is above the 0.28 threshold |

Inputs are validated: unknown category values or negative numbers are rejected with a 422 error before they reach the model. A customer from the held-out test set returns 0.6843, matching the notebook.

## Tests
Run `python -m pytest`. The 10 tests check that:
- predictions match the notebook's on 5 held-out customers (within 1e-6)
- the 0.28 threshold decision is applied correctly
- the API health endpoint works and `/predict` reproduces the notebook's probability
- invalid input (unknown category, negative numbers, missing fields) is rejected with a 422 error

## Web app
Run locally: `python -m streamlit run app.py`. Enter a customer's account details and services and get the predicted churn probability and whether the customer is above the 0.28 retention-offer threshold. The app calls the same scoring module as the API, so both give identical results.

![App screenshot](docs/app.png)

## Docker

docker build -t churn-service .
docker run --rm -p 8501:8501 churn-service

Then open http://localhost:8501. The image pins Python 3.12 and the package versions in `requirements.txt`, so the model loads the same way on any machine. The same image runs the API:

