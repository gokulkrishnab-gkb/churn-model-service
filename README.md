# Churn Model Service

**Live app:** https://churn-model-service-bxxhuzz5dce8pnz7r6eneh.streamlit.app/  *(free hosting: if the app has been idle it may take a moment to wake up)*

A customer-churn model (logistic regression, trained in [churn-prediction](https://github.com/gokulkrishnab-gkb/churn-prediction)) served as a validated REST API and a Streamlit web app, with tests, Docker and MLflow model tracking. Enter a customer's details and get the churn probability and whether the customer is above the cost-based retention-offer threshold (0.28).

![App screenshot](docs/app.png)

## Architecture
```mermaid
flowchart LR
    NB[churn-prediction notebook] -->|saves| M[models/churn_model.joblib]
    M --> S[churn_service/model.py<br/>load once, score, 0.28 threshold]
    S --> A[FastAPI REST API<br/>/health, /predict]
    S --> W[Streamlit app<br/>live on Community Cloud]
    M -.->|registered, alias champion| ML[(MLflow registry)]
    T[pytest: 10 tests] -.-> S
    T -.-> A
    D[Docker image] -.->|packages| A
    D -.->|packages| W
```
Both the API and the app call the same scoring function, so they always give identical results.

## Project structure
| File | What it does |
|---|---|
| `churn_service/model.py` | Loads the saved model once and scores customers (probability and above/below the 0.28 threshold) |
| `churn_service/api.py` | FastAPI app with `GET /health` and `POST /predict`, with Pydantic input validation |
| `app.py` | Streamlit web app |
| `models/churn_model.joblib` | The trained logistic regression pipeline from the churn-prediction project |
| `tests/` | 10 pytest tests and 5 held-out sample customers with the notebook's predictions |
| `register_model.py`, `verify_registry.py` | Log the model to MLflow and check it loads by alias |
| `Dockerfile` | Container image for the app and the API |
| `requirements.txt` | Pinned package versions (a saved model loads reliably only with the versions that created it) |
| `requirements-dev.txt` | MLflow, kept out of the runtime image |

## Parity check
Predictions from the saved model in this project match the notebook's on 5 held-out customers to within 1e-6 (the remaining difference is JSON rounding), so the service reproduces the research result. The live app gives 68.4% for the second sample customer, the same as the notebook.

## API
Run locally: `uvicorn churn_service.api:app --reload`, then open http://127.0.0.1:8000/docs.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Confirms the service is up and the model loads |
| `POST /predict` | Takes a customer's 19 fields and returns the churn probability and whether it is above the 0.28 threshold |

Inputs are validated: unknown category values, negative numbers and missing fields are rejected with a 422 error before they reach the model.

## Web app
Run locally: `python -m streamlit run app.py`.

## Tests
Run `python -m pytest`. The 10 tests check that:
- predictions match the notebook's on 5 held-out customers (within 1e-6)
- the 0.28 threshold decision is applied correctly
- the API health endpoint works and `/predict` reproduces the notebook's probability
- invalid input (unknown category, negative numbers, missing fields) is rejected with a 422 error

## Docker
```
docker build -t churn-service .
docker run --rm -p 8501:8501 churn-service
```
Then open http://localhost:8501. The image pins Python 3.12 and the package versions in `requirements.txt`. The same image runs the API:
```
docker run --rm -p 8000:8000 churn-service python -m uvicorn churn_service.api:app --host 0.0.0.0 --port 8000
```

## Model tracking and registry (MLflow)
`register_model.py` logs the model to MLflow with its parameters, metrics and package versions, registers it as `churn-logreg` and gives the version the alias `champion`. `verify_registry.py` loads the model by that alias and checks it still matches the notebook. The model is trained in the [churn-prediction](https://github.com/gokulkrishnab-gkb/churn-prediction) project, so the logged metrics (cross-validated ROC-AUC 0.846, held-out test ROC-AUC 0.842 and PR-AUC 0.634) are copied from that notebook, not recomputed here. Replacing the model later means registering a new version and moving the alias, with no change to the application code.

View the records locally: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

![MLflow run](docs/mlflow.png)

## Deployment
The Streamlit app is deployed on Streamlit Community Cloud directly from this repository (Python 3.12, pinned versions from `requirements.txt`). The API and the Docker image run locally and are not publicly hosted.

## Limitations
- The model is a prediction tool, not a decision: the 0.28 threshold rests on illustrative cost assumptions from the churn-prediction project (12 months of retained revenue, 30% offer success, $60 per offer), not measured values.
- There is no monitoring of live inputs or data drift, and no authentication on the API.
- The free hosting puts idle apps to sleep, so the first visit after a quiet period is slow.
- The model is trained once in a separate project. This repository tracks and serves it and does not retrain it.