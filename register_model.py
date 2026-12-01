"""Log the churn model to MLflow and register it as a versioned model."""
import json
import platform
from importlib.metadata import version

import joblib
import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

from churn_service.model import FEATURES, MODEL_PATH, THRESHOLD

MODEL_NAME = "churn-logreg"

mlflow.set_tracking_uri("sqlite:///mlflow.db")   # the model registry needs a database backend
mlflow.set_experiment("churn-model")

pipeline = joblib.load(MODEL_PATH)
rows = pd.DataFrame(json.load(open("tests/sample_customers.json")))
rows = rows.drop(columns="expected_probability")[FEATURES]
signature = infer_signature(rows, pipeline.predict_proba(rows)[:, 1])

with mlflow.start_run(run_name="logreg-from-churn-prediction"):
    mlflow.log_params({
        "model": "LogisticRegression (L2, default C=1.0)",
        "preprocessing": "StandardScaler + OneHotEncoder",
        "decision_threshold": THRESHOLD,
        "n_features": len(FEATURES),
    })
    # Copied from the churn-prediction notebook (5-fold CV on the training set and the
    # one-time evaluation on the held-out test set). They are not recomputed here.
    mlflow.log_metrics({"cv_roc_auc": 0.846, "test_roc_auc": 0.842, "test_pr_auc": 0.634})
    mlflow.set_tags({
        "data": "IBM Telco churn (Kaggle), 7,043 customers",
        "trained_in": "github.com/gokulkrishnab-gkb/churn-prediction",
        "metrics_source": "copied from the churn-prediction notebook, not recomputed",
        "python": platform.python_version(),
        "scikit-learn": version("scikit-learn"),
        "pandas": version("pandas"),
        "numpy": version("numpy"),
    })
    mlflow.sklearn.log_model(
        pipeline, name="model", signature=signature,
        input_example=rows.head(2), registered_model_name=MODEL_NAME,
    )

client = MlflowClient()
latest = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'"))
client.set_registered_model_alias(MODEL_NAME, "champion", str(latest))
print(f"Registered {MODEL_NAME} version {latest} with alias 'champion'")