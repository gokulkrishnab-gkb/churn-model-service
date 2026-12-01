"""Load the registered model by alias and check it still matches the notebook."""
import json

import mlflow
import pandas as pd

from churn_service.model import FEATURES

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/churn-logreg@champion")

rows = pd.DataFrame(json.load(open("tests/sample_customers.json")))
expected = rows.pop("expected_probability")
pred = model.predict_proba(rows[FEATURES])[:, 1]

max_diff = float(abs(pred - expected).max())
print("max difference vs notebook:", max_diff)
assert max_diff < 1e-6
print("registered model matches the notebook")