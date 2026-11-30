import json

import joblib
import pandas as pd

model = joblib.load("models/churn_model.joblib")
rows = pd.DataFrame(json.load(open("tests/sample_customers.json")))
expected = rows.pop("expected_probability")

pred = model.predict_proba(rows)[:, 1]
print("new:     ", pred.round(4))
print("notebook:", expected.round(4).to_numpy())
print("max difference:", abs(pred - expected).max())