import json

import pandas as pd

from churn_service.model import predict_proba, score_customer

rows = pd.DataFrame(json.load(open("tests/sample_customers.json")))
expected = rows.pop("expected_probability")

pred = predict_proba(rows)
max_diff = (pred - expected).abs().max()
print("max difference:", max_diff)
assert max_diff < 1e-6, "predictions differ from the notebook"
print("parity check passed")

print(score_customer(rows.iloc[1].to_dict()))