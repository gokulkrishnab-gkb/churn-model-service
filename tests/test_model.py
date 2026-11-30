import json
from pathlib import Path

import pandas as pd
import pytest

from churn_service.model import THRESHOLD, predict_proba, score_customer

SAMPLES = Path(__file__).parent / "sample_customers.json"


@pytest.fixture
def samples():
    rows = pd.DataFrame(json.load(open(SAMPLES)))
    expected = rows.pop("expected_probability")
    return rows, expected


def test_matches_notebook_predictions(samples):
    rows, expected = samples
    assert (predict_proba(rows) - expected).abs().max() < 1e-6


def test_probabilities_are_valid(samples):
    rows, _ = samples
    p = predict_proba(rows)
    assert ((p >= 0) & (p <= 1)).all()


def test_score_customer_applies_threshold(samples):
    rows, _ = samples
    high = score_customer(rows.iloc[1].to_dict())   # probability about 0.68
    low = score_customer(rows.iloc[0].to_dict())    # probability about 0.05
    assert high["above_threshold"] is True
    assert low["above_threshold"] is False
    assert high["threshold"] == THRESHOLD