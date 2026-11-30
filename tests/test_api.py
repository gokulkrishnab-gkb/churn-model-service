import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from churn_service.api import app

client = TestClient(app)
SAMPLES = Path(__file__).parent / "sample_customers.json"


@pytest.fixture
def customer():
    row = json.load(open(SAMPLES))[1]
    expected = row.pop("expected_probability")
    return row, expected


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_matches_notebook(customer):
    row, expected = customer
    r = client.post("/predict", json=row)
    assert r.status_code == 200
    body = r.json()
    assert body["churn_probability"] == pytest.approx(expected, abs=1e-4)
    assert body["above_threshold"] is True


@pytest.mark.parametrize("field,bad_value", [
    ("Contract", "Monthly"),
    ("tenure", -5),
    ("MonthlyCharges", -1),
    ("gender", "Unknown"),
])
def test_invalid_input_rejected(customer, field, bad_value):
    row, _ = customer
    row[field] = bad_value
    assert client.post("/predict", json=row).status_code == 422


def test_missing_field_rejected(customer):
    row, _ = customer
    del row["tenure"]
    assert client.post("/predict", json=row).status_code == 422