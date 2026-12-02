
import json
import logging

from fastapi.testclient import TestClient
import joblib
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from app.main import PredictionJsonFormatter, create_app


EXAMPLE = {
    "patients_ahead": 12,
    "doctors_on_duty": 4,
    "arrival_hour": 11,
    "avg_consult_min": 8.0,
    "lab_tests_pending": 15,
    "distance_km": 3.1,
    "department": "General",
    "wing": "Annexe",
}


@pytest.fixture
def client(tmp_path):
    model = DummyRegressor(strategy="constant", constant=42)
    model.fit(pd.DataFrame([EXAMPLE]), [42])
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    with TestClient(create_app(path)) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_at_client_boundaries(client):
    response = client.post("/predict", json={**EXAMPLE, "lab_tests_pending": 70, "avg_consult_min": 2})
    assert response.status_code == 200
    assert response.json() == {"prediction": 42.0}


@pytest.mark.parametrize("changes", [
    {"lab_tests_pending": 71},
    {"avg_consult_min": 1.9},
    {"record_id": "extra-field"},
])
def test_rejects_invalid_request(client, monkeypatch, changes):
    def unexpected_predict(*args):
        pytest.fail("Invalid requests must never reach the prediction model")

    monkeypatch.setattr("app.main.predict_minutes", unexpected_predict)
    assert client.post("/predict", json={**EXAMPLE, **changes}).status_code == 422


def test_rejects_missing_required_field(client):
    request = {field: value for field, value in EXAMPLE.items() if field != "wing"}
    assert client.post("/predict", json=request).status_code == 422


def test_prediction_formatter_emits_structured_fields():
    record = logging.LogRecord("mp007.predictions", logging.INFO, __file__, 1, "prediction", (), None)
    record.prediction = 42.0
    record.latency_ms = 1.5
    event = json.loads(PredictionJsonFormatter().format(record))
    assert event["event"] == "prediction"
    assert event["prediction"] == 42.0
    assert event["latency_ms"] == 1.5
    assert "department" not in event

def test_dashboard_serves_form_and_illustration(client):
    page = client.get("/")
    assert page.status_code == 200
    assert 'id="prediction-form"' in page.text
    assert 'href="/docs"' in page.text
    artwork = client.get("/static/lucknow-opd.webp")
    assert artwork.status_code == 200
    assert artwork.headers["content-type"] == "image/webp"
    assert client.get("/static/dashboard.js").status_code == 200
