"""
Unit + integration tests for the Sentiment API.
Run with: pytest tests/ -v
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

# Patch DB and model before importing app to avoid loading heavy weights
@pytest.fixture(autouse=True)
def mock_db(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test.db")
    monkeypatch.setenv("DB_PATH", db_path)


@pytest.fixture
def client():
    # Patch load_model so tests don't need a real GPU / internet
    mock_pipeline = MagicMock()
    mock_pipeline.return_value = [{"label": "POSITIVE", "score": 0.9987}]

    with patch("app.model.load_model", return_value=mock_pipeline):
        with patch("app.model.pipeline", return_value=mock_pipeline):
            from app.main import app
            from app.database import init_db
            init_db()
            yield TestClient(app)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert isinstance(data["total_predictions"], int)
    assert isinstance(data["uptime_seconds"], float)


# ---------------------------------------------------------------------------
# /predict
# ---------------------------------------------------------------------------

def test_predict_positive(client):
    r = client.post("/predict", json={"text": "I absolutely love this!"})
    assert r.status_code == 200
    data = r.json()
    assert data["label"] in ("POSITIVE", "NEGATIVE")
    assert 0.0 <= data["score"] <= 1.0
    assert data["latency_ms"] >= 0
    assert data["prediction_id"] >= 1


def test_predict_empty_text(client):
    r = client.post("/predict", json={"text": ""})
    assert r.status_code == 422   # Pydantic min_length validation


def test_predict_too_long(client):
    r = client.post("/predict", json={"text": "a" * 5001})
    assert r.status_code == 422


def test_predict_missing_text(client):
    r = client.post("/predict", json={})
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# /predict/batch
# ---------------------------------------------------------------------------

def test_batch_predict(client):
    texts = ["Great!", "Terrible!", "Okay I guess"]
    r = client.post("/predict/batch", json={"texts": texts})
    assert r.status_code == 200
    data = r.json()
    assert len(data["results"]) == 3
    assert data["total_latency_ms"] >= 0


def test_batch_exceeds_limit(client):
    texts = ["text"] * 33
    r = client.post("/predict/batch", json={"texts": texts})
    assert r.status_code == 400


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def test_metrics(client):
    # Make a prediction first
    client.post("/predict", json={"text": "Great product!"})
    r = client.get("/metrics")
    assert r.status_code == 200
    data = r.json()
    assert data["total_predictions"] >= 1
    assert 0.0 <= data["positive_ratio"] <= 1.0
    assert 0.0 <= data["negative_ratio"] <= 1.0
    assert abs(data["positive_ratio"] + data["negative_ratio"] - 1.0) < 0.01


def test_metrics_history(client):
    r = client.get("/metrics/history", params={"hours": 24})
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_metrics_histogram(client):
    client.post("/predict", json={"text": "I love it!"})
    r = client.get("/metrics/histogram", params={"bins": 10})
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data, list)
    if data:
        assert "bin_start" in data[0]
        assert "count" in data[0]


# ---------------------------------------------------------------------------
# Predictions log
# ---------------------------------------------------------------------------

def test_predictions_log(client):
    client.post("/predict", json={"text": "Testing the log endpoint"})
    r = client.get("/predictions")
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data, list)
    assert len(data) >= 1
    assert "label" in data[0]


def test_predictions_pagination(client):
    for i in range(5):
        client.post("/predict", json={"text": f"Test text {i}"})
    r = client.get("/predictions", params={"limit": 3, "offset": 0})
    assert r.status_code == 200
    assert len(r.json()) <= 3
