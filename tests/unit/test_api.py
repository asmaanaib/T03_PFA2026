"""Tests du contrat de l'API de scoring (mode mock)."""

from fastapi.testclient import TestClient

from serving.app import main
from serving.app.config import Settings
from serving.app.main import app

client = TestClient(app)


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_in_mock_mode():
    body = client.get("/ready").json()
    assert body["ready"] is True
    assert body["mode"] == "mock"
    assert set(body["checks"]) == {"redis", "mlflow"}


def test_predict_respects_contract():
    response = client.post("/predict", json={"client_id": "C-00042"})
    assert response.status_code == 200
    body = response.json()
    assert body["client_id"] == "C-00042"
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["prediction"] == int(body["churn_probability"] >= body["threshold_used"])
    assert body["model_alias"] == "champion"


def test_predict_is_deterministic():
    first = client.post("/predict", json={"client_id": "C-1"}).json()
    second = client.post("/predict", json={"client_id": "C-1"}).json()
    assert first["churn_probability"] == second["churn_probability"]
    assert first["request_id"] != second["request_id"]


def test_predict_rejects_empty_client_id():
    response = client.post("/predict", json={"client_id": ""})
    assert response.status_code == 422


def test_predict_requires_api_key_when_configured(monkeypatch):
    monkeypatch.setattr(main, "settings", Settings(api_key="secret"))
    assert client.post("/predict", json={"client_id": "C-1"}).status_code == 401
    ok = client.post("/predict", json={"client_id": "C-1"}, headers={"X-API-Key": "secret"})
    assert ok.status_code == 200
