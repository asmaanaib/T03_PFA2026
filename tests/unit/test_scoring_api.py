import json

import pytest
from fastapi.testclient import TestClient

from src.api import scoring
from src.api.main import app

client = TestClient(app)


@pytest.fixture
def ready_api(monkeypatch, tmp_path):
    """API avec un modele et un Online Store factices ; seul le client 1 existe."""
    log = tmp_path / "predictions.jsonl"
    monkeypatch.setattr(scoring, "PREDICTIONS_LOG", log)
    monkeypatch.setattr(scoring, "load_champion", lambda: scoring.Champion(object(), "3", 0.55))
    monkeypatch.setattr(scoring, "fetch_features", lambda i: {"f": 1.0, "g": None} if i == 1 else None)
    monkeypatch.setattr(scoring, "score", lambda model, features: 0.6)
    return log


def test_predict_returns_model_score_and_logs_it(ready_api):
    body = client.post("/predict", json={"client_id": 1}).json()
    assert body["default_probability"] == 0.6
    assert body["default_prediction"] == 1
    assert body["model_version"] == "3"
    assert body["threshold"] == 0.55  # seuil du modele par defaut
    logged = json.loads(ready_api.read_text(encoding="utf-8"))
    assert logged["request_id"] == body["request_id"]
    assert logged["features"] == {"f": 1.0, "g": None}


def test_threshold_changes_the_decision(ready_api):
    body = client.post("/predict", json={"client_id": 1, "threshold": 0.7}).json()
    assert body["default_prediction"] == 0


def test_unknown_client_returns_404(ready_api):
    assert client.post("/predict", json={"client_id": 2}).status_code == 404
    assert not ready_api.exists()


def test_negative_client_is_rejected(ready_api):
    assert client.post("/predict", json={"client_id": -5}).status_code == 422


def test_missing_model_returns_503(monkeypatch):
    def unavailable():
        raise scoring.ServiceUnavailable("pas de champion")

    monkeypatch.setattr(scoring, "load_champion", unavailable)
    assert client.post("/predict", json={"client_id": 1}).status_code == 503
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model"]["ready"] is False
