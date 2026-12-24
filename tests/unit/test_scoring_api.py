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
    assert client.get("/ready").status_code == 503
    assert client.get("/health").status_code == 200


def test_api_key_is_required_when_configured(ready_api, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    assert client.post("/predict", json={"client_id": 1}).status_code == 401
    headers = {"X-API-Key": "secret"}
    assert client.post("/predict", json={"client_id": 1}, headers=headers).status_code == 200


def test_new_champion_is_reloaded_and_outage_keeps_the_old_one(monkeypatch):
    champions = [scoring.Champion(None, "1", 0.5), scoring.Champion(None, "2", 0.5)]
    monkeypatch.setattr(scoring, "_champion", None)
    monkeypatch.setattr(scoring, "CHAMPION_CHECK_SECONDS", 0)
    monkeypatch.setattr(scoring, "_fetch_champion", lambda current: champions.pop(0))
    assert scoring.load_champion().version == "1"
    assert scoring.load_champion().version == "2"

    def outage(current):
        raise scoring.ServiceUnavailable("MLflow arrete")

    monkeypatch.setattr(scoring, "_fetch_champion", outage)
    assert scoring.load_champion().version == "2"


def test_console_page_is_served():
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert 'id="form"' in response.text
