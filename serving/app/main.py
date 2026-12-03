"""API de scoring (Lot 3).

Étape 0 : mode "mock". L'API respecte déjà le contrat final (contracts/api.py),
mais renvoie une probabilité simulée. Les Lots 1 et 2 peuvent donc s'y brancher
avant que Feast et MLflow ne soient prêts.
"""

import hashlib
import socket
import uuid
from datetime import UTC, datetime

from fastapi import Depends, FastAPI, Header, HTTPException, status

from contracts.api import HealthResponse, PredictionRequest, PredictionResponse, ReadyResponse
from serving.app.config import settings

app = FastAPI(
    title="Plateforme MLOps T03 — API de scoring",
    version="0.1.0",
    description="Prédiction du risque de défaut de paiement. Étape 0 : mode mock.",
)


def check_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Refuse la requête si une clé API est configurée et qu'elle ne correspond pas."""
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Clé API invalide")


def tcp_reachable(host: str, port: int, timeout: float = 0.5) -> bool:
    """Teste si un service répond sur le réseau Docker (sans dépendance externe)."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def mock_probability(client_id: str) -> float:
    """Probabilité déterministe : le même client_id donne toujours le même score."""
    digest = hashlib.sha256(client_id.encode()).hexdigest()
    return round(int(digest[:8], 16) / 0xFFFFFFFF, 4)


@app.get("/health", response_model=HealthResponse, tags=["monitoring"])
def health() -> HealthResponse:
    """Liveness : le processus répond."""
    return HealthResponse()


@app.get("/ready", response_model=ReadyResponse, tags=["monitoring"])
def ready() -> ReadyResponse:
    """Readiness : l'API peut-elle servir des prédictions ?"""
    checks = {
        "redis": tcp_reachable(settings.redis_host, settings.redis_port),
        "mlflow": tcp_reachable(settings.mlflow_host, settings.mlflow_port),
    }
    if settings.serving_mode == "mock":
        # En mock, l'API n'a besoin de rien : les checks sont informatifs.
        return ReadyResponse(ready=True, mode="mock", model_version="mock", checks=checks)
    return ReadyResponse(ready=all(checks.values()), mode="live", checks=checks)


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["scoring"],
    dependencies=[Depends(check_api_key)],
)
def predict(request: PredictionRequest) -> PredictionResponse:
    """Retourne la probabilité de défaut d'un client."""
    if settings.serving_mode != "mock":
        raise HTTPException(status_code=503, detail="Mode live pas encore implémenté (étape 5)")

    probability = mock_probability(request.client_id)
    return PredictionResponse(
        request_id=str(uuid.uuid4()),
        client_id=request.client_id,
        churn_probability=probability,
        prediction=int(probability >= settings.decision_threshold),
        threshold_used=settings.decision_threshold,
        model_name=settings.model_name,
        model_version="mock",
        feature_timestamp=datetime.now(UTC),
    )
