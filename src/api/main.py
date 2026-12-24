"""API de scoring (RF-05) : /health, /ready, /predict et console HTML."""

import os
import secrets
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse

from contracts.schemas import PredictRequest, PredictResponse
from src.api import scoring
from src.config import CHAMPION_ALIAS, REGISTERED_MODEL_NAME

CONSOLE_PATH = Path(__file__).parent / "static" / "console.html"

app = FastAPI(
    title="MLOps T03 - API de Scoring Credit",
    description="API REST de prediction de defaut de paiement (RF-05).",
    version="1.1.0",
)


def check_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Exige X-API-Key seulement si la variable API_KEY est definie."""
    expected = os.getenv("API_KEY", "")
    if expected and not secrets.compare_digest((x_api_key or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Cle API invalide")


@app.get("/health", tags=["Monitoring"])
def health() -> dict[str, str]:
    """Le processus repond."""
    return {"status": "ok", "service": "mlops-t03-api"}


@app.get("/ready", tags=["Monitoring"])
def ready() -> dict[str, Any]:
    """L'API peut predire : champion charge et Online Store lisible (sinon 503)."""
    try:
        champion = scoring.load_champion()
        scoring.fetch_features(0)
    except scoring.ServiceUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"ready": True, "model_version": champion.version, "threshold": champion.threshold}


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Prediction"],
    dependencies=[Depends(check_api_key)],
)
def predict(payload: PredictRequest) -> PredictResponse:
    try:
        champion = scoring.load_champion()
        features = scoring.fetch_features(payload.client_id)
    except scoring.ServiceUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if features is None:
        raise HTTPException(status_code=404, detail=f"Client {payload.client_id} absent de l'Online Store")

    probability = scoring.score(champion.model, features)
    threshold = champion.threshold if payload.threshold is None else payload.threshold
    response = PredictResponse(
        request_id=str(uuid.uuid4()),
        client_id=payload.client_id,
        default_probability=probability,
        default_prediction=int(probability >= threshold),
        threshold=threshold,
        model_name=REGISTERED_MODEL_NAME,
        model_version=champion.version,
        model_alias=CHAMPION_ALIAS,
        timestamp=datetime.now(UTC),
    )
    scoring.log_prediction({**response.model_dump(mode="json"), "features": features})
    return response


@app.get("/", include_in_schema=False)
def console() -> FileResponse:
    return FileResponse(CONSOLE_PATH)
