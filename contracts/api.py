"""Contrat de l'API de scoring (Lot 3), partagé avec tous les lots.

Toute modification de ce fichier passe par une Pull Request relue par les lots concernés.
"""

from datetime import datetime

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    client_id: str = Field(..., min_length=1, description="Identifiant client dans l'Online Store Feast")


class PredictionResponse(BaseModel):
    request_id: str = Field(..., description="UUID de traçabilité, repris dans les logs")
    client_id: str
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    prediction: int = Field(..., ge=0, le=1, description="0 = Rétention, 1 = Risque de défaut")
    threshold_used: float = Field(..., ge=0.0, le=1.0)
    model_name: str
    model_version: str
    model_alias: str = "champion"
    feature_timestamp: datetime = Field(..., description="Date de dernière matérialisation des features")


class HealthResponse(BaseModel):
    status: str = "ok"


class ReadyResponse(BaseModel):
    ready: bool
    mode: str = Field(..., description="'mock' tant que Feast et MLflow ne sont pas branchés, sinon 'live'")
    model_version: str | None = None
    checks: dict[str, bool] = Field(default_factory=dict)
