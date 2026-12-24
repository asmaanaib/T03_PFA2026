"""Contrat d'entree/sortie de l'API de scoring, partage entre les lots."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    # Home Credit numerote ses dossiers a partir de 0.
    client_id: int = Field(..., ge=0, description="Identifiant client (case_id Home Credit)")
    threshold: float | None = Field(
        None, ge=0.0, le=1.0, description="Seuil de decision ; par defaut, celui du modele"
    )


class PredictResponse(BaseModel):
    request_id: str = Field(..., description="Identifiant de tracabilite, repris dans les logs")
    client_id: int
    default_probability: float = Field(..., ge=0.0, le=1.0)
    default_prediction: Literal[0, 1]
    threshold: float
    model_name: str
    model_version: str
    model_alias: str = "champion"
    timestamp: datetime
