from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


class CreditRecordContract(BaseModel):
    client_id: int = Field(..., gt=0)
    limit_bal: float = Field(..., gt=0)
    sex: int
    education: int
    marriage: int
    age: int = Field(..., ge=18, le=100)
    event_timestamp: datetime
    default_payment_next_month: Literal[0, 1] | None = None


class PredictRequest(BaseModel):
    client_id: int = Field(..., gt=0, description="Identifiant unique du client")


class PredictResponse(BaseModel):
    client_id: int
    default_probability: float = Field(..., ge=0.0, le=1.0)
    default_prediction: Literal[0, 1]
    model_stage: str = Field(default="Production")
    timestamp: datetime