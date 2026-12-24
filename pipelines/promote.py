"""Validation humaine : promeut le challenger en attente au rang de champion (RF-04)."""

import mlflow
from mlflow.tracking import MlflowClient

from src.config import (
    CHALLENGER_ALIAS,
    CHAMPION_ALIAS,
    REGISTERED_MODEL_NAME,
    STATUS_TAG,
    tracking_uri,
)


def promote_challenger(model_name: str = REGISTERED_MODEL_NAME) -> str:
    mlflow.set_tracking_uri(tracking_uri())
    client = MlflowClient()
    challenger = client.get_model_version_by_alias(model_name, CHALLENGER_ALIAS)
    status = challenger.tags.get(STATUS_TAG)
    if status != "pending":
        raise ValueError(f"Version {challenger.version} non promouvable (statut : {status})")
    client.set_model_version_tag(model_name, challenger.version, STATUS_TAG, "approved")
    client.set_registered_model_alias(model_name, CHAMPION_ALIAS, challenger.version)
    client.delete_registered_model_alias(model_name, CHALLENGER_ALIAS)
    return str(challenger.version)


if __name__ == "__main__":
    print(f"Version {promote_challenger()} promue champion")
