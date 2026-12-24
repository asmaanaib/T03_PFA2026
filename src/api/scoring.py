"""Acces de l'API au modele champion (MLflow), a l'Online Store (Feast) et au journal."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from functools import lru_cache
from typing import Any, NamedTuple

import pandas as pd

from src.config import (
    CHAMPION_ALIAS,
    FEAST_REPO,
    FEATURE_SPEC,
    FEATURE_VIEW,
    PREDICTIONS_LOG,
    REGISTERED_MODEL_NAME,
    THRESHOLD_TAG,
    tracking_uri,
)
from src.data.home_credit_tables import all_feature_names
from src.data.prepare_home_credit import load_yaml

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()
_model_lock = threading.Lock()


class Champion(NamedTuple):
    model: Any
    version: str
    threshold: float


CHAMPION_CHECK_SECONDS = 60
_champion: Champion | None = None
_checked_at = 0.0


class ServiceUnavailable(RuntimeError):
    """Le modele ou l'Online Store n'est pas utilisable."""


@lru_cache(maxsize=1)
def feature_names() -> list[str]:
    return all_feature_names(load_yaml(FEATURE_SPEC))


def _fetch_champion(current: Champion | None) -> Champion:
    import mlflow
    import mlflow.xgboost

    try:
        mlflow.set_tracking_uri(tracking_uri())
        version = mlflow.MlflowClient().get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
        if current is not None and current.version == str(version.version):
            return current
        model = mlflow.xgboost.load_model(f"models:/{REGISTERED_MODEL_NAME}/{version.version}")
    except Exception as exc:
        raise ServiceUnavailable(f"Modele champion indisponible : {exc}") from exc

    if set(model.get_booster().feature_names or []) != set(feature_names()):
        raise ServiceUnavailable(
            f"Le champion v{version.version} n'utilise pas les features du contrat : reentrainer"
        )
    if THRESHOLD_TAG not in version.tags:
        raise ServiceUnavailable(f"Le champion v{version.version} n'a pas de seuil : reentrainer")
    return Champion(model, str(version.version), float(version.tags[THRESHOLD_TAG]))


def load_champion() -> Champion:
    """Champion en memoire ; une nouvelle promotion est prise en compte en 60 s au plus."""
    global _champion, _checked_at
    with _model_lock:
        if _champion is None or time.monotonic() - _checked_at >= CHAMPION_CHECK_SECONDS:
            try:
                _champion = _fetch_champion(_champion)
            except ServiceUnavailable:
                if _champion is None:
                    raise
                logger.warning("Verification du champion impossible, v%s conservee", _champion.version)
            _checked_at = time.monotonic()
        return _champion


@lru_cache(maxsize=1)
def _feature_store() -> Any:
    from feast import FeatureStore

    return FeatureStore(repo_path=str(FEAST_REPO))


def fetch_features(client_id: int) -> dict[str, float | None] | None:
    """Features du client dans l'Online Store ; None si le client est inconnu."""
    names = feature_names()
    try:
        response = _feature_store().get_online_features(
            features=[f"{FEATURE_VIEW}:{name}" for name in names],
            entity_rows=[{"client_id": client_id}],
        )
        values = response.to_dict()
    except Exception as exc:
        raise ServiceUnavailable(f"Online Store indisponible : {exc}") from exc

    row = {name: values[name][0] for name in names}
    row = {k: None if v is None or math.isnan(v) else float(v) for k, v in row.items()}
    return None if all(v is None for v in row.values()) else row


def score(model: Any, features: dict[str, float | None]) -> float:
    columns = model.get_booster().feature_names
    frame = pd.DataFrame([features])[columns].astype("float32")
    return float(model.predict_proba(frame)[0, 1])


def log_prediction(record: dict[str, Any]) -> None:
    """Ajoute la prediction au journal JSONL, lu ensuite par le monitoring."""
    line = json.dumps(record, ensure_ascii=False)
    with _log_lock:
        PREDICTIONS_LOG.parent.mkdir(parents=True, exist_ok=True)
        with PREDICTIONS_LOG.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
