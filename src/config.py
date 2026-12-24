"""Chemins et noms partages par les pipelines, l'API et le monitoring."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "home_credit"
FEATURES_PARQUET = PROJECT_ROOT / "data" / "processed" / "home_credit_features.parquet"
QUARANTINE_PATH = PROJECT_ROOT / "data" / "quarantine" / "home_credit_rejected.parquet"
PREDICTIONS_LOG = PROJECT_ROOT / "data" / "predictions" / "predictions.jsonl"

DATA_CONTRACT = PROJECT_ROOT / "contracts" / "data_contract.yaml"
FEATURE_SPEC = PROJECT_ROOT / "contracts" / "home_credit_features.yaml"
FEAST_REPO = PROJECT_ROOT / "feature_store"
DRIFT_REPORT_DIR = PROJECT_ROOT / "monitoring" / "reports"

FEATURE_VIEW = "credit_risk_fv"
REGISTERED_MODEL_NAME = "credit_default_risk_model"
CHAMPION_ALIAS = "champion"
CHALLENGER_ALIAS = "challenger"
# Tag MLflow de la version de modele : seuil choisi sur la validation, lu par l'API.
THRESHOLD_TAG = "decision_threshold"


def tracking_uri() -> str:
    """URI MLflow : variable MLFLOW_TRACKING_URI, sinon la base SQLite du projet."""
    default = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
    return os.getenv("MLFLOW_TRACKING_URI", default)
