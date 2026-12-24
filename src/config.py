"""Chemins et noms partages par les pipelines, l'API et le monitoring."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Donnees, contrat de features et etat local ; surchargeable, notamment par les tests.
STATE_ROOT = Path(os.getenv("T03_STATE_ROOT", PROJECT_ROOT))

RAW_DIR = STATE_ROOT / "data" / "raw" / "home_credit"
FEATURES_PARQUET = STATE_ROOT / "data" / "processed" / "home_credit_features.parquet"
QUARANTINE_PATH = STATE_ROOT / "data" / "quarantine" / "home_credit_rejected.parquet"
PREDICTIONS_LOG = STATE_ROOT / "data" / "predictions" / "predictions.jsonl"

DATA_CONTRACT = PROJECT_ROOT / "contracts" / "data_contract.yaml"
FEATURE_SPEC = STATE_ROOT / "contracts" / "home_credit_features.yaml"
FEAST_REPO = STATE_ROOT / "feature_store"
DRIFT_REPORT_DIR = STATE_ROOT / "monitoring" / "reports"

FEATURE_VIEW = "credit_risk_fv"
REGISTERED_MODEL_NAME = "credit_default_risk_model"
CHAMPION_ALIAS = "champion"
CHALLENGER_ALIAS = "challenger"
# Tag MLflow de la version de modele : seuil choisi sur la validation, lu par l'API.
THRESHOLD_TAG = "decision_threshold"
# Tag MLflow : pending (attend une validation humaine), approved ou rejected.
STATUS_TAG = "validation_status"


def tracking_uri() -> str:
    """URI MLflow : variable MLFLOW_TRACKING_URI, sinon la base SQLite du projet."""
    default = f"sqlite:///{(STATE_ROOT / 'mlflow.db').as_posix()}"
    return os.getenv("MLFLOW_TRACKING_URI", default)
