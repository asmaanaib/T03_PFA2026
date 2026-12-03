"""Configuration du service de scoring, lue depuis les variables d'environnement."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # "mock" : réponses simulées (étape 0), "live" : Feast + MLflow (étape 5)
    serving_mode: str = os.getenv("SERVING_MODE", "mock")
    # Clé API ; si vide, l'authentification est désactivée (développement local)
    api_key: str = os.getenv("API_KEY", "")
    model_name: str = os.getenv("MODEL_NAME", "churn_model")
    decision_threshold: float = float(os.getenv("DECISION_THRESHOLD", "0.5"))
    redis_host: str = os.getenv("REDIS_HOST", "redis")
    redis_port: int = int(os.getenv("REDIS_PORT", "6379"))
    mlflow_host: str = os.getenv("MLFLOW_HOST", "mlflow-server")
    mlflow_port: int = int(os.getenv("MLFLOW_PORT", "5000"))


settings = Settings()
