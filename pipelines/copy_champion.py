"""Copie le champion local vers un autre serveur MLflow, par exemple celui de Docker Compose.

python -m pipelines.copy_champion --to http://localhost:5000
"""

import argparse
import tempfile

import mlflow
import mlflow.xgboost
from mlflow.models import get_model_info
from mlflow.tracking import MlflowClient

from src.config import CHAMPION_ALIAS, REGISTERED_MODEL_NAME, tracking_uri


def copy_champion(target_uri: str, model_name: str = REGISTERED_MODEL_NAME) -> str:
    mlflow.set_tracking_uri(tracking_uri())
    source = MlflowClient().get_model_version_by_alias(model_name, CHAMPION_ALIAS)
    run = MlflowClient().get_run(source.run_id)
    with tempfile.TemporaryDirectory() as directory:
        path = mlflow.artifacts.download_artifacts(
            f"models:/{model_name}/{source.version}", dst_path=directory
        )
        model, signature = mlflow.xgboost.load_model(path), get_model_info(path).signature

    mlflow.set_tracking_uri(target_uri)
    mlflow.set_experiment("credit_default_mlops_t03")
    with mlflow.start_run(run_name="champion_copie"):
        mlflow.log_params(run.data.params)
        mlflow.log_metrics(run.data.metrics)
        uri = mlflow.xgboost.log_model(model, name="model", signature=signature).model_uri
    version = mlflow.register_model(uri, model_name).version
    client = MlflowClient()
    for key, value in source.tags.items():
        client.set_model_version_tag(model_name, version, key, value)
    client.set_registered_model_alias(model_name, CHAMPION_ALIAS, version)
    return str(version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Copie du champion entre serveurs MLflow")
    parser.add_argument("--to", required=True, help="URI du serveur MLflow de destination")
    print(f"Champion copie en version {copy_champion(parser.parse_args().to)}")
