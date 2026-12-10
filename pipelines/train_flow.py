from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import mlflow.xgboost
from mlflow.tracking import MlflowClient
from prefect import flow, get_run_logger, task
from sklearn.model_selection import train_test_split

from src.models.train_baseline import (
    FEATURE_COLUMNS,
    build_baseline_pipeline,
    evaluate_model,
    load_dataset,
)
from src.models.train_xgboost import (
    build_xgboost_model,
    evaluate_classifier,
)

REGISTERED_MODEL_NAME = "credit_default_risk_model"


def compute_file_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()[:12]


@task(name="log-baseline-run")
def log_baseline_run(
    x_train,
    x_test,
    y_train,
    y_test,
    dataset_hash: str,
    random_state: int = 42,
) -> tuple[str, dict[str, float]]:
    logger = get_run_logger()
    with mlflow.start_run(run_name="baseline_logistic_regression") as run:
        mlflow.log_params(
            {
                "model_family": "LogisticRegression",
                "class_weight": "balanced",
                "max_iter": 1000,
                "random_state": random_state,
                "dataset_hash": dataset_hash,
                "n_features": len(FEATURE_COLUMNS),
                "features": ",".join(FEATURE_COLUMNS),
            }
        )
        pipeline = build_baseline_pipeline(random_state=random_state)
        pipeline.fit(x_train, y_train)
        metrics = evaluate_model(pipeline, x_test, y_test)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipeline, name="model")
        logger.info("Baseline loggee dans MLflow : %s", metrics)
        return run.info.run_id, metrics


@task(name="log-xgboost-run")
def log_xgboost_run(
    x_train,
    x_test,
    y_train,
    y_test,
    dataset_hash: str,
    random_state: int = 42,
) -> tuple[str, dict[str, float]]:
    logger = get_run_logger()
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    params = {
        "model_family": "XGBClassifier",
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": round(scale_pos_weight, 4),
        "random_state": random_state,
        "dataset_hash": dataset_hash,
        "n_features": len(FEATURE_COLUMNS),
        "features": ",".join(FEATURE_COLUMNS),
    }

    with mlflow.start_run(run_name="xgboost_classifier") as run:
        mlflow.log_params(params)
        model = build_xgboost_model(
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
        )
        model.fit(x_train, y_train)
        metrics = evaluate_classifier(model, x_test, y_test)
        mlflow.log_metrics(metrics)
        mlflow.xgboost.log_model(model, name="model")
        logger.info("XGBoost logge dans MLflow : %s", metrics)
        return run.info.run_id, metrics


@task(name="register-and-promote-model")
def register_and_promote_model(
    xgb_run_id: str,
    baseline_metrics: dict[str, float],
    xgb_metrics: dict[str, float],
    registered_model_name: str = REGISTERED_MODEL_NAME,
) -> dict[str, str | float]:
    logger = get_run_logger()
    base_auc = baseline_metrics["roc_auc"]
    xgb_auc = xgb_metrics["roc_auc"]

    if xgb_auc < base_auc:
        msg = (
            f"Promotion bloquee : XGBoost roc_auc ({xgb_auc:.4f}) "
            f"< baseline roc_auc ({base_auc:.4f})"
        )
        logger.warning(msg)
        raise ValueError(msg)

    model_uri = f"runs:/{xgb_run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=registered_model_name)

    client = MlflowClient()
    client.set_registered_model_alias(
        name=registered_model_name,
        alias="champion",
        version=mv.version,
    )
    client.set_model_version_tag(
        name=registered_model_name,
        version=mv.version,
        key="candidate_vs_baseline_auc_gain",
        value=f"{xgb_auc - base_auc:+.4f}",
    )

    logger.info(
        "Modele '%s' version %s promu avec l'alias 'champion' (gain AUC: %+.4f)",
        registered_model_name,
        mv.version,
        xgb_auc - base_auc,
    )
    return {
        "registered_model_name": registered_model_name,
        "version": str(mv.version),
        "alias": "champion",
        "xgb_roc_auc": xgb_auc,
        "baseline_roc_auc": base_auc,
    }


@flow(name="lot2-train-and-track")
def run_training_flow(
    parquet_path: str = "data/processed/credit_features.parquet",
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment_name: str = "credit_default_mlops_t03",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, object]:
    path = Path(parquet_path)
    dataset_hash = compute_file_sha256(path)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    x, y = load_dataset(path)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    _, baseline_metrics = log_baseline_run(
        x_train, x_test, y_train, y_test, dataset_hash, random_state
    )
    xgb_run_id, xgb_metrics = log_xgboost_run(
        x_train, x_test, y_train, y_test, dataset_hash, random_state
    )
    registry_info = register_and_promote_model(
        xgb_run_id=xgb_run_id,
        baseline_metrics=baseline_metrics,
        xgb_metrics=xgb_metrics,
    )

    summary: dict[str, object] = {
        "baseline": baseline_metrics,
        "xgboost": xgb_metrics,
        "registry": registry_info,
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_training_flow()