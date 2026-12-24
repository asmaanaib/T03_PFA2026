"""Flow Prefect du Lot 2 : entrainement, suivi MLflow et promotion du modele."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from src.config import (
    CHALLENGER_ALIAS,
    CHAMPION_ALIAS,
    FEATURES_PARQUET,
    REGISTERED_MODEL_NAME,
    STATUS_TAG,
    THRESHOLD_TAG,
    tracking_uri,
)
from src.data.training_set import load_training_frame
from src.models.train_baseline import (
    TIMESTAMP_COLUMN,
    build_baseline_pipeline,
    evaluate_model,
    temporal_cutoff,
    temporal_split,
)
from src.models.train_xgboost import MAX_TREES, build_xgboost_model, tune_on_validation


def compute_file_sha256(file_path: Path) -> str:
    with file_path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()[:12]


def dataset_params(x_train: pd.DataFrame, x_test: pd.DataFrame, dataset_hash: str) -> dict[str, Any]:
    return {
        "dataset_hash": dataset_hash,
        "split": "temporal",
        "n_train": len(x_train),
        "n_test": len(x_test),
        "n_features": x_train.shape[1],
    }


@task(name="log-baseline-run", cache_policy=NO_CACHE)
def log_baseline_run(
    x_train, x_test, y_train, y_test, dataset_hash: str, random_state: int
) -> dict[str, float]:
    with mlflow.start_run(run_name="baseline_logistic_regression"):
        pipeline = build_baseline_pipeline(random_state=random_state)
        classifier = pipeline.named_steps["classifier"]
        mlflow.log_params(
            {
                "model_family": "LogisticRegression",
                "class_weight": classifier.class_weight,
                "max_iter": classifier.max_iter,
                "random_state": random_state,
                **dataset_params(x_train, x_test, dataset_hash),
            }
        )
        pipeline.fit(x_train, y_train)
        metrics = evaluate_model(pipeline, x_test, y_test)
        mlflow.log_metrics(metrics)
        # numpy.dtype est stocke par SimpleImputer ; skops exige de le declarer.
        mlflow.sklearn.log_model(pipeline, name="model", skops_trusted_types=["numpy.dtype"])
        get_run_logger().info("Baseline loggee dans MLflow : %s", metrics)
        return metrics


@task(name="tune-on-validation", cache_policy=NO_CACHE)
def tune_task(train: pd.DataFrame, random_state: int, max_trees: int) -> dict[str, float]:
    tuning = tune_on_validation(train, random_state, max_trees)
    get_run_logger().info("Reglage sur la validation : %s", tuning)
    return tuning


@task(name="log-xgboost-run", cache_policy=NO_CACHE)
def log_xgboost_run(
    x_train, x_test, y_train, y_test, dataset_hash: str, random_state: int, tuning: dict[str, float]
) -> tuple[str, dict[str, float]]:
    with mlflow.start_run(run_name="xgboost_classifier"):
        model = build_xgboost_model(int(tuning["n_estimators"]), random_state)
        params = {k: v for k, v in model.get_params().items() if v is not None and k != "missing"}
        mlflow.log_params(
            {
                "model_family": "XGBClassifier",
                "decision_threshold": tuning["threshold"],
                **params,
                **dataset_params(x_train, x_test, dataset_hash),
            }
        )
        model.fit(x_train, y_train)
        metrics = evaluate_model(model, x_test, y_test, tuning["threshold"])
        mlflow.log_metrics({**metrics, "validation_roc_auc": tuning["validation_roc_auc"]})
        sample = x_test.head(5)
        signature = infer_signature(sample, model.predict_proba(sample)[:, 1])
        model_info = mlflow.xgboost.log_model(model, name="model", signature=signature)
        get_run_logger().info("XGBoost logge dans MLflow : %s", metrics)
        return model_info.model_uri, metrics


def get_champion_auc(model_name: str, x_test: pd.DataFrame, y_test: pd.Series) -> float | None:
    """AUC du champion actuel sur le meme jeu de test ; None s'il n'est pas comparable."""
    try:
        MlflowClient().get_model_version_by_alias(model_name, CHAMPION_ALIAS)
    except MlflowException:
        return None  # aucun modele ou aucun champion enregistre
    champion = mlflow.xgboost.load_model(f"models:/{model_name}@{CHAMPION_ALIAS}")
    if champion.get_booster().feature_names != list(x_test.columns):
        get_run_logger().warning("Champion actuel entraine sur d'autres features : non comparable")
        return None
    return evaluate_model(champion, x_test, y_test)["roc_auc"]


def decide_promotion(
    candidate_auc: float, baseline_auc: float, champion_auc: float | None
) -> tuple[bool, str]:
    """RF-04 : le candidat doit battre strictement la baseline et le champion actuel."""
    if candidate_auc <= baseline_auc:
        return False, f"AUC {candidate_auc:.4f} <= baseline {baseline_auc:.4f}"
    if champion_auc is not None and candidate_auc <= champion_auc:
        return False, f"AUC {candidate_auc:.4f} <= champion {champion_auc:.4f}"
    return True, f"AUC {candidate_auc:.4f} > seuils (baseline {baseline_auc:.4f})"


@task(name="register-and-promote-model", cache_policy=NO_CACHE)
def register_and_promote_model(
    model_uri: str,
    candidate_auc: float,
    baseline_auc: float,
    champion_auc: float | None,
    threshold: float,
    auto_promote: bool = True,
    model_name: str = REGISTERED_MODEL_NAME,
) -> dict[str, Any]:
    eligible, reason = decide_promotion(candidate_auc, baseline_auc, champion_auc)
    promoted = eligible and auto_promote
    status = "approved" if promoted else "pending" if eligible else "rejected"
    alias = CHAMPION_ALIAS if promoted else CHALLENGER_ALIAS

    version = mlflow.register_model(model_uri=model_uri, name=model_name).version
    client = MlflowClient()
    # Le seuil est enregistre avant l'alias : l'API ne voit jamais un champion sans seuil.
    client.set_model_version_tag(model_name, version, THRESHOLD_TAG, repr(threshold))
    client.set_registered_model_alias(name=model_name, alias=alias, version=version)
    client.set_model_version_tag(model_name, version, "promotion_decision", reason)
    client.set_model_version_tag(model_name, version, STATUS_TAG, status)
    get_run_logger().info("%s version %s -> alias '%s' (%s)", model_name, version, alias, reason)
    return {"version": str(version), "alias": alias, "status": status, "reason": reason}


@flow(name="lot2-train-and-track")
def run_training_flow(
    auto_promote: bool = True,
    experiment_name: str = "credit_default_mlops_t03",
    test_size: float = 0.2,
    random_state: int = 42,
    max_trees: int = MAX_TREES,
) -> dict[str, Any]:
    """Avec auto_promote=False, un bon candidat attend `python -m pipelines.promote`."""
    dataset_hash = compute_file_sha256(FEATURES_PARQUET)
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(experiment_name)

    df = load_training_frame()
    is_train = df[TIMESTAMP_COLUMN] < temporal_cutoff(df[TIMESTAMP_COLUMN], test_size)
    tuning = tune_task(df[is_train], random_state, max_trees)
    x_train, x_test, y_train, y_test = temporal_split(df, test_size)
    del df
    baseline = log_baseline_run(x_train, x_test, y_train, y_test, dataset_hash, random_state)
    model_uri, xgb = log_xgboost_run(x_train, x_test, y_train, y_test, dataset_hash, random_state, tuning)
    champion_auc = get_champion_auc(REGISTERED_MODEL_NAME, x_test, y_test)
    registry = register_and_promote_model(
        model_uri, xgb["roc_auc"], baseline["roc_auc"], champion_auc, tuning["threshold"], auto_promote
    )

    summary = {"tuning": tuning, "baseline": baseline, "xgboost": xgb, "registry": registry}
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_training_flow()
