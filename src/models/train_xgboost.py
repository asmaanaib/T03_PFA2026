"""Modele XGBoost (gere nativement les valeurs manquantes)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from xgboost import XGBClassifier

from src.config import FEATURES_PARQUET
from src.models.train_baseline import (
    TIMESTAMP_COLUMN,
    evaluate_model,
    split_features_target,
    temporal_cutoff,
    temporal_split,
)

MAX_TREES = 2000
EARLY_STOPPING_ROUNDS = 50


def build_xgboost_model(
    n_estimators: int, random_state: int = 42, **overrides: Any
) -> XGBClassifier:
    """Pas de ponderation des classes : les probabilites restent interpretables,
    et le desequilibre est traite par le seuil de decision."""
    params: dict[str, Any] = {
        "n_estimators": n_estimators,
        "max_depth": 6,
        "learning_rate": 0.05,
        "min_child_weight": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.4,
        "reg_lambda": 10.0,
        "eval_metric": "auc",
        "tree_method": "hist",
        "random_state": random_state,
        # Mesure : 4 a 6 threads vont plus vite que les 12 coeurs logiques.
        "n_jobs": max(1, (os.cpu_count() or 2) // 2),
        **overrides,
    }
    return XGBClassifier(**params)


def best_f1_threshold(y_true: pd.Series, y_proba: np.ndarray) -> float:
    """Seuil qui maximise le F1, meilleur compromis entre precision et rappel."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def tune_on_validation(
    train: pd.DataFrame, random_state: int = 42, max_trees: int = MAX_TREES
) -> dict[str, float]:
    """Nombre d'arbres et seuil, choisis sur les 20 % les plus recents de l'entrainement."""
    is_validation = train[TIMESTAMP_COLUMN] >= temporal_cutoff(train[TIMESTAMP_COLUMN])
    x_fit, y_fit = split_features_target(train[~is_validation])
    x_val, y_val = split_features_target(train[is_validation])
    model = build_xgboost_model(max_trees, random_state, early_stopping_rounds=EARLY_STOPPING_ROUNDS)
    model.fit(x_fit, y_fit, eval_set=[(x_val, y_val)], verbose=False)
    y_proba = model.predict_proba(x_val)[:, 1]
    return {
        "n_estimators": int(model.best_iteration) + 1,
        "threshold": best_f1_threshold(y_val, y_proba),
        "validation_roc_auc": float(model.best_score),
    }


def run_xgboost(parquet_path: str | Path = FEATURES_PARQUET, random_state: int = 42) -> dict[str, float]:
    df = pd.read_parquet(parquet_path)
    tuning = tune_on_validation(
        df[df[TIMESTAMP_COLUMN] < temporal_cutoff(df[TIMESTAMP_COLUMN])], random_state
    )
    x_train, x_test, y_train, y_test = temporal_split(df)
    model = build_xgboost_model(int(tuning["n_estimators"]), random_state).fit(x_train, y_train)
    metrics = evaluate_model(model, x_test, y_test, tuning["threshold"])
    print(json.dumps({"model": "xgboost_classifier", **tuning, "metrics": metrics}, indent=2))
    return metrics


if __name__ == "__main__":
    run_xgboost()
