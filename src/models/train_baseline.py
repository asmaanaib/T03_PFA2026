"""Baseline (regression logistique) et outils communs : chargement, decoupage, metriques."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FEATURES_PARQUET

TIMESTAMP_COLUMN = "event_timestamp"
TARGET_COLUMN = "default_payment_next_month"
EXCLUDED_COLUMNS: set[str] = {"client_id", TIMESTAMP_COLUMN, TARGET_COLUMN}

Split = tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in EXCLUDED_COLUMNS]


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Colonne cible manquante dans le Parquet : {TARGET_COLUMN}")
    feature_cols = get_feature_columns(df)
    if not feature_cols:
        raise ValueError("Aucune colonne de features exploitable trouvee dans le Parquet.")
    # Les NaN sont conserves : chaque modele les traite lui-meme.
    return df[feature_cols].astype(np.float32), df[TARGET_COLUMN].astype(np.int8)


def load_dataset(parquet_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    return split_features_target(pd.read_parquet(parquet_path))


def temporal_cutoff(timestamps: pd.Series, test_size: float = 0.2) -> pd.Timestamp:
    """Date a partir de laquelle les dossiers appartiennent au jeu de test."""
    return timestamps.quantile(1 - test_size, interpolation="lower")


def temporal_split(df: pd.DataFrame, test_size: float = 0.2) -> Split:
    """Entraine sur le passe et teste sur les dossiers les plus recents."""
    is_test = df[TIMESTAMP_COLUMN] >= temporal_cutoff(df[TIMESTAMP_COLUMN], test_size)
    x, y = split_features_target(df)
    if is_test.all() or not is_test.any():
        raise ValueError("Decoupage temporel impossible : une seule periode dans les donnees.")
    return x[~is_test], x[is_test], y[~is_test], y[is_test]


def build_baseline_pipeline(random_state: int = 42) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )


def evaluate_model(
    model: Any, x_test: pd.DataFrame, y_test: pd.Series, threshold: float = 0.5
) -> dict[str, float]:
    """Metriques RF-03 ; F1, precision et rappel dependent du seuil de decision."""
    y_proba = model.predict_proba(x_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "pr_auc": float(average_precision_score(y_test, y_proba)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
    }


def run_baseline(
    parquet_path: str | Path = FEATURES_PARQUET,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, float]:
    x_train, x_test, y_train, y_test = temporal_split(pd.read_parquet(parquet_path), test_size)
    pipeline = build_baseline_pipeline(random_state=random_state)
    pipeline.fit(x_train, y_train)
    metrics = evaluate_model(pipeline, x_test, y_test)
    print(json.dumps({"model": "logistic_regression_baseline", "metrics": metrics}, indent=2))
    return metrics


if __name__ == "__main__":
    run_baseline()
