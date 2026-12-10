from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

EXCLUDED_COLUMNS: set[str] = {
    "client_id",
    "event_timestamp",
    "default_payment_next_month",
}
TARGET_COLUMN = "default_payment_next_month"


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in EXCLUDED_COLUMNS]


def load_dataset(parquet_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_parquet(parquet_path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Colonne cible manquante dans le Parquet : {TARGET_COLUMN}")

    feature_cols = get_feature_columns(df)
    if not feature_cols:
        raise ValueError("Aucune colonne de features exploitable trouvee dans le Parquet.")

    x = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
    y = df[TARGET_COLUMN].astype(np.int8)
    return x, y


def build_baseline_pipeline(random_state: int = 42) -> Pipeline:
    return Pipeline(
        steps=[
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


def evaluate_model(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    y_proba = model.predict_proba(x_test)[:, 1]
    y_pred = model.predict(x_test)
    return {
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
    }


def run_baseline(
    parquet_path: str = "data/processed/home_credit_features.parquet",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, float]:
    x, y = load_dataset(Path(parquet_path))
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    pipeline = build_baseline_pipeline(random_state=random_state)
    pipeline.fit(x_train, y_train)
    metrics = evaluate_model(pipeline, x_test, y_test)
    print(json.dumps({"model": "logistic_regression_baseline", "metrics": metrics}, indent=2))
    return metrics


if __name__ == "__main__":
    run_baseline()
