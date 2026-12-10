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

FEATURE_COLUMNS: list[str] = [
    "limit_bal",
    "age",
    "avg_bill_amt",
    "avg_pay_amt",
    "pay_to_bill_ratio",
    "max_delay_months",
    "late_months_count",
]
TARGET_COLUMN = "default_payment_next_month"


def load_dataset(parquet_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_parquet(parquet_path)
    missing_cols = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Colonnes manquantes dans le Parquet : {missing_cols}")

    x = df[FEATURE_COLUMNS].copy()
    x = x.replace([np.inf, -np.inf], np.nan).dropna()
    y = df.loc[x.index, TARGET_COLUMN].astype(int)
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
    parquet_path: str = "data/processed/credit_features.parquet",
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