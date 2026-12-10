from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.models.train_baseline import FEATURE_COLUMNS, TARGET_COLUMN, load_dataset


def build_xgboost_model(
    scale_pos_weight: float,
    random_state: int = 42,
) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )


def evaluate_classifier(
    model: XGBClassifier,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    y_proba = model.predict_proba(x_test)[:, 1]
    y_pred = model.predict(x_test)
    return {
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
    }


def run_xgboost(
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

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    model = build_xgboost_model(
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
    )
    model.fit(x_train, y_train)
    metrics = evaluate_classifier(model, x_test, y_test)
    print(
        json.dumps(
            {
                "model": "xgboost_classifier",
                "scale_pos_weight": round(scale_pos_weight, 4),
                "metrics": metrics,
            },
            indent=2,
        )
    )
    return metrics


if __name__ == "__main__":
    run_xgboost()