import numpy as np
import pandas as pd
import pytest

from pipelines.train_flow import decide_promotion
from src.models.train_baseline import build_baseline_pipeline, evaluate_model, temporal_split
from src.models.train_xgboost import best_f1_threshold, tune_on_validation


def make_frame(n=200):
    rng = np.random.default_rng(0)
    signal = rng.normal(size=n)
    return pd.DataFrame(
        {
            "client_id": range(n),
            "event_timestamp": pd.date_range("2019-01-01", periods=n, tz="UTC"),
            "default_payment_next_month": (signal > 0).astype(int),
            "signal": np.where(np.arange(n) % 10 == 0, np.nan, signal),
        }
    ).sample(frac=1, random_state=1)


def test_test_set_is_strictly_after_training_set():
    df = make_frame()
    x_train, x_test, _, _ = temporal_split(df)
    dates = df["event_timestamp"]
    assert dates[x_train.index].max() < dates[x_test.index].min()
    assert len(x_train) + len(x_test) == len(df)
    assert list(x_train.columns) == ["signal"]


def test_split_rejects_single_date():
    with pytest.raises(ValueError):
        temporal_split(make_frame().assign(event_timestamp=pd.Timestamp("2020-01-01", tz="UTC")))


def test_baseline_handles_missing_values():
    x_train, x_test, y_train, y_test = temporal_split(make_frame())
    model = build_baseline_pipeline().fit(x_train, y_train)
    assert evaluate_model(model, x_test, y_test)["roc_auc"] > 0.8


@pytest.mark.parametrize(
    ("candidate", "baseline", "champion", "expected"),
    [
        (0.80, 0.70, None, True),
        (0.80, 0.70, 0.75, True),
        (0.80, 0.80, None, False),
        (0.80, 0.70, 0.80, False),
        (0.80, 0.70, 0.85, False),
    ],
)
def test_promotion_rule(candidate, baseline, champion, expected):
    assert decide_promotion(candidate, baseline, champion)[0] is expected


def test_best_f1_threshold_separates_classes():
    y = pd.Series([0, 0, 0, 1, 1])
    assert best_f1_threshold(y, np.array([0.1, 0.2, 0.3, 0.6, 0.9])) == 0.6


def test_tuning_returns_usable_settings():
    # Assez de lignes pour que min_child_weight=50 autorise des decoupages.
    tuning = tune_on_validation(make_frame(5000), max_trees=20)
    assert 1 <= tuning["n_estimators"] <= 20
    assert 0 < tuning["threshold"] < 1
    assert tuning["validation_roc_auc"] > 0.8
