import json

import numpy as np
import pandas as pd
import pytest

from monitoring.generate_drift_report import (
    generate_report,
    load_predictions,
    population_stability_index,
    split_reference_current,
)


def make_frame(shift):
    # Assez de lignes recentes (2000) pour que le bruit ne passe pas pour une derive.
    n = 10_000
    rng = np.random.default_rng(0)
    recent = np.arange(n) >= 8000
    return pd.DataFrame(
        {
            "client_id": range(n),
            "event_timestamp": pd.date_range("2019-01-01", periods=n, freq="h", tz="UTC"),
            "default_payment_next_month": 0,
            "a": rng.normal(size=n) + shift * recent,
            "b": rng.normal(size=n) + shift * recent,
        }
    )


@pytest.mark.parametrize(("shift", "alert"), [(0, False), (5, True)])
def test_alert_only_when_recent_data_drifts(tmp_path, shift, alert):
    summary = generate_report(*split_reference_current(make_frame(shift)), tmp_path)
    assert summary["alert"] is alert
    saved = json.loads((tmp_path / "data_drift_report.json").read_text(encoding="utf-8"))
    assert saved["summary"]["alert"] is alert
    assert (tmp_path / "data_drift_report.html").exists()


def test_too_few_predictions_is_an_error(tmp_path):
    log = tmp_path / "predictions.jsonl"
    log.write_text(json.dumps({"features": {"a": 1.0}}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="minimum"):
        load_predictions(log)


def test_psi_measures_score_shift():
    scores = np.random.default_rng(0).beta(2, 20, size=5000)
    assert population_stability_index(scores[:2500], scores[2500:]) < 0.05
    assert population_stability_index(scores, scores * 3) > 0.2
