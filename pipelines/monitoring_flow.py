"""Flow planifie du Lot 3 : rapport de derive, alerte, reentrainement d'un challenger."""

import json
from datetime import UTC, datetime
from typing import Any

from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from monitoring.generate_drift_report import run_drift_report
from pipelines.train_flow import run_training_flow
from src.config import DRIFT_REPORT_DIR


@task(name="drift-report", cache_policy=NO_CACHE)
def drift_task(source: str) -> dict[str, Any]:
    summary = run_drift_report(source)
    get_run_logger().info("Derive : %s", summary)
    return summary


@task(name="write-alert", cache_policy=NO_CACHE)
def alert_task(summary: dict[str, Any]) -> str:
    now = datetime.now(UTC)
    path = DRIFT_REPORT_DIR / "alerts" / f"alert_{now:%Y%m%dT%H%M%S}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"timestamp": now.isoformat(), **summary}, indent=2), encoding="utf-8")
    get_run_logger().warning("ALERTE : derive detectee, details dans %s", path)
    return str(path)


@flow(name="lot3-drift-monitoring")
def run_monitoring(source: str = "auto", retrain: bool = True) -> dict[str, Any]:
    """Une derive produit un challenger, jamais une promotion automatique."""
    summary = drift_task(source)
    if summary["alert"]:
        alert_task(summary)
        if retrain:
            summary["retraining"] = run_training_flow(auto_promote=False)["registry"]
    return summary


if __name__ == "__main__":
    run_monitoring()
