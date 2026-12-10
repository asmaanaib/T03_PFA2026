from datetime import datetime, timedelta, timezone
from pathlib import Path
from feast import FeatureStore
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from feature_store.feature_views import client, credit_risk_fv


@task(name="apply-feast-registry")
def apply_feast_registry(repo_path: str = "feature_store") -> FeatureStore:
    logger = get_run_logger()
    store = FeatureStore(repo_path=str(Path(repo_path).resolve()))
    store.apply([client, credit_risk_fv])
    logger.info("Registre Feast applique depuis %s", repo_path)
    return store


@task(name="materialize-online-store", cache_policy=NO_CACHE)
def materialize_online_store(store: FeatureStore, lookback_days: int = 7) -> None:
    logger = get_run_logger()
    end_date = datetime.now(timezone.utc)
    start_date = end_date - timedelta(days=lookback_days)
    store.materialize(
        start_date=start_date,
        end_date=end_date,
        feature_views=["credit_risk_fv"],
    )
    logger.info(
        "Materialisation Feast effectuee de %s a %s",
        start_date.isoformat(),
        end_date.isoformat(),
    )


@flow(name="lot1-feast-materialize")
def run_materialize(repo_path: str = "feature_store", lookback_days: int = 7) -> None:
    store = apply_feast_registry(repo_path=repo_path)
    materialize_online_store(store=store, lookback_days=lookback_days)


if __name__ == "__main__":
    run_materialize()