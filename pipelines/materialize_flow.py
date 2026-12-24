"""Flow Prefect du Lot 1 : registre Feast et materialisation de l'Online Store."""

from datetime import timedelta
from pathlib import Path

import pandas as pd
from feast import FeatureStore
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from feature_store.feature_views import client, credit_risk_fv
from src.config import FEAST_REPO, FEATURE_VIEW, FEATURES_PARQUET


@task(name="apply-feast-registry", cache_policy=NO_CACHE)
def apply_feast_registry(repo_path: str) -> FeatureStore:
    store = FeatureStore(repo_path=repo_path)
    store.apply([client, credit_risk_fv])
    get_run_logger().info("Registre Feast applique depuis %s", repo_path)
    return store


@task(name="materialize-online-store", cache_policy=NO_CACHE)
def materialize_online_store(store: FeatureStore, lookback_days: int, parquet_path: str) -> None:
    # La fenetre part de la date la plus recente des donnees, pas de l'horloge :
    # les donnees vont de 2019 a 2020.
    timestamps = pd.read_parquet(parquet_path, columns=["event_timestamp"])["event_timestamp"]
    end_date = timestamps.max().to_pydatetime()
    start_date = end_date - timedelta(days=lookback_days)
    store.materialize(start_date=start_date, end_date=end_date, feature_views=[FEATURE_VIEW])
    get_run_logger().info(
        "Materialisation du %s au %s : %d clients",
        start_date.date(),
        end_date.date(),
        int((timestamps >= start_date).sum()),
    )


@flow(name="lot1-feast-materialize")
def run_materialize(repo_path: str = str(FEAST_REPO), lookback_days: int = 7) -> None:
    """SQLite stocke une ligne par client et par feature : garder une fenetre courte."""
    store = apply_feast_registry(str(Path(repo_path).resolve()))
    materialize_online_store(store, lookback_days, str(FEATURES_PARQUET))


if __name__ == "__main__":
    run_materialize()
