"""Flow Prefect du Lot 1 : validation et preparation des donnees Home Credit."""

from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from src.data.prepare_home_credit import prepare_home_credit


@task(name="validate-and-prepare-home-credit", cache_policy=NO_CACHE)
def prepare_task() -> dict[str, int]:
    logger = get_run_logger()
    stats = prepare_home_credit()
    logger.info("Ingestion : %(rows)d lignes, %(rejected)d rejetees, %(features)d features", stats)
    return stats


@flow(name="lot1-ingestion-and-features")
def run_ingestion() -> dict[str, int]:
    return prepare_task()


if __name__ == "__main__":
    run_ingestion()
