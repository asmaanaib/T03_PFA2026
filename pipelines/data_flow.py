"""Flow planifie du Lot 1 : ingestion puis materialisation."""

from prefect import flow

from pipelines.ingestion_flow import run_ingestion
from pipelines.materialize_flow import run_materialize


@flow(name="data-pipeline")
def run_data_pipeline(lookback_days: int = 7) -> None:
    run_ingestion()
    run_materialize(lookback_days=lookback_days)


if __name__ == "__main__":
    run_data_pipeline()
