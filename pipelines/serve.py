"""Enregistre les deploiements Prefect et execute leurs planifications."""

from prefect import serve

from pipelines.data_flow import run_data_pipeline
from pipelines.monitoring_flow import run_monitoring
from pipelines.train_flow import run_training_flow

if __name__ == "__main__":
    serve(
        run_data_pipeline.to_deployment(name="hebdomadaire", cron="0 2 * * 1"),
        run_monitoring.to_deployment(name="hebdomadaire", cron="0 5 * * 1"),
        run_training_flow.to_deployment(name="a-la-demande"),
        limit=1,  # un seul flow a la fois : ingestion et entrainement demandent ~8 Go
    )
