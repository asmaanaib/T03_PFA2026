from datetime import timedelta
from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int64

client = Entity(
    name="client",
    join_keys=["client_id"],
    description="Identifiant unique du client titulaire d'une carte de crédit",
)

credit_features_source = FileSource(
    name="credit_features_source",
    path="../data/processed/credit_features.parquet",
    timestamp_field="event_timestamp",
)

credit_risk_fv = FeatureView(
    name="credit_risk_fv",
    entities=[client],
    ttl=timedelta(days=365),
    schema=[
        Field(name="limit_bal", dtype=Float32),
        Field(name="age", dtype=Int64),
        Field(name="avg_bill_amt", dtype=Float32),
        Field(name="avg_pay_amt", dtype=Float32),
        Field(name="pay_to_bill_ratio", dtype=Float32),
        Field(name="max_delay_months", dtype=Int64),
        Field(name="late_months_count", dtype=Int64),
    ],
    online=True,
    source=credit_features_source,
)
