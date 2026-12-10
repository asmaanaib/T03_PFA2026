from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int32, Int64
import pyarrow.parquet as pq

client = Entity(
    name="client",
    join_keys=["client_id"],
    description="Identifiant unique du dossier/client Home Credit",
)

PARQUET_REL_PATH = "../data/processed/home_credit_features.parquet"

credit_features_source = FileSource(
    name="credit_features_source",
    path=PARQUET_REL_PATH,
    timestamp_field="event_timestamp",
)


def _build_schema_fields() -> list[Field]:
    parquet_abs_path = (Path(__file__).resolve().parent / PARQUET_REL_PATH).resolve()
    excluded = {"client_id", "event_timestamp", "default_payment_next_month"}
    fields: list[Field] = []

    if parquet_abs_path.exists():
        schema = pq.read_schema(parquet_abs_path)
        for col_name in schema.names:
            if col_name in excluded:
                continue
            pa_type = schema.field(col_name).type
            if str(pa_type) in {"int32", "int16", "int8", "uint8", "uint16"}:
                fields.append(Field(name=col_name, dtype=Int32))
            elif str(pa_type) in {"int64", "uint32", "uint64"}:
                fields.append(Field(name=col_name, dtype=Int64))
            else:
                fields.append(Field(name=col_name, dtype=Float32))
    return fields


credit_risk_fv = FeatureView(
    name="credit_risk_fv",
    entities=[client],
    ttl=timedelta(days=365),
    schema=_build_schema_fields(),
    online=True,
    source=credit_features_source,
)
