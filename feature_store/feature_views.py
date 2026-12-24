"""Definitions Feast (Feature-as-Code), derivees de contracts/home_credit_features.yaml."""

from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float32

from src.config import FEATURE_SPEC
from src.data.home_credit_tables import all_feature_names
from src.data.prepare_home_credit import load_yaml

FEATURE_NAMES: list[str] = all_feature_names(load_yaml(FEATURE_SPEC))

client = Entity(
    name="client",
    join_keys=["client_id"],
    value_type=ValueType.INT64,
    description="Identifiant unique du dossier/client Home Credit",
)

credit_features_source = FileSource(
    name="credit_features_source",
    path="../data/processed/home_credit_features.parquet",
    timestamp_field="event_timestamp",
)

credit_risk_fv = FeatureView(
    name="credit_risk_fv",
    entities=[client],
    # 0 = pas d'expiration : les donnees publiques s'arretent en octobre 2020.
    ttl=timedelta(0),
    schema=[Field(name=name, dtype=Float32) for name in FEATURE_NAMES],
    online=True,
    source=credit_features_source,
)
