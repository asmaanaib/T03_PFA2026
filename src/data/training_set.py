"""Jeu d'entrainement extrait du Feature Store (RF-02)."""

import pandas as pd
from feast import FeatureStore

from src.config import FEAST_REPO, FEATURE_SPEC, FEATURE_VIEW, FEATURES_PARQUET
from src.data.home_credit_tables import all_feature_names
from src.data.prepare_home_credit import load_yaml

LABEL_COLUMNS = ["client_id", "event_timestamp", "default_payment_next_month"]


def load_training_frame() -> pd.DataFrame:
    """Jointure point-in-time : chaque dossier recoit ses features connues a sa date."""
    labels = pd.read_parquet(FEATURES_PARQUET, columns=LABEL_COLUMNS)
    names = all_feature_names(load_yaml(FEATURE_SPEC))
    frame = (
        FeatureStore(repo_path=str(FEAST_REPO))
        .get_historical_features(entity_df=labels, features=[f"{FEATURE_VIEW}:{n}" for n in names])
        .to_df()
    )
    if len(frame) != len(labels):
        raise ValueError(f"Feast renvoie {len(frame)} lignes pour {len(labels)} dossiers")
    # Ordre fixe des lignes et des colonnes : entrainement reproductible.
    return frame.sort_values("client_id", ignore_index=True)[[*LABEL_COLUMNS, *names]]
