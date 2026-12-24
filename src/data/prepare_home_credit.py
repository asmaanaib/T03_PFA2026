"""Validation et preparation des donnees Home Credit.

- `train_static_0_*.parquet` sont des partitions d'une meme table : on les empile.
- Les valeurs manquantes restent a NaN : l'imputation appartient au modele, sinon
  des statistiques du jeu de test fuiraient dans l'entrainement.
- Le vocabulaire des categories est fige dans contracts/home_credit_features.yaml,
  pour qu'un meme code designe toujours la meme valeur.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from src.config import DATA_CONTRACT, FEATURE_SPEC, FEATURES_PARQUET, QUARANTINE_PATH, RAW_DIR
from src.data.home_credit_tables import (
    MAX_CATEGORIES,
    all_feature_names,
    candidate_tables,
    check_tables_schema,
    encode_categories,
    is_numeric,
    load_tables,
)


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def save_yaml(data: dict[str, Any], path: Path) -> None:
    text = yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=100)
    Path(path).write_text(text, encoding="utf-8")


def find_train_parquet_dir(raw_root: Path) -> Path:
    for path in (raw_root / "parquet_files" / "train", raw_root / "train", raw_root):
        if (path / "train_base.parquet").exists():
            return path
    raise FileNotFoundError(f"train_base.parquet introuvable sous {raw_root}")


def static_files(train_dir: Path) -> list[Path]:
    files = sorted(train_dir.glob("train_static_0_*.parquet"))
    if not files:
        raise FileNotFoundError(f"Aucun train_static_0_*.parquet dans {train_dir}")
    return files


def read_static(train_dir: Path, columns: list[str] | None = None) -> pa.Table:
    """Empile les partitions de la table static_0."""
    tables = [pq.read_table(path, columns=columns) for path in static_files(train_dir)]
    return pa.concat_tables(tables, promote_options="permissive")


def build_feature_spec(train_dir: Path, max_missing_ratio: float = 0.80) -> dict[str, Any]:
    """Contrat contenant toutes les features candidates, avec le vocabulaire des categories."""
    static = read_static(train_dir)
    numeric: list[str] = []
    categorical: dict[str, list[str]] = {}
    for name in static.column_names:
        if name == "case_id":
            continue
        column = static[name]
        if column.null_count / max(len(column), 1) > max_missing_ratio:
            continue
        if is_numeric(column.type):
            numeric.append(name)
            continue
        values = pc.unique(column).drop_null()
        if 2 <= len(values) <= MAX_CATEGORIES:
            categorical[name] = sorted(str(v) for v in values.to_pylist())
    return {
        "version": 2,
        "numeric": numeric,
        "categorical": categorical,
        **candidate_tables(train_dir),
    }


def check_schema(train_dir: Path, contract: dict[str, Any], spec: dict[str, Any] | None) -> None:
    """Leve une erreur si une colonne manque ou n'a pas le type attendu."""
    required = contract["required_raw_columns"]
    base_names = set(pq.read_schema(train_dir / "train_base.parquet").names)
    missing = sorted(set(required["base"]) - base_names)
    if missing:
        raise ValueError(f"Colonnes manquantes dans train_base : {missing}")

    numeric = list(spec["numeric"]) if spec else []
    categorical = list(spec["categorical"]) if spec else []
    for path in static_files(train_dir):
        schema = pq.read_schema(path)
        expected = {*required["static"], *numeric, *categorical}
        missing = sorted(expected - set(schema.names))
        if missing:
            raise ValueError(f"Colonnes manquantes dans {path.name} : {missing}")
        bad_types = [c for c in numeric if not is_numeric(schema.field(c).type)]
        if bad_types:
            raise ValueError(f"Colonnes non numeriques dans {path.name} : {bad_types}")


def validate_rows(
    base: pd.DataFrame, static_checks: pd.DataFrame, contract: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separe les lignes conformes des lignes rejetees, avec le motif du rejet."""
    dataset, rules = contract["dataset"], contract["quality_rules"]
    key, raw_ts, raw_target = dataset["raw_key"], dataset["raw_timestamp"], dataset["raw_target"]

    if static_checks[key].duplicated().any():
        raise ValueError(f"{key} duplique entre les partitions static_0")

    df = base.merge(static_checks, on=key, how="left", indicator="_static")
    timestamps = pd.to_datetime(df[raw_ts], utc=True, errors="coerce")

    checks: dict[str, pd.Series] = {
        "identifiant_invalide": ~(df[key] >= rules["key_min"]),
        "identifiant_duplique": df[key].duplicated(keep="first"),
        "date_invalide": timestamps.isna(),
        "cible_invalide": ~df[raw_target].isin(rules["target_values"]),
        "static_absent": df["_static"] != "both",
    }
    for col in rules["non_negative"]:
        checks[f"{col}_negatif"] = df[col] < 0

    reasons = pd.Series("", index=df.index)
    for reason, mask in checks.items():
        reasons = reasons.where(~mask, reasons + reason + ";")
    rejected_mask = reasons != ""

    rejected = base[rejected_mask.to_numpy()].assign(
        motif=reasons[rejected_mask].str.rstrip(";").to_numpy()
    )
    ok = ~rejected_mask
    valid = pd.DataFrame(
        {
            dataset["entity_key"]: df.loc[ok, key].astype("int64"),
            dataset["timestamp_column"]: timestamps[ok],
            dataset["target_column"]: df.loc[ok, raw_target].astype("int32"),
        }
    ).reset_index(drop=True)
    return valid, rejected


def encode_features(static: pa.Table, spec: dict[str, Any]) -> pd.DataFrame:
    """Convertit les features en float32 ; valeur manquante ou categorie inconnue = NaN."""
    columns: dict[str, np.ndarray] = {
        "client_id": static["case_id"].to_numpy().astype("int64"),
    }
    for name in spec["numeric"]:
        columns[name] = static[name].cast(pa.float32(), safe=False).to_numpy()
    for name, vocabulary in spec["categorical"].items():
        columns[name] = encode_categories(static[name], vocabulary)
    return pd.DataFrame(columns).replace([np.inf, -np.inf], np.nan)


def prepare_home_credit(
    raw_dir: Path = RAW_DIR,
    output_path: Path = FEATURES_PARQUET,
    spec_path: Path = FEATURE_SPEC,
    quarantine_path: Path = QUARANTINE_PATH,
    contract_path: Path = DATA_CONTRACT,
) -> dict[str, int]:
    """Valide les donnees brutes, isole les rejets et ecrit le Parquet de features."""
    contract = load_yaml(contract_path)
    train_dir = find_train_parquet_dir(Path(raw_dir))
    spec_path = Path(spec_path)

    if not spec_path.exists():
        check_schema(train_dir, contract, spec=None)
        save_yaml(build_feature_spec(train_dir), spec_path)
    spec = load_yaml(spec_path)
    check_schema(train_dir, contract, spec)
    check_tables_schema(train_dir, spec)

    required = contract["required_raw_columns"]
    base = pq.read_table(train_dir / "train_base.parquet", columns=required["base"]).to_pandas()
    static_checks = read_static(train_dir, columns=required["static"]).to_pandas()
    valid, rejected = validate_rows(base, static_checks, contract)

    quarantine_path = Path(quarantine_path)
    if len(rejected):
        quarantine_path.parent.mkdir(parents=True, exist_ok=True)
        rejected.to_parquet(quarantine_path, index=False)
    ratio = len(rejected) / max(len(base), 1)
    max_ratio = contract["quality_rules"]["max_reject_ratio"]
    if ratio > max_ratio:
        raise ValueError(f"{ratio:.1%} de lignes rejetees (maximum {max_ratio:.0%}), voir {quarantine_path}")

    static_names = [*spec["numeric"], *spec["categorical"]]
    features = encode_features(read_static(train_dir, columns=["case_id", *static_names]), spec)
    ids = pd.Index(valid["client_id"], name="case_id")
    decision = valid["event_timestamp"].dt.tz_localize(None).to_numpy().astype("datetime64[D]")
    decision_days = pd.Series(decision.astype("int64"), index=ids)
    static_features = features.set_index("client_id").reindex(ids)
    frames = [static_features, *load_tables(train_dir, spec, decision_days)]
    df = pd.concat([valid, *(f.reset_index(drop=True) for f in frames)], axis=1)
    feature_names = all_feature_names(spec)
    df = df[[*valid.columns, *feature_names]]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False, compression="snappy")
    return {"rows": len(df), "rejected": len(rejected), "features": len(feature_names)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validation et preparation de Home Credit")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output", type=Path, default=FEATURES_PARQUET)
    args = parser.parse_args()
    print(prepare_home_credit(args.raw_dir, args.output))
