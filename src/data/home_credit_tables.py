"""Features issues des autres tables Home Credit (bureau de credit, profil, demandes...).

Une table a plusieurs lignes par dossier est resumee par max / min / mean et un nombre
de lignes. Une date devient un nombre de jours par rapport a la decision (negatif = passe).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

KEY = "case_id"
AGGREGATIONS = ["max", "min", "mean"]
MAX_CATEGORIES = 50
MIN_COVERAGE = 0.05


@dataclass(frozen=True)
class Source:
    pattern: str
    one_row_per_case: bool = False
    only_dates: bool = False
    categories: bool = False
    columns: tuple[str, ...] | None = None


SOURCES: dict[str, Source] = {
    # Les autres colonnes de static_0 sont traitees par prepare_home_credit.
    "static": Source("train_static_0_*.parquet", one_row_per_case=True, only_dates=True),
    "cb": Source("train_static_cb_0.parquet", one_row_per_case=True, categories=True),
    "person": Source("train_person_1.parquet", categories=True),
    "prev": Source("train_applprev_1_*.parquet", categories=True),
    "bureau": Source("train_credit_bureau_a_1_*.parquet"),
    # Historique mensuel : 188 M de lignes, on ne garde que les retards de paiement.
    "bureau_pay": Source(
        "train_credit_bureau_a_2_*.parquet",
        columns=("pmts_dpd_1073P", "pmts_dpd_303P", "pmts_overdue_1140A", "pmts_overdue_1152A"),
    ),
    "bureau_b": Source("train_credit_bureau_b_1.parquet"),
    "tax_a": Source("train_tax_registry_a_1.parquet"),
    "tax_b": Source("train_tax_registry_b_1.parquet"),
    "tax_c": Source("train_tax_registry_c_1.parquet"),
    "deposit": Source("train_deposit_1.parquet"),
    "debitcard": Source("train_debitcard_1.parquet"),
    "other": Source("train_other_1.parquet"),
}


def is_numeric(dtype: pa.DataType) -> bool:
    return pa.types.is_integer(dtype) or pa.types.is_floating(dtype) or pa.types.is_boolean(dtype)


def is_text(dtype: pa.DataType) -> bool:
    return pa.types.is_string(dtype) or pa.types.is_large_string(dtype)


def is_date(name: str, dtype: pa.DataType) -> bool:
    """Convention Home Credit : le suffixe D designe une date."""
    return name.endswith("D") and is_text(dtype)


def source_files(train_dir: Path, table: str) -> list[Path]:
    return sorted(train_dir.glob(SOURCES[table].pattern))


def table_feature_names(spec: dict[str, Any]) -> list[str]:
    """Noms des features issues de `tables` et `table_categories`, dans l'ordre du contrat."""
    names = [
        f"{table}_{column}_{agg}"
        for table, columns in spec.get("tables", {}).items()
        for column, aggs in columns.items()
        for agg in aggs
    ]
    names += [
        f"{table}_{column}_cat"
        for table, columns in spec.get("table_categories", {}).items()
        for column in columns
    ]
    return names


def all_feature_names(spec: dict[str, Any]) -> list[str]:
    return [*spec["numeric"], *spec["categorical"], *table_feature_names(spec)]


def check_tables_schema(train_dir: Path, spec: dict[str, Any]) -> None:
    """Leve une erreur si une table ou une colonne du contrat est absente ou mal typee."""
    tables = {*spec.get("tables", {}), *spec.get("table_categories", {})}
    for table in sorted(tables):
        files = source_files(train_dir, table)
        if not files:
            raise FileNotFoundError(f"Table absente : {SOURCES[table].pattern}")
        values = set(spec.get("tables", {}).get(table, {})) - {"rows"}
        categories = set(spec.get("table_categories", {}).get(table, {}))
        for path in files:
            schema = pq.read_schema(path)
            missing = sorted((values | categories | {KEY}) - set(schema.names))
            if missing:
                raise ValueError(f"Colonnes manquantes dans {path.name} : {missing}")
            bad = [
                c
                for c in sorted(values)
                if not (is_numeric(schema.field(c).type) or is_date(c, schema.field(c).type))
            ]
            if bad:
                raise ValueError(f"Colonnes de type inattendu dans {path.name} : {bad}")


def _to_float(name: str, column: pa.ChunkedArray) -> pa.ChunkedArray:
    if is_date(name, column.type):
        days = pc.strptime(column, format="%Y-%m-%d", unit="s", error_is_null=True)
        return days.cast(pa.date32()).cast(pa.int32()).cast(pa.float64())
    return column.cast(pa.float64(), safe=False)


def _aggregate_file(path: Path, columns: dict[str, list[str]], one_row: bool) -> pd.DataFrame:
    values = [c for c in columns if c != "rows"]
    raw = pq.read_table(path, columns=[KEY, *values])
    table = pa.table({KEY: raw[KEY], **{c: _to_float(c, raw[c]) for c in values}})
    del raw
    if one_row:
        df = table.to_pandas().set_index(KEY).astype("float32")
        df.columns = [f"{c}_value" for c in df.columns]
        return df

    requests = [(c, agg) for c in values for agg in columns[c]]
    if "rows" in columns:
        requests.append((KEY, "count"))
    df = table.group_by(KEY).aggregate(requests).to_pandas().set_index(KEY).astype("float32")
    return df.rename(columns={f"{KEY}_count": "rows_count"})


def load_table(
    train_dir: Path, table: str, columns: dict[str, list[str]], decision_days: pd.Series
) -> pd.DataFrame:
    """Une ligne par dossier, colonnes nommees comme dans le contrat."""
    source = SOURCES[table]
    parts = [
        _aggregate_file(path, columns, source.one_row_per_case)
        for path in source_files(train_dir, table)
    ]
    df = pd.concat(parts)
    if not df.index.is_unique:
        raise ValueError(f"{table} : un meme dossier est reparti sur plusieurs fichiers")

    schema = pq.read_schema(source_files(train_dir, table)[0])
    df = df.reindex(decision_days.index)
    for column, aggs in columns.items():
        if column != "rows" and is_date(column, schema.field(column).type):
            for agg in aggs:
                df[f"{column}_{agg}"] -= decision_days.to_numpy()
    df = df[[f"{column}_{agg}" for column, aggs in columns.items() for agg in aggs]]
    return df.add_prefix(f"{table}_").astype("float32")


def _read_main_row(path: Path, columns: list[str]) -> pa.Table:
    """Ligne principale du dossier (num_group1 = 0 : demandeur, ou demande la plus recente)."""
    if "num_group1" not in pq.read_schema(path).names:
        return pq.read_table(path, columns=[KEY, *columns])
    return pq.read_table(path, columns=[KEY, *columns], filters=[("num_group1", "=", 0)])


def load_categories(
    train_dir: Path, table: str, vocabularies: dict[str, list[str]], case_ids: pd.Index
) -> pd.DataFrame:
    parts = [_read_main_row(p, list(vocabularies)) for p in source_files(train_dir, table)]
    raw = pa.concat_tables(parts, promote_options="permissive")
    encoded = {
        f"{table}_{name}_cat": encode_categories(raw[name], vocabulary)
        for name, vocabulary in vocabularies.items()
    }
    df = pd.DataFrame(encoded, index=pd.Index(raw[KEY].to_numpy(), name=KEY))
    if not df.index.is_unique:
        raise ValueError(f"{table} : plusieurs lignes principales pour un meme dossier")
    return df.reindex(case_ids)


def encode_categories(column: pa.ChunkedArray, vocabulary: list[str]) -> np.ndarray:
    """Code de la categorie dans le vocabulaire fige ; inconnue ou manquante = NaN."""
    codes = pd.Categorical(column.to_pandas(), categories=vocabulary).codes
    return np.where(codes < 0, np.nan, codes).astype("float32")


def load_tables(
    train_dir: Path, spec: dict[str, Any], decision_days: pd.Series
) -> list[pd.DataFrame]:
    """Toutes les features du contrat, alignees sur l'index (case_id) de `decision_days`."""
    frames = [
        load_table(train_dir, table, columns, decision_days)
        for table, columns in spec.get("tables", {}).items()
    ]
    frames += [
        load_categories(train_dir, table, vocabularies, decision_days.index)
        for table, vocabularies in spec.get("table_categories", {}).items()
    ]
    return frames


def candidate_tables(train_dir: Path) -> dict[str, Any]:
    """Toutes les features possibles des tables presentes, avant selection."""
    tables: dict[str, dict[str, list[str]]] = {}
    categories: dict[str, dict[str, list[str]]] = {}
    for table, source in SOURCES.items():
        files = source_files(train_dir, table)
        if not files:
            continue
        schemas = [pq.read_schema(path) for path in files]
        common = [n for n in schemas[0].names if all(n in s.names for s in schemas)]
        aggs = ["value"] if source.one_row_per_case else AGGREGATIONS

        columns: dict[str, list[str]] = {}
        texts: list[str] = []
        for name in common:
            dtype = schemas[0].field(name).type
            if name == KEY or name.startswith("num_group"):
                continue
            if source.columns is not None and name not in source.columns:
                continue
            if is_date(name, dtype) or (is_numeric(dtype) and not source.only_dates):
                columns[name] = list(aggs)
            elif source.categories and is_text(dtype):
                texts.append(name)
        if not source.one_row_per_case:
            columns["rows"] = ["count"]
        if columns:
            tables[table] = columns

        vocabularies: dict[str, list[str]] = {}
        for name in texts:
            values: set[str] = set()
            for path in files:
                values |= set(pc.unique(_read_main_row(path, [name])[name]).drop_null().to_pylist())
            if 2 <= len(values) <= MAX_CATEGORIES:
                vocabularies[name] = sorted(values)
        if vocabularies:
            categories[table] = vocabularies
    return {"tables": tables, "table_categories": categories}


def keep_features(spec: dict[str, Any], names: set[str]) -> dict[str, Any]:
    """Contrat reduit aux features demandees."""
    tables = {
        table: {
            column: kept
            for column, aggs in columns.items()
            if (kept := [a for a in aggs if f"{table}_{column}_{a}" in names])
        }
        for table, columns in spec.get("tables", {}).items()
    }
    categories = {
        table: {c: v for c, v in columns.items() if f"{table}_{c}_cat" in names}
        for table, columns in spec.get("table_categories", {}).items()
    }
    return {
        "version": spec["version"],
        "numeric": [c for c in spec["numeric"] if c in names],
        "categorical": {c: v for c, v in spec["categorical"].items() if c in names},
        "tables": {t: c for t, c in tables.items() if c},
        "table_categories": {t: c for t, c in categories.items() if c},
    }
