from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def find_train_parquet_dir(raw_root: Path) -> Path:
    candidates = [
        raw_root / "parquet_files" / "train",
        raw_root / "train",
        raw_root,
    ]
    for path in candidates:
        if (path / "train_base.parquet").exists():
            return path
    found = list(raw_root.rglob("train_base.parquet"))
    if not found:
        raise FileNotFoundError(f"train_base.parquet introuvable sous {raw_root}")
    return found[0].parent


def select_useful_columns(parquet_path: Path, max_missing_ratio: float = 0.80) -> list[str]:
    schema = pq.read_schema(parquet_path)
    all_cols = schema.names
    # Échantillon léger (premières 20 000 lignes max) pour estimer le taux de remplissage
    sample_df = pq.read_table(parquet_path, columns=all_cols).to_pandas()
    if len(sample_df) > 20_000:
        sample_df = sample_df.sample(n=20_000, random_state=42)

    keep_cols: list[str] = []
    for col in all_cols:
        if col in {"case_id", "target", "date_decision"}:
            keep_cols.append(col)
            continue
        missing_ratio = float(sample_df[col].isna().mean())
        if missing_ratio > max_missing_ratio:
            continue
        dtype = sample_df[col].dtype
        if pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_numeric_dtype(dtype):
            keep_cols.append(col)
        elif sample_df[col].nunique(dropna=True) <= 50:
            keep_cols.append(col)

    del sample_df
    gc.collect()
    return keep_cols


def compact_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if col in {"client_id", "event_timestamp", "default_payment_next_month"}:
            continue
        dtype = df[col].dtype
        if pd.api.types.is_bool_dtype(dtype):
            df[col] = df[col].astype("uint8")
        elif pd.api.types.is_integer_dtype(dtype):
            df[col] = pd.to_numeric(df[col], downcast="integer").astype("int32")
        elif pd.api.types.is_float_dtype(dtype):
            df[col] = df[col].astype("float32")
        elif pd.api.types.is_object_dtype(dtype) or isinstance(dtype, pd.CategoricalDtype):
            df[col] = df[col].astype("category")
    return df


def prepare_home_credit(
    raw_dir: Path = Path("data/raw/home_credit"),
    output_path: Path = Path("data/processed/home_credit_features.parquet"),
    max_missing_ratio: float = 0.80,
) -> pd.DataFrame:
    train_dir = find_train_parquet_dir(raw_dir)
    base_path = train_dir / "train_base.parquet"

    base_cols = [c for c in ["case_id", "date_decision", "MONTH", "WEEK_NUM", "target"] if c in pq.read_schema(base_path).names]
    df = pq.read_table(base_path, columns=base_cols).to_pandas()

    static_files = sorted(train_dir.glob("train_static_0_*.parquet"))
    for s_path in static_files:
        useful_cols = [c for c in select_useful_columns(s_path, max_missing_ratio=max_missing_ratio) if c != "target"]
        if "case_id" not in useful_cols:
            useful_cols = ["case_id"] + useful_cols
        s_df = pq.read_table(s_path, columns=useful_cols).to_pandas()
        s_df = compact_dtypes(s_df)
        df = df.merge(s_df, on="case_id", how="left")
        del s_df
        gc.collect()

    df["client_id"] = df["case_id"].astype("int64")
    if "date_decision" in df.columns:
        df["event_timestamp"] = pd.to_datetime(df["date_decision"], utc=True, errors="coerce")
        df["event_timestamp"] = df["event_timestamp"].fillna(pd.Timestamp("2020-01-01", tz="UTC"))
    else:
        df["event_timestamp"] = pd.Timestamp("2020-01-01", tz="UTC")

    df["default_payment_next_month"] = df["target"].astype("int32")

    drop_cols = [c for c in ["case_id", "date_decision", "target"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    # Encodage léger des colonnes catégorielles restantes en codes numériques pour compatibilité modèle
    cat_cols = df.select_dtypes(include=["category", "object"]).columns.tolist()
    for col in cat_cols:
        df[col] = df[col].astype("category").cat.codes.astype("int32")

    # Imputation médiane simple sur les colonnes numériques restantes
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in {"client_id", "default_payment_next_month"}]
    for col in num_cols:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
        median_val = df[col].median()
        df[col] = df[col].fillna(0.0 if pd.isna(median_val) else median_val)

    df = compact_dtypes(df)
    df["client_id"] = df["client_id"].astype("int64")
    df["default_payment_next_month"] = df["default_payment_next_month"].astype("int32")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False, compression="snappy")
    print(f"Sauvegarde terminee : {output_path} | lignes={len(df):,} | colonnes={df.shape[1]}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preparation memoire-safe de Home Credit")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/home_credit"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/home_credit_features.parquet"))
    parser.add_argument("--max-missing", type=float, default=0.80)
    args = parser.parse_args()
    prepare_home_credit(raw_dir=args.raw_dir, output_path=args.output, max_missing_ratio=args.max_missing)