from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import yaml
from prefect import flow, get_run_logger, task
from pydantic import ValidationError
from contracts.schemas import CreditRecordContract


@task(name="load-contract")
def load_contract(contract_path: str = "contracts/data_contract.yaml") -> dict[str, Any]:
    path = Path(contract_path)
    if not path.exists():
        raise FileNotFoundError(f"Contrat de données introuvable : {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@task(name="load-raw-csv")
def load_raw_csv(csv_path: str) -> pd.DataFrame:
    logger = get_run_logger()
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier brut introuvable : {path}")
    df = pd.read_csv(path)
    logger.info("Chargé %d lignes et %d colonnes depuis %s", len(df), len(df.columns), path)
    return df


@task(name="normalize-and-validate")
def normalize_and_validate(df: pd.DataFrame, contract: dict[str, Any]) -> pd.DataFrame:
    logger = get_run_logger()
    cleaned = df.copy()
    cleaned.columns = [
        col.strip().lower().replace(".", "_").replace(" ", "_")
        for col in cleaned.columns
    ]
    if "id" in cleaned.columns and "client_id" not in cleaned.columns:
        cleaned = cleaned.rename(columns={"id": "client_id"})

    required_cols = contract.get("required_raw_columns", [])
    missing_cols = [c for c in required_cols if c not in cleaned.columns]
    if missing_cols:
        raise ValueError(f"Colonnes obligatoires manquantes : {missing_cols}")

    ts_col = contract["dataset"]["timestamp_column"]
    if ts_col not in cleaned.columns:
        base_ts = datetime.now(timezone.utc).replace(microsecond=0)
        # Répartit légèrement les timestamps dans le passé pour tester les fenêtres Feast
        offsets = pd.to_timedelta(np.arange(len(cleaned)) % 72, unit="h")
        cleaned[ts_col] = pd.to_datetime(base_ts) - offsets
    else:
        cleaned[ts_col] = pd.to_datetime(cleaned[ts_col], utc=True)

    target_col = contract["dataset"].get("target_column")
    rules = contract.get("quality_rules", {})

    # Vérification globale des valeurs manquantes sur les colonnes requises
    null_counts = cleaned[required_cols].isna().sum()
    if null_counts.any():
        bad_cols = null_counts[null_counts > 0].to_dict()
        raise ValueError(f"Valeurs manquantes détectées sur colonnes requises : {bad_cols}")

    # Validation ligne à ligne via le schéma Pydantic
    records = cleaned.to_dict(orient="records")
    for idx, row in enumerate(records):
        try:
            CreditRecordContract(
                client_id=row["client_id"],
                limit_bal=row["limit_bal"],
                sex=row["sex"],
                education=row["education"],
                marriage=row["marriage"],
                age=row["age"],
                event_timestamp=row[ts_col],
                default_payment_next_month=(
                    row[target_col] if target_col and target_col in row and pd.notna(row[target_col]) else None
                ),
            )
        except ValidationError as exc:
            raise ValueError(f"Échec de validation schéma à la ligne {idx} : {exc}") from exc

    if "client_id_gt" in rules:
        cleaned = cleaned[cleaned["client_id"] > rules["client_id_gt"]]
    if "limit_bal_gt" in rules:
        cleaned = cleaned[cleaned["limit_bal"] > rules["limit_bal_gt"]]

    cleaned = cleaned.drop_duplicates(subset=["client_id"], keep="last").reset_index(drop=True)
    logger.info("Validation réussie : %d lignes conformes", len(cleaned))
    return cleaned


@task(name="compute-business-features")
def compute_business_features(df: pd.DataFrame) -> pd.DataFrame:
    logger = get_run_logger()
    feat = df.copy()

    bill_cols = [c for c in feat.columns if c.startswith("bill_amt")]
    pay_cols = [c for c in feat.columns if c.startswith("pay_amt")]
    delay_cols = [c for c in feat.columns if c.startswith("pay_") and not c.startswith("pay_amt")]

    feat["avg_bill_amt"] = feat[bill_cols].mean(axis=1).astype("float32") if bill_cols else np.float32(0.0)
    feat["avg_pay_amt"] = feat[pay_cols].mean(axis=1).astype("float32") if pay_cols else np.float32(0.0)

    denom = np.clip(np.abs(feat["avg_bill_amt"]), a_min=1.0, a_max=None)
    feat["pay_to_bill_ratio"] = (feat["avg_pay_amt"] / denom).astype("float32")

    if delay_cols:
        feat["max_delay_months"] = feat[delay_cols].max(axis=1).astype("int64")
        feat["late_months_count"] = (feat[delay_cols] > 0).sum(axis=1).astype("int64")
    else:
        feat["max_delay_months"] = np.int64(0)
        feat["late_months_count"] = np.int64(0)

    feat["limit_bal"] = feat["limit_bal"].astype("float32")
    feat["age"] = feat["age"].astype("int64")
    feat["client_id"] = feat["client_id"].astype("int64")

    logger.info("Variables métiers calculées : avg_bill_amt, avg_pay_amt, pay_to_bill_ratio, max_delay_months, late_months_count")
    return feat


@flow(name="lot1-ingestion-and-features")
def run_ingestion(
    raw_csv: str = "data/raw/UCI_Credit_Card.csv",
    contract_path: str = "contracts/data_contract.yaml",
    output_parquet: str = "data/processed/credit_features.parquet",
) -> str:
    contract = load_contract(contract_path)
    df_raw = load_raw_csv(raw_csv)
    df_valid = normalize_and_validate(df_raw, contract)
    df_features = compute_business_features(df_valid)

    out_path = Path(output_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_features.to_parquet(out_path, index=False)
    return str(out_path)


if __name__ == "__main__":
    run_ingestion()
