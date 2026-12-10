"""Jeu UCI « Default of Credit Card Clients » : noms de colonnes et chargement.

Le fichier d'origine contient 30 000 clients taïwanais, observés d'avril à septembre 2005.
PAY_1 est le mois le plus récent (septembre), PAY_6 le plus ancien (avril). Idem pour
BILL_AMT1..6 et PAY_AMT1..6. La cible indique le défaut de paiement en octobre 2005.
"""

from pathlib import Path

import pandas as pd

ID = "client_id"
TARGET = "default"
PAY_COLS = [f"PAY_{i}" for i in range(1, 7)]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
STATIC_COLS = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
FEATURE_COLS = STATIC_COLS + PAY_COLS + BILL_COLS + PAY_AMT_COLS
EXPECTED_COLS = [ID, *FEATURE_COLS, TARGET]

RAW_CSV = Path("data/raw/uci_default_credit.csv")

# Ordre des colonnes dans le fichier UCI quand elles sont nommées X1..X23 puis Y
_POSITIONAL = FEATURE_COLS


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Met le fichier UCI sous une forme unique, quelle que soit sa présentation d'origine."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if "X1" in df.columns:  # présentation X1..X23, Y
        mapping = {f"X{i + 1}": name for i, name in enumerate(_POSITIONAL)}
        mapping["Y"] = TARGET
        df = df.rename(columns=mapping)

    renames = {
        "ID": ID,
        "PAY_0": "PAY_1",
        "default payment next month": TARGET,
        "default.payment.next.month": TARGET,
    }
    df = df.rename(columns={k: v for k, v in renames.items() if k in df.columns})

    if ID not in df.columns:
        df.insert(0, ID, range(1, len(df) + 1))
    df[ID] = "C-" + df[ID].astype(int).astype(str).str.zfill(5)

    missing = [c for c in EXPECTED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes après normalisation : {missing}")
    return df[EXPECTED_COLS]


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    """Charge le CSV normalisé produit par pipelines.download_uci."""
    return pd.read_csv(path)
