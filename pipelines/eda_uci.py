"""Exploration rapide du jeu UCI (tâche 1.1).

Usage (depuis la racine du dépôt) :  python -m pipelines.eda_uci
"""

import pandas as pd

from pipelines.uci import BILL_COLS, ID, PAY_COLS, TARGET, load_raw


def summarize(df: pd.DataFrame) -> dict:
    """Chiffres clés à connaître avant de construire les features."""
    return {
        "lignes": len(df),
        "clients_uniques": int(df[ID].nunique()),
        "valeurs_manquantes": int(df.isna().sum().sum()),
        "taux_defaut": round(float(df[TARGET].mean()), 4),
        "education_hors_doc": int((~df["EDUCATION"].isin([1, 2, 3, 4])).sum()),
        "marriage_hors_doc": int((~df["MARRIAGE"].isin([1, 2, 3])).sum()),
        "factures_negatives": int((df[BILL_COLS] < 0).sum().sum()),
        "retard_au_moins_1_mois_sept": round(float((df["PAY_1"] >= 1).mean()), 4),
        "age_min_max": [int(df["AGE"].min()), int(df["AGE"].max())],
        "limit_bal_mediane": float(df["LIMIT_BAL"].median()),
    }


def main() -> None:
    df = load_raw()
    print("=== Résumé ===")
    for key, value in summarize(df).items():
        print(f"{key:32s} {value}")

    print("\n=== Répartition de la cible ===")
    print(df[TARGET].value_counts().rename({0: "Pas de défaut (0)", 1: "Défaut (1)"}))

    for col in ["SEX", "EDUCATION", "MARRIAGE"]:
        print(f"\n=== {col} ===")
        print(df[col].value_counts().sort_index())

    print("\n=== PAY_1 (septembre) : -2 pas de conso, -1 payé, 0 renouvelable, 1+ mois de retard ===")
    print(df["PAY_1"].value_counts().sort_index())

    print("\n=== Taux de défaut selon PAY_1 ===")
    print(df.groupby("PAY_1")[TARGET].agg(["mean", "count"]).round(3))

    print("\n=== Corrélation des statuts PAY avec la cible ===")
    print(df[[*PAY_COLS, TARGET]].corr()[TARGET].drop(TARGET).round(3))


if __name__ == "__main__":
    main()
