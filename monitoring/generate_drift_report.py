"""Rapport de derive Evidently (RF-06) : periode d'entrainement contre periode recente.

`--source dataset`     : dossiers posterieurs a la date de coupure (simule la production).
`--source predictions` : features journalisees par l'API.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.config import DRIFT_REPORT_DIR, FEATURES_PARQUET, PREDICTIONS_LOG
from src.models.train_baseline import get_feature_columns, temporal_cutoff

DRIFT_SHARE = 0.5
# Mesure sur Home Credit sans derive reelle : 100 lignes donnent 65 colonnes "derivees"
# sur 131, 300 lignes en donnent 12, et 1000 lignes aucune.
MIN_PREDICTIONS = 1000


def load_predictions(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Aucune prediction journalisee : {path}")
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line)["features"] for line in f if line.strip()]
    if len(rows) < MIN_PREDICTIONS:
        raise ValueError(f"{len(rows)} predictions journalisees, minimum {MIN_PREDICTIONS}")
    return pd.DataFrame(rows)


def split_reference_current(
    df: pd.DataFrame, predictions: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reference = periode d'entrainement ; courant = predictions ou periode suivante."""
    columns = get_feature_columns(df)
    is_recent = df["event_timestamp"] >= temporal_cutoff(df["event_timestamp"])
    current = df[is_recent] if predictions is None else predictions
    return df.loc[~is_recent, columns], current[columns].astype("float32")


def generate_report(
    reference: pd.DataFrame, current: pd.DataFrame, out_dir: Path, sample_size: int = 5000
) -> dict[str, float | bool]:
    """Ecrit les rapports HTML et JSON, et renvoie le resume avec l'alerte."""
    reference = reference.sample(n=min(sample_size, len(reference)), random_state=42)
    current = current.sample(n=min(sample_size, len(current)), random_state=42)
    # Evidently ne peut pas comparer une colonne vide d'un cote.
    usable = [c for c in reference if reference[c].notna().any() and current[c].notna().any()]

    result = Report(metrics=[DataDriftPreset(drift_share=DRIFT_SHARE)]).run(
        reference_data=reference[usable], current_data=current[usable]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    result.save_html(str(out_dir / "data_drift_report.html"))
    report = json.loads(result.json())

    drifted = next(
        m["value"] for m in report["metrics"] if m["metric_name"].startswith("DriftedColumnsCount")
    )
    summary: dict[str, float | bool] = {
        "columns_checked": len(usable),
        "columns_skipped": reference.shape[1] - len(usable),
        "drifted_columns": int(drifted["count"]),
        "drifted_share": float(drifted["share"]),
        "alert": float(drifted["share"]) >= DRIFT_SHARE,
    }
    (out_dir / "data_drift_report.json").write_text(
        json.dumps({"summary": summary, **report}, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Rapport de derive Evidently")
    parser.add_argument("--source", choices=["dataset", "predictions"], default="dataset")
    parser.add_argument("--out-dir", type=Path, default=DRIFT_REPORT_DIR)
    args = parser.parse_args()

    predictions = load_predictions(PREDICTIONS_LOG) if args.source == "predictions" else None
    reference, current = split_reference_current(pd.read_parquet(FEATURES_PARQUET), predictions)
    summary = generate_report(reference, current, args.out_dir)
    print(json.dumps(summary, indent=2))
    if summary["alert"]:
        print("ALERTE : derive detectee, envisager un reentrainement.")


if __name__ == "__main__":
    main()
