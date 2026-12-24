"""Rapport de derive Evidently (RF-06) : periode d'entrainement contre periode recente.

`--source dataset`     : dossiers posterieurs a la date de coupure (simule la production).
`--source predictions` : features journalisees par l'API.
`--source auto`        : predictions s'il y en a assez, sinon dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.api import scoring
from src.config import DRIFT_REPORT_DIR, FEATURES_PARQUET, PREDICTIONS_LOG
from src.models.train_baseline import get_feature_columns, temporal_cutoff

# Regles d'alerte de docs/architecture.md.
DRIFT_SHARE = 0.3
PREDICTION_PSI = 0.2
# Mesure sur Home Credit sans derive reelle : 100 lignes donnent 65 colonnes "derivees"
# sur 131, 300 lignes en donnent 12, et 1000 lignes aucune.
MIN_PREDICTIONS = 1000
SAMPLE_SIZE = 5000


def load_predictions(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Aucune prediction journalisee : {path}")
    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if len(records) < MIN_PREDICTIONS:
        raise ValueError(f"{len(records)} predictions journalisees, minimum {MIN_PREDICTIONS}")
    return pd.DataFrame([r["features"] for r in records])


def split_reference_current(
    df: pd.DataFrame, predictions: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reference = periode d'entrainement ; courant = predictions ou periode suivante."""
    columns = get_feature_columns(df)
    is_recent = df["event_timestamp"] >= temporal_cutoff(df["event_timestamp"])
    current = df[is_recent] if predictions is None else predictions
    return df.loc[~is_recent, columns], current[columns].astype("float32")


def population_stability_index(reference: np.ndarray, current: np.ndarray) -> float:
    """PSI sur les deciles de la reference ; au-dela de 0.2, le decalage est important."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))[1:-1]
    bins = len(edges) + 1
    expected = np.bincount(np.searchsorted(edges, reference, side="right"), minlength=bins)
    actual = np.bincount(np.searchsorted(edges, current, side="right"), minlength=bins)
    expected = np.clip(expected / len(reference), 1e-4, None)
    actual = np.clip(actual / len(current), 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def generate_report(
    reference: pd.DataFrame, current: pd.DataFrame, out_dir: Path, model: Any = None
) -> dict[str, Any]:
    """Ecrit les rapports HTML et JSON, et renvoie le resume avec l'alerte."""
    reference = reference.sample(n=min(SAMPLE_SIZE, len(reference)), random_state=42)
    current = current.sample(n=min(SAMPLE_SIZE, len(current)), random_state=42)
    # Evidently ne peut pas comparer une colonne vide d'un cote.
    usable = [c for c in reference if reference[c].notna().any() and current[c].notna().any()]
    result = Report(metrics=[DataDriftPreset(drift_share=DRIFT_SHARE)]).run(
        reference_data=reference[usable], current_data=current[usable]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    result.save_html(str(out_dir / "data_drift_report.html"))
    report = json.loads(result.json())

    psi = None
    if model is not None:
        columns = model.get_booster().feature_names
        scores = [model.predict_proba(d[columns])[:, 1] for d in (reference, current)]
        psi = population_stability_index(*scores)

    drifted = next(
        m["value"] for m in report["metrics"] if m["metric_name"].startswith("DriftedColumnsCount")
    )
    share = float(drifted["share"])
    summary: dict[str, Any] = {
        "columns_checked": len(usable),
        "columns_skipped": reference.shape[1] - len(usable),
        "drifted_columns": int(drifted["count"]),
        "drifted_share": share,
        "prediction_psi": psi,
        "alert": share >= DRIFT_SHARE or (psi is not None and psi >= PREDICTION_PSI),
    }
    (out_dir / "data_drift_report.json").write_text(
        json.dumps({"summary": summary, **report}, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def run_drift_report(source: str = "auto", out_dir: Path = DRIFT_REPORT_DIR) -> dict[str, Any]:
    predictions = None
    if source in ("auto", "predictions"):
        try:
            predictions = load_predictions(PREDICTIONS_LOG)
        except (FileNotFoundError, ValueError):
            if source == "predictions":
                raise
    try:
        model = scoring.load_champion().model
    except scoring.ServiceUnavailable:
        model = None  # la derive des features reste mesurable sans modele

    reference, current = split_reference_current(pd.read_parquet(FEATURES_PARQUET), predictions)
    summary = generate_report(reference, current, out_dir, model)
    return {"source": "dataset" if predictions is None else "predictions", **summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Rapport de derive Evidently")
    parser.add_argument("--source", choices=["auto", "dataset", "predictions"], default="auto")
    parser.add_argument("--out-dir", type=Path, default=DRIFT_REPORT_DIR)
    args = parser.parse_args()
    summary = run_drift_report(args.source, args.out_dir)
    print(json.dumps(summary, indent=2))
    if summary["alert"]:
        print("ALERTE : derive detectee, envisager un reentrainement.")


if __name__ == "__main__":
    main()
