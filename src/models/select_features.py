"""Selection des features : reecrit contracts/home_credit_features.yaml.

Le jeu de test n'est jamais lu : le classement se fait sur le debut de la periode
d'entrainement, et le nombre de features est juge sur la fin de cette meme periode.

    python -m src.models.select_features --top 150
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import FEATURE_SPEC
from src.data.home_credit_tables import all_feature_names, keep_features
from src.data.prepare_home_credit import load_yaml, prepare_home_credit, save_yaml
from src.models.train_baseline import TIMESTAMP_COLUMN, split_features_target, temporal_cutoff
from src.models.train_xgboost import build_xgboost_model

FIT_ROWS = 250_000
VALIDATION_ROWS = 150_000
# Le sexe du demandeur ne doit pas influencer une decision de credit.
FORBIDDEN_FEATURES = {"person_sex_738L_cat"}


def read_samples(parquet_path: Path, random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Echantillons (apprentissage, validation) tires de la periode d'entrainement."""
    dates = pq.read_table(parquet_path, columns=[TIMESTAMP_COLUMN]).to_pandas()[TIMESTAMP_COLUMN]
    train_dates = dates[dates < temporal_cutoff(dates)]
    is_validation = train_dates >= temporal_cutoff(train_dates)
    fit_rows, val_rows = train_dates[~is_validation], train_dates[is_validation]
    fit_index = fit_rows.sample(min(FIT_ROWS, len(fit_rows)), random_state=random_state).index
    val_index = val_rows.sample(min(VALIDATION_ROWS, len(val_rows)), random_state=random_state).index

    # Lecture par blocs : la table complete des candidates ne tient pas toujours en memoire.
    wanted = pd.Series(False, index=dates.index)
    wanted[fit_index.union(val_index)] = True
    batches, start = [], 0
    for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=100_000):
        mask = wanted.iloc[start : start + batch.num_rows].to_numpy()
        batches.append(batch.filter(pa.array(mask)))
        start += batch.num_rows
    df = pa.Table.from_batches(batches).to_pandas()
    df.index = wanted.index[wanted]
    return df.loc[fit_index.sort_values()], df.loc[val_index.sort_values()]


def select_features(candidates: Path, top: list[int]) -> tuple[list[str], pd.DataFrame]:
    """Classe les candidates par gain XGBoost et mesure plusieurs tailles de selection."""
    fit, validation = read_samples(candidates)
    x_fit, y_fit = split_features_target(fit)
    x_val, y_val = split_features_target(validation)
    x_fit = x_fit.drop(columns=FORBIDDEN_FEATURES, errors="ignore")
    del fit, validation

    ranking_model = build_xgboost_model(n_estimators=200).fit(x_fit, y_fit)
    gains = ranking_model.get_booster().get_score(importance_type="total_gain")
    ranking = sorted(gains, key=gains.get, reverse=True)

    scores = []
    for size in top:
        columns = ranking[:size]
        model = build_xgboost_model(n_estimators=200).fit(x_fit[columns], y_fit)
        proba = model.predict_proba(x_val[columns])[:, 1]
        scores.append(
            {
                "features": len(columns),
                "roc_auc": roc_auc_score(y_val, proba),
                "pr_auc": average_precision_score(y_val, proba),
            }
        )
        print(scores[-1], flush=True)
    return ranking, pd.DataFrame(scores)


def main() -> None:
    parser = argparse.ArgumentParser(description="Selection des features")
    parser.add_argument("--top", type=int, default=150, help="Nombre de features conservees")
    parser.add_argument("--compare", type=int, nargs="*", default=[], help="Autres tailles a mesurer")
    parser.add_argument("--output", type=Path, default=FEATURE_SPEC)
    parser.add_argument("--work-dir", type=Path, help="Reutilise les candidates deja calculees")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as temporary:
        work_dir = args.work_dir or Path(temporary)
        spec_path, candidates = work_dir / "cand.yaml", work_dir / "cand.parquet"
        if not candidates.exists():
            print(prepare_home_credit(output_path=candidates, spec_path=spec_path))
        ranking, _ = select_features(candidates, sorted({args.top, *args.compare}))
        spec = keep_features(load_yaml(spec_path), set(ranking[: args.top]))
        save_yaml(spec, args.output)
    print(f"{len(all_feature_names(spec))} features ecrites dans {args.output}")


if __name__ == "__main__":
    main()
