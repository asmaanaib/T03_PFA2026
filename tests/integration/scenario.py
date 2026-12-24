"""Chaine complete sur des donnees synthetiques, lancee par test_end_to_end.py.

T03_STATE_ROOT doit designer un dossier temporaire : rien n'est ecrit dans le projet.
"""

import json
import shutil

import numpy as np
import pandas as pd

from src.config import FEAST_REPO, FEATURE_SPEC, PROJECT_ROOT, RAW_DIR, STATE_ROOT

N = 6000


def write_raw_data() -> None:
    train = RAW_DIR / "parquet_files" / "train"
    for directory in (train, FEAST_REPO / "data", FEATURE_SPEC.parent):
        directory.mkdir(parents=True, exist_ok=True)
    shutil.copy(PROJECT_ROOT / "feature_store" / "feature_store.yaml", FEAST_REPO)

    rng = np.random.default_rng(0)
    risk = rng.normal(size=N)
    dates = pd.date_range("2019-01-01", "2020-06-30", periods=N).strftime("%Y-%m-%d")
    # Risque eleve aux deux extremes : XGBoost le capte, pas la regression logistique.
    target = (np.abs(risk) + 0.5 * rng.normal(size=N) > 1.5).astype(int)
    base = pd.DataFrame({"case_id": range(N), "date_decision": dates, "target": target})
    base.loc[10, "target"] = 9  # ligne corrompue, attendue en quarantaine
    base.to_parquet(train / "train_base.parquet")

    static = pd.DataFrame(
        {
            "case_id": range(N),
            "annuity_780A": rng.uniform(10, 100, N),
            "credamount_770A": rng.uniform(100, 1000, N),
            "sign_1L": np.where(risk > 0, "pos", "neg"),
        }
    )
    static.iloc[: N // 2].to_parquet(train / "train_static_0_0.parquet")
    static.iloc[N // 2 :].to_parquet(train / "train_static_0_1.parquet")
    pd.DataFrame({"case_id": range(N), "num_group1": 0, "income_1A": risk}).to_parquet(
        train / "train_person_1.parquet"
    )


def main() -> None:
    assert STATE_ROOT != PROJECT_ROOT, "T03_STATE_ROOT est obligatoire"
    write_raw_data()

    from pipelines.ingestion_flow import run_ingestion

    result = {"ingestion": run_ingestion()}

    # Importes apres l'ingestion : les definitions Feast lisent le contrat qu'elle genere.
    from fastapi.testclient import TestClient

    from pipelines.materialize_flow import run_materialize
    from pipelines.monitoring_flow import run_monitoring
    from pipelines.promote import promote_challenger
    from pipelines.train_flow import run_training_flow
    from src.api.main import app

    run_materialize(lookback_days=7)
    result["pending"] = run_training_flow(auto_promote=False, max_trees=60)["registry"]

    client = TestClient(app)
    result["ready_before_promotion"] = client.get("/ready").status_code
    result["promoted_version"] = promote_challenger()
    result["ready_after_promotion"] = client.get("/ready").status_code

    response = client.post("/predict", json={"client_id": N - 1})
    result["predict"] = {"status": response.status_code, **response.json()}
    result["old_client"] = client.post("/predict", json={"client_id": 0}).status_code
    result["monitoring"] = run_monitoring(retrain=False)
    (STATE_ROOT / "result.json").write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
