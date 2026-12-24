import json
import os
import subprocess
import sys

from src.config import PROJECT_ROOT


def test_pipeline_from_raw_data_to_prediction(tmp_path):
    env = {
        **os.environ,
        "T03_STATE_ROOT": str(tmp_path),
        "PREFECT_HOME": str(tmp_path / "prefect"),
        "MLFLOW_TRACKING_URI": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        "PYTHONPATH": str(PROJECT_ROOT),
        "PYTHONUTF8": "1",
    }
    env.pop("PREFECT_API_URL", None)
    # Dossier courant temporaire : MLflow y cree ses artefacts.
    process = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "tests" / "integration" / "scenario.py")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    assert process.returncode == 0, process.stderr[-3000:]
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))

    assert result["ingestion"]["rejected"] == 1
    # Sans validation humaine, aucun champion : l'API n'est pas prete.
    assert result["pending"]["status"] == "pending"
    assert result["ready_before_promotion"] == 503
    assert result["ready_after_promotion"] == 200
    assert result["predict"]["status"] == 200
    assert result["predict"]["model_version"] == result["promoted_version"]
    assert 0 <= result["predict"]["default_probability"] <= 1
    # Client 0 : hors de la fenetre materialisee.
    assert result["old_client"] == 404
    assert result["monitoring"]["source"] == "dataset"
    assert result["monitoring"]["prediction_psi"] is not None
