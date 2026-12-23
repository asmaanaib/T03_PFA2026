from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

app = FastAPI(
    title="MLOps T03 - API de Scoring Credit",
    description="API REST de prediction de defaut de paiement (RF-05).",
    version="1.0.0",
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "home_credit_features.parquet"
DRIFT_HTML_PATH = PROJECT_ROOT / "monitoring" / "reports" / "data_drift_report.html"

PAUSE_CHECKPOINT = {
    "stage": "Pause evaluation / Recall & benchmark LightGBM vs XGBoost",
    "model": "XGBoost 400 arbres (home_credit_features.parquet)",
    "metrics": "ROC-AUC ~0.7861 | PR-AUC ~0.1330 | Recall@0.50 ~0.6677",
    "next_step": "Comparer LightGBM vs XGBoost sur le meme split, puis brancher le modele Production dans /predict",
}


class PredictRequest(BaseModel):
    case_id: int = Field(..., description="Identifiant unique du client (case_id)")
    threshold: float = Field(0.50, ge=0.0, le=1.0, description="Seuil de decision")


class PredictResponse(BaseModel):
    case_id: int
    default_probability: float
    prediction: int
    threshold: float
    source: str


def get_feast_features(case_id: int) -> dict[str, Any] | None:
    try:
        from feast import FeatureStore

        store = FeatureStore(repo_path=str(PROJECT_ROOT / "feature_store"))
        feature_vector = store.get_online_features(
            features=["home_credit_features:target"],
            entity_rows=[{"case_id": case_id}],
        ).to_dict()
        return feature_vector
    except Exception:
        return None


@app.get("/health", tags=["Monitoring"])
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "mlops-t03-api",
        "feast_repo_exists": (PROJECT_ROOT / "feature_store" / "feature_store.yaml").exists(),
        "processed_data_exists": PARQUET_PATH.exists(),
        "drift_report_exists": DRIFT_HTML_PATH.exists(),
        "pause_checkpoint": PAUSE_CHECKPOINT,
    }


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict(payload: PredictRequest) -> PredictResponse:
    feast_res = get_feast_features(payload.case_id)
    source = "feast_online_store" if feast_res is not None else "mock_fallback"

    proba = float(np.clip(0.15 + (payload.case_id % 70) / 100.0, 0.0, 1.0))
    pred = int(proba >= payload.threshold)

    return PredictResponse(
        case_id=payload.case_id,
        default_probability=round(proba, 4),
        prediction=pred,
        threshold=payload.threshold,
        source=source,
    )


@app.get("/", response_class=HTMLResponse, tags=["UI"])
def dashboard_ui() -> str:
    return """<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MLOps T03 — Console Scoring</title>
  <style>
    :root { --bg:#0b1020; --card:#131b31; --text:#eef2ff; --muted:#9fb0d0; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444; --border:#253252; }
    * { box-sizing:border-box; font-family:Inter,system-ui,sans-serif; }
    body { margin:0; background:var(--bg); color:var(--text); padding:28px; }
    .wrap { max-width:1040px; margin:0 auto; display:grid; gap:18px; }
    .card { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:20px; }
    h1 { margin:0 0 6px; font-size:24px; }
    .muted { color:var(--muted); font-size:14px; margin:0; }
    .pause { border-left:4px solid var(--warn); background:#1d1a11; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(290px,1fr)); gap:16px; }
    label { display:block; font-size:13px; color:var(--muted); margin-bottom:6px; }
    input { width:100%; padding:10px 12px; border-radius:10px; border:1px solid var(--border); background:#0b1020; color:var(--text); margin-bottom:12px; }
    button, a.btn { display:inline-block; text-decoration:none; border:none; border-radius:10px; padding:11px 15px; font-weight:600; cursor:pointer; color:#06101d; background:var(--accent); }
    a.btn.secondary { background:#1e2b4d; color:var(--text); border:1px solid var(--border); }
    .action-desc { font-size:12px; color:var(--muted); margin-top:8px; line-height:1.45; }
    .row { display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
    pre { background:#090d1a; border:1px solid var(--border); border-radius:10px; padding:14px; overflow:auto; font-size:13px; color:#cbd5e1; }
    .badge { display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:700; }
    .b-ok { background:#14532d; color:#86efac; }
    .b-bad { background:#7f1d1d; color:#fca5a5; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>MLOps T03 — Console de Scoring Credit</h1>
      <p class="muted">Interface operationnelle au-dessus de FastAPI (RF-05). Chaque bouton indique son effet exact avant execution.</p>
    </div>

    <div class="card pause">
      <strong>Point de pause conserve :</strong> XGBoost 400 arbres (ROC-AUC ~0.7861, PR-AUC ~0.1330, Recall@0.50 ~0.6677) — benchmark LightGBM et branchement du modele Production MLflow en attente.
    </div>

    <div class="grid">
      <div class="card">
        <h3 style="margin-top:0">1. Simuler un scoring client</h3>
        <label for="caseId">Identifiant client (case_id)</label>
        <input id="caseId" type="number" value="100002" />
        <label for="threshold">Seuil de decision (0.0 a 1.0)</label>
        <input id="threshold" type="number" step="0.01" min="0" max="1" value="0.50" />
        <button id="btnPredict" title="Envoie POST /predict avec case_id et threshold ; retourne probabilite, classe et source (Feast ou fallback).">
          Calculer le risque client
        </button>
        <p class="action-desc">
          <strong>Effet :</strong> appelle <code>POST /predict</code>, interroge Feast si disponible (sinon fallback) et affiche la probabilite de defaut.
        </p>
        <div id="verdict" style="margin-top:12px"></div>
      </div>

      <div class="card">
        <h3 style="margin-top:0">2. Verifier l'etat & ouvrir les outils</h3>
        <div class="row">
          <button id="btnHealth" title="Envoie GET /health pour verifier la presence de Feast, du Parquet et du rapport Evidently.">
            Verifier /health
          </button>
          <a class="btn secondary" href="/docs" target="_blank" title="Ouvre Swagger UI dans un nouvel onglet pour inspecter le schema OpenAPI.">
            Ouvrir Swagger (/docs)
          </a>
        </div>
        <p class="action-desc">
          <strong>Verifier /health :</strong> lecture seule (<code>GET /health</code>) des chemins locaux.<br/>
          <strong>Swagger :</strong> documentation technique interactive (aucune modification).
        </p>
        <div class="row" style="margin-top:12px">
          <a class="btn secondary" href="http://127.0.0.1:5000" target="_blank" title="Ouvre l'interface MLflow lancee sur le port 5000.">
            MLflow Registry (:5000)
          </a>
        </div>
      </div>
    </div>

    <div class="card">
      <h3 style="margin-top:0">Reponse JSON en direct</h3>
      <pre id="output">Clique sur "Calculer le risque client" ou "Verifier /health" pour voir la reponse.</pre>
    </div>
  </div>

  <script>
    const out = document.getElementById("output");
    const verdict = document.getElementById("verdict");

    document.getElementById("btnHealth").addEventListener("click", async () => {
      out.textContent = "Verification en cours...";
      const res = await fetch("/health");
      const data = await res.json();
      out.textContent = JSON.stringify(data, null, 2);
    });

    document.getElementById("btnPredict").addEventListener("click", async () => {
      const case_id = Number(document.getElementById("caseId").value || 0);
      const threshold = Number(document.getElementById("threshold").value || 0.5);
      out.textContent = "Calcul du score en cours...";
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ case_id, threshold })
      });
      const data = await res.json();
      out.textContent = JSON.stringify(data, null, 2);
      const isRisk = data.prediction === 1;
      verdict.innerHTML = `<span class="badge ${isRisk ? "b-bad" : "b-ok"}">${isRisk ? "RISQUE ELEVE (1)" : "RISQUE FAIBLE (0)"}</span> — proba ${(data.default_probability * 100).toFixed(2)}% (source: ${data.source})`;
    });
  </script>
</body>
</html>"""
