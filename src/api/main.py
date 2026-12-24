"""API de scoring (RF-05) : /health, /ready, /predict et console HTML."""

import os
import secrets
import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse

from contracts.schemas import PredictRequest, PredictResponse
from src.api import scoring
from src.config import CHAMPION_ALIAS, REGISTERED_MODEL_NAME

app = FastAPI(
    title="MLOps T03 - API de Scoring Credit",
    description="API REST de prediction de defaut de paiement (RF-05).",
    version="1.1.0",
)


def check_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Exige X-API-Key seulement si la variable API_KEY est definie."""
    expected = os.getenv("API_KEY", "")
    if expected and not secrets.compare_digest((x_api_key or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Cle API invalide")


@app.get("/health", tags=["Monitoring"])
def health() -> dict[str, str]:
    """Le processus repond."""
    return {"status": "ok", "service": "mlops-t03-api"}


@app.get("/ready", tags=["Monitoring"])
def ready() -> dict[str, Any]:
    """L'API peut predire : champion charge et Online Store lisible (sinon 503)."""
    try:
        champion = scoring.load_champion()
        scoring.fetch_features(0)
    except scoring.ServiceUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"ready": True, "model_version": champion.version, "threshold": champion.threshold}


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Prediction"],
    dependencies=[Depends(check_api_key)],
)
def predict(payload: PredictRequest) -> PredictResponse:
    try:
        champion = scoring.load_champion()
        features = scoring.fetch_features(payload.client_id)
    except scoring.ServiceUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if features is None:
        raise HTTPException(status_code=404, detail=f"Client {payload.client_id} absent de l'Online Store")

    probability = scoring.score(champion.model, features)
    threshold = champion.threshold if payload.threshold is None else payload.threshold
    response = PredictResponse(
        request_id=str(uuid.uuid4()),
        client_id=payload.client_id,
        default_probability=probability,
        default_prediction=int(probability >= threshold),
        threshold=threshold,
        model_name=REGISTERED_MODEL_NAME,
        model_version=champion.version,
        model_alias=CHAMPION_ALIAS,
        timestamp=datetime.now(UTC),
    )
    scoring.log_prediction({**response.model_dump(mode="json"), "features": features})
    return response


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

    <div class="grid">
      <div class="card">
        <h3 style="margin-top:0">1. Simuler un scoring client</h3>
        <label for="clientId">Identifiant client (client_id)</label>
        <input id="clientId" type="number" min="0" value="" placeholder="Client present dans l'Online Store" />
        <label for="threshold">Seuil de decision (vide = seuil du modele)</label>
        <input id="threshold" type="number" step="0.01" min="0" max="1" />
        <label for="apiKey">Cle API (si exigee)</label>
        <input id="apiKey" type="password" autocomplete="off" />
        <button id="btnPredict" title="Envoie POST /predict avec client_id et threshold ; retourne probabilite, classe et version du modele.">
          Calculer le risque client
        </button>
        <p class="action-desc">
          <strong>Effet :</strong> appelle <code>POST /predict</code>, lit les features dans Feast, applique le modele champion et affiche la probabilite de defaut.
        </p>
        <div id="verdict" style="margin-top:12px"></div>
      </div>

      <div class="card">
        <h3 style="margin-top:0">2. Verifier l'etat & ouvrir les outils</h3>
        <div class="row">
          <button id="btnHealth" title="Envoie GET /ready pour verifier le service et le modele champion.">
            Verifier /ready
          </button>
          <a class="btn secondary" href="/docs" target="_blank" title="Ouvre Swagger UI dans un nouvel onglet pour inspecter le schema OpenAPI.">
            Ouvrir Swagger (/docs)
          </a>
        </div>
        <p class="action-desc">
          <strong>Verifier /ready :</strong> etat du service et du modele champion (<code>GET /ready</code>).<br/>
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
      <pre id="output">Clique sur "Calculer le risque client" ou "Verifier /ready" pour voir la reponse.</pre>
    </div>
  </div>

  <script>
    const out = document.getElementById("output");
    const verdict = document.getElementById("verdict");

    document.getElementById("btnHealth").addEventListener("click", async () => {
      out.textContent = "Verification en cours...";
      const res = await fetch("/ready");
      const data = await res.json();
      out.textContent = JSON.stringify(data, null, 2);
    });

    document.getElementById("btnPredict").addEventListener("click", async () => {
      const client_id = Number(document.getElementById("clientId").value || 0);
      const raw = document.getElementById("threshold").value;
      const threshold = raw === "" ? null : Number(raw);
      out.textContent = "Calcul du score en cours...";
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-API-Key": document.getElementById("apiKey").value },
        body: JSON.stringify({ client_id, threshold })
      });
      const data = await res.json();
      out.textContent = JSON.stringify(data, null, 2);
      if (!res.ok) {
        verdict.innerHTML = `<span class="badge b-bad">Erreur ${res.status}</span>`;
        return;
      }
      const isRisk = data.default_prediction === 1;
      verdict.innerHTML = `<span class="badge ${isRisk ? "b-bad" : "b-ok"}">${isRisk ? "RISQUE ELEVE (1)" : "RISQUE FAIBLE (0)"}</span> — proba ${(data.default_probability * 100).toFixed(2)}% (seuil ${(data.threshold * 100).toFixed(2)}%, modele v${data.model_version})`;
    });
  </script>
</body>
</html>"""
