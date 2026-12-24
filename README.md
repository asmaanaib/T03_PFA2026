# Plateforme MLOps de bout en bout — Sujet T03 (EMSI 5IADM 2026-2027)

Prédiction du risque de défaut de paiement, de l'ingestion des données jusqu'à la supervision de la dérive en production.

| Lot | Responsable | Périmètre |
| :-- | :-- | :-- |
| 1 | Asmaa Naib | Ingestion, validation, Feature Store (Prefect, Pandera, Feast) |
| 2 | Nacerallah Majdoul | Entraînement, suivi, registre (scikit-learn, XGBoost, MLflow) |
| 3 | Anass Hameddine | Serving, monitoring, plateforme (FastAPI, Evidently, Docker, CI) |

Architecture : [`docs/architecture.md`](docs/architecture.md) — Benchmark : [`docs/benchmark.pdf`](docs/benchmark.pdf)

## État d'avancement

- [x] **Étape 0** — Socle : dépôt, Docker Compose (Prefect, Redis, MLflow, API), contrat d'API, CI
- [ ] Étape 1 — Données UCI, snapshots mensuels, validation Pandera, flow Prefect
- [ ] Étape 2 — Feature Store Feast (Parquet + Redis)
- [ ] Étape 3 — Baseline + tracking MLflow
- [ ] Étape 4 — XGBoost + promotion champion / challenger
- [ ] Étape 5 — API en mode live (Feast + MLflow)
- [ ] Étape 6 — Logs d'inférence + monitoring Evidently
- [ ] Étape 7 — Boucle de réentraînement, CI de bout en bout, tests de charge
- [ ] Étape 8 — Documentation finale, rapport, démo

## Démarrage rapide (Windows / PowerShell)

Prérequis : Docker Desktop démarré, Git, Python 3.11+.

```powershell
Copy-Item .env.example .env
docker compose up --build -d
docker compose ps
```

| Service | URL |
| :-- | :-- |
| API (Swagger) | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prefect | http://localhost:4200 |

Test rapide de l'API :

```powershell
Invoke-RestMethod http://localhost:8000/ready
Invoke-RestMethod -Method Post http://localhost:8000/predict -ContentType "application/json" -Body '{"client_id":"C-00042"}'
```

Arrêt : `docker compose down` (ajouter `-v` pour effacer aussi les volumes).

## Développement local

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pre-commit install
ruff check . ; pytest -q
```

## Organisation du dépôt

```text
contracts/      Contrats partagés entre lots (API, liste des features)
data/           raw / processed / quarantine (non versionnés)
docker/         Dockerfiles des services d'infrastructure
feature_repo/   Lot 1 — définitions Feast
pipelines/      Lot 1 — flows Prefect
training/       Lot 2 — entraînement et promotion
serving/        Lot 3 — API FastAPI
monitoring/     Lot 3 — Evidently et alertes
tests/          Tests unitaires et d'intégration
docs/           Architecture et benchmark
```

## Méthode de travail

Scrumban, 4 sprints de 2 séances, GitHub Flow.

- `main` contient le socle commun, validé par Pull Request.
- Chaque membre a sa branche (`anass`, `asmaa`, `nacerallah`) et construit l'intégralité du projet dessus.
- Les branches sont comparées et discutées ensemble avant de choisir ce qui va dans `main`.
- CI verte obligatoire avant tout merge sur `main`.
