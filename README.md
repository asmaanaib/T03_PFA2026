# Plateforme MLOps de bout en bout — Sujet T03 (EMSI 5IADM 2026-2027)

Prédiction du risque de défaut de paiement, de l'ingestion des données à la supervision de la dérive.
Données : [Home Credit - Credit Risk Model Stability](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability)
(Kaggle), 1,53 million de dossiers datés de 2019 à 2020.

## Fonctionnement

```mermaid
flowchart LR
    RAW[Fichiers Home Credit] --> ING[Validation et features<br/>Prefect]
    ING -- lignes invalides --> Q[(Quarantaine)]
    ING --> OFF[(Parquet)]
    OFF --> FEAST[Feast]
    FEAST -- jointure point-in-time --> TRAIN[Entraînement<br/>XGBoost]
    FEAST -- matérialisation --> ON[(Online Store SQLite)]
    TRAIN --> REG[MLflow<br/>challenger / champion]
    ON --> API[FastAPI /predict]
    REG --> API
    API --> LOG[(Journal des prédictions)]
    LOG --> DRIFT[Dérive<br/>Evidently]
    OFF --> DRIFT
    DRIFT -- alerte --> TRAIN
```

## Résultats

Test sur les 20 % de dossiers les plus récents, jamais utilisés pour les réglages :

| Modèle | ROC-AUC | PR-AUC | Rappel | Précision | Seuil |
|---|---|---|---|---|---|
| Régression logistique (baseline) | 0,799 | 0,115 | 0,849 | 0,053 | 0,50 |
| **XGBoost (champion)** | **0,854** | **0,189** | 0,488 | 0,153 | 0,122 |

Seuls 2,8 % de ces dossiers sont en défaut : un tirage au hasard aurait une précision de 0,028.

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/), Docker Desktop (16 Go de RAM conseillés) et les fichiers Kaggle.
Seul le dossier `parquet_files/train` est nécessaire, à placer ainsi :

```text
data/raw/home_credit/parquet_files/train/train_base.parquet, ...
```

Puis, depuis la racine du dépôt :

```powershell
uv sync
uv run python -m pipelines.data_flow      # validation, features, Online Store (quelques minutes)
uv run python -m pipelines.train_flow     # entraînement et promotion (environ 20 minutes)
```

## Démarrage de la plateforme

```powershell
docker compose up --build -d
uv run python -m pipelines.copy_champion --to http://localhost:5000
```

La seconde commande, à lancer une seule fois, copie le modèle entraîné sur le poste vers le MLflow de Docker.

| Service | Adresse |
|---|---|
| Console de scoring et API | http://localhost:8000 (Swagger : `/docs`) |
| MLflow | http://localhost:5000 |
| Prefect | http://localhost:4200 |
| Rapport de dérive | http://localhost:8050/data_drift_report.html |

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/predict -ContentType "application/json" -Body '{"client_id": 57458}'
```

Codes de réponse : `404` client absent de l'Online Store (7 derniers jours de données), `422` requête invalide,
`503` modèle ou Online Store indisponible, `401` mauvaise clé si `API_KEY` est définie dans `.env`.

Arrêt : `docker compose down` (ajouter `-v` efface aussi les modèles et l'historique Prefect).

## Exploitation

| Besoin | Commande |
|---|---|
| Mesurer la dérive | `uv run python -m monitoring.generate_drift_report` |
| Surveiller, alerter et réentraîner | `uv run python -m pipelines.monitoring_flow` |
| Valider le challenger en attente | `uv run python -m pipelines.promote` |
| Choisir de nouvelles features | `uv run python -m src.models.select_features --top 150` |

Pour agir sur le MLflow de Docker, définir d'abord `$env:MLFLOW_TRACKING_URI = "http://localhost:5000"`.

Prefect lance chaque lundi le pipeline de données (2 h) et la surveillance (5 h), en heure UTC.

- **Alerte** si au moins 30 % des features dérivent, ou si le PSI des scores atteint 0,2.
- **Réentraînement** : une alerte produit un `challenger`. Il ne devient `champion` qu'après validation humaine.
- **Promotion** : il faut dépasser la baseline et le champion actuel en ROC-AUC.
- **API** : une promotion est prise en compte en 60 secondes au plus, sans redémarrage.

## Tests

```powershell
uv run pytest -q          # tests unitaires et test de bout en bout sur données synthétiques
uv run ruff check .
```

La CI GitHub Actions exécute ces contrôles, puis construit et démarre la plateforme Docker.

## Organisation

```text
contracts/       règles sur les données, liste des features, schémas de l'API
src/             préparation des données, modèles, API
pipelines/       flows Prefect, promotion, planification
feature_store/   définitions Feast
monitoring/      rapport de dérive
notebooks/       évaluation du champion
docker/          images
tests/           unitaires et bout en bout
docs/            architecture initiale et benchmark
```

## Limites connues

- Le sexe du demandeur est exclu des features. L'équité du modèle selon l'âge n'a pas été étudiée.
- Les vrais défauts des clients scorés ne sont pas collectés : la performance en production n'est pas mesurée.
