# Plateforme MLOps T03 (PFA EMSI 5IADM)

Prédiction du défaut de paiement sur **Home Credit** (Kaggle, 1,53 M de dossiers, 2019-2020).
Le dataset UCI est abandonné. Le projet est en français.

Lots : 1 données et Feast (Asmaa), 2 entraînement et MLflow (Nacerallah), 3 API, Docker et dérive (Anass).

## Architecture

```text
data/raw/home_credit -> ingestion_flow -> data/processed/home_credit_features.parquet
  Parquet -> materialize_flow -> Online Store Feast (SQLite) --+
  Parquet -> train_flow -> MLflow (alias champion) ------------+-> API /predict -> data/predictions/*.jsonl
  Parquet + prédictions journalisées -> generate_drift_report -> monitoring/reports
```

- `contracts/` : règles sur les données brutes, liste des 150 features, schémas de l'API
- `src/config.py` : tous les chemins et noms partagés
- `src/data/`, `src/models/`, `src/api/` : logique ; `pipelines/` : flows Prefect
- `feature_store/` : définitions Feast ; `monitoring/` : Evidently ; `app/` : suivi Streamlit

## Commandes (depuis la racine)

```powershell
uv sync                                       # dépendances
uv run python -m pipelines.ingestion_flow     # validation + features (~1 min)
uv run python -m pipelines.materialize_flow   # Online Store, 7 derniers jours (~600 Mo)
uv run python -m pipelines.train_flow         # baseline + XGBoost + promotion (~20 min)
uv run uvicorn src.api.main:app --port 8000   # API ; à redémarrer après une promotion
uv run python -m monitoring.generate_drift_report [--source predictions]
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
uv run streamlit run app/progress_dashboard.py

uv run pytest -q
uv run ruff check .
```

Client de test présent dans l'Online Store : `57458`.

## Règles à respecter

- `train_static_0_*.parquet` sont des partitions : les empiler, jamais les joindre.
- Garder les NaN dans le Parquet ; l'imputation se fait dans le modèle (sinon fuite de données).
- Découper par date (`temporal_split`), jamais au hasard.
- Pour changer les features : `python -m src.models.select_features --top 150` (réécrit le contrat),
  puis relancer ingestion, matérialisation et entraînement.
- Régler le modèle et le seuil sur la validation (fin de la période d'entraînement), jamais sur le test.
- Ne pas utiliser le sexe du demandeur comme feature (`FORBIDDEN_FEATURES`).
- Un modèle devient `champion` seulement si son AUC dépasse la baseline et le champion ; sinon `challenger`.
- Ne pas lire `.env`. Ne pas versionner `data/`, `mlruns/`, `mlflow.db`.

## État au 24/12/2026

Fait : ingestion avec quarantaine, Feast, entraînement avec promotion, `/predict` réel, journal des
prédictions, rapport de dérive, tests unitaires.

| Modèle (test = 20 % les plus récents) | ROC-AUC | PR-AUC | Rappel | Précision |
|---|---|---|---|---|
| Régression logistique, 150 features | 0,799 | 0,115 | 0,849 | 0,053 |
| XGBoost, anciennes 131 features | 0,802 | 0,140 | 0,763 | 0,065 |
| **XGBoost, 150 features** | **0,854** | **0,189** | 0,488 | 0,153 |

Réglage retenu sur la validation : 854 arbres, seuil de décision 0,122 (F1 maximal).
Les deux premières lignes sont mesurées au seuil 0,50 : rappel et précision ne s'y comparent pas directement.
Dérive entre entraînement et période récente : 64 features sur 144 (44 %), seuil d'alerte 50 %.

## Reste à faire

1. Réconcilier Git : `main` local et `origin/main` (Compose, CI, README, API mock d'Anass) n'ont aucun
   ancêtre commun. Ne pas forcer le push. Les contrats d'API des deux branches diffèrent.
2. Docker Compose avec l'API réelle, et CI sur les tests de ce dépôt.
3. Exécuter le notebook d'évaluation après l'entraînement (il lit le champion dans MLflow).
4. Lire les jeux d'entraînement via Feast (`get_historical_features`, RF-02) ; aujourd'hui le Parquet
   est lu directement.
5. Planifier les flows Prefect, envoyer les alertes, déclencher le réentraînement.
6. Tests d'intégration de bout en bout, README, rapport.
