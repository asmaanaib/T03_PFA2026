# Plateforme MLOps T03 (PFA EMSI 5IADM)

Prédiction du défaut de paiement sur **Home Credit** (Kaggle, 1,53 M de dossiers, 2019-2020).
Le dataset UCI est abandonné. Le projet est en français.

Asmaa travaille seule sur tous les lots depuis le 24/12/2026. Branche de travail : `Asmaa`, pas `main`.
Installation et exploitation : voir `README.md`.

## Architecture

```text
data/raw/home_credit -> ingestion_flow -> data/processed/home_credit_features.parquet
  Feast -> materialize_flow -> Online Store (SQLite) ----+
  Feast -> train_flow -> MLflow (challenger, champion) --+-> API /predict -> data/predictions/*.jsonl
  Parquet + prédictions -> monitoring_flow -> rapport, alerte, réentraînement d'un challenger
```

- `contracts/` : règles sur les données brutes, liste des 150 features, schémas de l'API
- `src/config.py` : tous les chemins et noms partagés
- `src/data/`, `src/models/`, `src/api/` : logique ; `pipelines/` : flows Prefect
- `feature_store/` : définitions Feast ; `monitoring/` : Evidently ; `app/` : suivi Streamlit

## Commandes (depuis la racine)

```powershell
uv sync                                       # dépendances
uv run python -m pipelines.data_flow          # validation + features + Online Store
uv run python -m pipelines.train_flow         # baseline + XGBoost + promotion (~20 min)
uv run python -m pipelines.promote            # valide le challenger en attente
uv run python -m pipelines.monitoring_flow    # dérive, alerte, réentraînement
uv run uvicorn src.api.main:app --port 8000   # API locale
docker compose up --build -d                  # plateforme complète
uv run python -m pipelines.copy_champion --to http://localhost:5000
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
uv run streamlit run app/progress_dashboard.py

uv run pytest -q
uv run ruff check . ; uv run ruff format .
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
- `T03_STATE_ROOT` déplace données et état local ; les tests s'en servent, ne jamais écrire dans le projet.
- XGBoost : ne pas lancer plusieurs entraînements en parallèle, ils se ralentissent fortement.
- Un modèle devient `champion` seulement si son AUC dépasse la baseline et le champion ; sinon `challenger`.
- Ne pas lire `.env`. Ne pas versionner `data/`, `mlruns/`, `mlflow.db`.

## État au 24/12/2026

Fait : ingestion avec quarantaine, Feast (entraînement et inférence), promotion avec validation humaine,
`/predict`, journal des prédictions, dérive avec alerte et réentraînement, planification Prefect,
Docker Compose, CI, tests unitaires et de bout en bout, README.

| Modèle (test = 20 % les plus récents) | ROC-AUC | PR-AUC | Rappel | Précision |
|---|---|---|---|---|
| Régression logistique, 150 features | 0,799 | 0,115 | 0,849 | 0,053 |
| XGBoost, anciennes 131 features | 0,802 | 0,140 | 0,763 | 0,065 |
| **XGBoost, 150 features** | **0,854** | **0,189** | 0,488 | 0,153 |

Réglage retenu sur la validation : 854 arbres, seuil de décision 0,122 (F1 maximal).
Les deux premières lignes sont mesurées au seuil 0,50 : rappel et précision ne s'y comparent pas directement.
Dérive entre entraînement et période récente : 64 features sur 144 (44 %), donc alerte (seuil 30 %) ;
les scores restent stables (PSI 0,08, seuil 0,2).

## Reste à faire

1. Pull Request de `Asmaa` vers `main`.
2. Mesurer la performance réelle quand les défauts sont connus (labels différés).
3. Rapport, slides et démonstration.
