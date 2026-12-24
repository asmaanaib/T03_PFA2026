# Architecture Métier et Technique — Plateforme MLOps de Bout en Bout (Sujet T03) — v2

* **Établissement :** École Marocaine des Sciences de l'Ingénieur (EMSI) — Filière 5IADM (2026-2027)
* **Encadrant :** Pr. Nassim Bout
* **Trinôme :** Asmaa Naib (Lot 1), Nacerallah Majdoul (Lot 2), Anass Hameddine (Lot 3)
* **Méthodologie :** Scrumban (4 sprints de 2 séances) avec GitHub Flow
* **Cas d'usage :** Prédiction du défaut de paiement / de l'attrition client sur un jeu de données public structuré **disposant d'une dimension temporelle** (voir §1.3)

> **Écarts de la version réalisée (24/12/2026) :** ce document décrit la conception initiale. Le jeu de données est Home Credit et non UCI ; l'Online Store est SQLite et non Redis ; la validation repose sur `contracts/data_contract.yaml` et non Pandera ; la promotion compare la ROC-AUC. Prometheus, les tests de charge et la mesure de performance sur labels différés ne sont pas réalisés. Le `README.md` fait foi.

> **Changements par rapport à la v1 :** registre MLflow par *aliases* (`@champion` / `@challenger`) au lieu des *stages* dépréciés ; ajout d'un worker Prefect exécutant l'ETL et l'entraînement ; Redis comme Online Store par défaut ; préprocessing embarqué dans le modèle ; distinction *data drift* / *prediction drift* / *performance drift* avec labels différés ; validation de données outillée (Pandera) ; exigences non fonctionnelles chiffrées ; contrats d'interface enrichis ; section risques ; planning aligné sur les séances.

---

## 1. Architecture Métier (Vue Fonctionnelle et Processus)

L'architecture métier vise à combler l'écart entre l'expérimentation exploratoire (notebooks isolés) et l'exploitation industrielle, afin de **réduire par construction** le biais entraînement-inférence (*training-serving skew*), de garantir la reproductibilité et de détecter la dégradation silencieuse des performances en production.

### 1.1 Acteurs et Parties Prenantes

| Acteur / Rôle | Périmètre et Responsabilité Métier |
| :--- | :--- |
| **Systèmes Sources Opérationnels** | Fournissent les données brutes clients, contractuelles et transactionnelles (batch périodique). |
| **Data & Feature Engineer (Lot 1 — Asmaa Naib)** | Garantit la qualité, l'intégrité et la mise à disposition cohérente des variables (*Offline* et *Online*). |
| **ML Engineer (Lot 2 — Nacerallah Majdoul)** | Conçoit les modèles, assure la reproductibilité des expériences et applique la règle de promotion champion / challenger. |
| **MLOps / Platform Engineer (Lot 3 — Anass Hameddine)** | Expose le service de scoring, administre l'infrastructure conteneurisée et supervise la dérive en production. |
| **Validateur métier (rôle tenu par l'équipe en démo)** | Approuve la promotion d'un challenger en champion après réentraînement (validation humaine). |
| **Applications Métiers Consommatrices** | CRM ou outils de décision consommant la probabilité de risque pour déclencher des actions de rétention ou de recouvrement. |

### 1.2 Chaîne de Valeur et Flux Métier de Bout en Bout

```mermaid
flowchart LR
    A[1. Collecte & Qualité<br/>RF-01] --> B[2. Gouvernance des features<br/>RF-02]
    B --> C[3. Entraînement & Validation<br/>RF-03 / RF-04]
    C --> D[4. Scoring temps réel<br/>RF-05]
    D --> E[5. Supervision & Boucle<br/>RF-06]
    E -- alerte de dérive --> C
    L[Labels différés J+30] --> E
```

1. **Acquisition et Qualification des Données (`RF-01`) :** extraction des données sources et contrôle automatique du schéma, des types, des plages de valeurs et des valeurs manquantes via **Pandera**. Toute ligne invalide est isolée dans `data/quarantine/` avec le motif du rejet ; le flow échoue si le taux de rejet dépasse 5 %.
2. **Calcul et Gouvernance des Variables (`RF-02`) :** transformation des données validées en variables déclaratives (*Feature-as-Code*) dans Feast, avec un timestamp d'événement par ligne, servant à la fois l'entraînement historique et l'inférence unitaire.
3. **Cycle de Vie des Modèles (`RF-03`, `RF-04`) :** entraînement reproductible avec traçabilité complète (empreinte SHA-256 du dataset, commit Git, hyperparamètres, métriques) et promotion du challenger en champion **uniquement** s'il bat le champion actuel et la baseline sur un jeu de test gelé.
4. **Exposition Prédictive (`RF-05`) :** réception d'un identifiant client, récupération de ses features à jour dans l'Online Store, application du modèle champion et restitution de la probabilité et de la décision.
5. **Surveillance Continue et Réentraînement (`RF-06`) :** journalisation des prédictions, diagnostics périodiques de dérive, et quand les labels réels arrivent, mesure de la performance réelle. Une dérive déclenche une alerte et un réentraînement du challenger, **jamais une promotion automatique**.

### 1.3 Choix du Jeu de Données

Les *point-in-time joins* de Feast exigent un timestamp d'événement. Le jeu « Telco Customer Churn » n'en contient pas ; il est donc écarté comme jeu principal.

| Jeu de données | Volume | Dimension temporelle | Décision |
| :--- | :--- | :--- | :--- |
| **Default of Credit Card Clients (UCI)** | 30 000 clients | 6 mois d'historique de paiements et de factures → dépliage en snapshots mensuels | **Retenu** |
| Telco Customer Churn (IBM) | ~7 000 clients | Aucune (timestamps à synthétiser) | Repli, avec timestamps synthétiques documentés |

Le dépliage mensuel permet aussi de **simuler une production réaliste** : les derniers mois servent de flux de production pour tester la détection de dérive.

---

## 2. Architecture Technique (Vue Composants, Flux et Infrastructure)

La plateforme s'articule autour de **trois sous-systèmes découplés** communiquant via des contrats de données versionnés (`contracts/`) et démarrables par une commande unique (`docker compose up --build`, `RNF-01`).

### 2.1 Diagramme d'Architecture Globale

```mermaid
flowchart TB
    subgraph L1[Lot 1 — Data & Feature Store]
        SRC[(Sources brutes CSV)] --> ETL[Flow Prefect : ingestion + validation Pandera]
        ETL --> Q[(quarantine/)]
        ETL --> OFF[(Feast Offline Store<br/>Parquet)]
        OFF -- materialize-incremental --> ON[(Feast Online Store<br/>Redis)]
    end

    subgraph L2[Lot 2 — Entraînement & Registre]
        OFF -- point-in-time join --> TR[Flow Prefect : entraînement<br/>Pipeline sklearn + XGBoost]
        TR --> MLF[MLflow Tracking + Registry]
        MLF -- "@challenger → @champion<br/>(si meilleur + validation)" --> MLF
    end

    subgraph L3[Lot 3 — Serving & Monitoring]
        CLI[Client / CRM] -->|POST /predict| API[FastAPI + Pydantic]
        API -->|get_online_features| ON
        API -->|models:/churn_model@champion| MLF
        API --> LOG[(Logs d'inférence JSONL)]
        LOG --> MON[Flow Prefect : monitoring Evidently]
        LAB[(Labels différés)] --> MON
        MON --> REP[Rapports HTML/JSON]
        MON -- seuil dépassé --> ALERT[Alerte + réentraînement challenger]
    end

    ALERT --> TR
    PROM[Prometheus /metrics] -.-> API
```

Tous les flows (ETL, matérialisation, entraînement, monitoring) sont **exécutés par le worker Prefect** ; le serveur Prefect ne fait que l'orchestration, la planification et l'interface.

### 2.2 Séquence d'un Appel `/predict`

```mermaid
sequenceDiagram
    participant C as Client / CRM
    participant A as FastAPI
    participant R as Redis (Feast Online)
    participant M as Modèle champion (en mémoire)
    participant L as Logs JSONL
    C->>A: POST /predict {client_id}
    A->>A: Validation Pydantic + clé API
    A->>R: get_online_features(client_id)
    alt client inconnu ou features absentes
        A-->>C: 404 Not Found
    else features disponibles
        R-->>A: vecteur de features + timestamp
        A->>M: predict_proba(features)
        M-->>A: probabilité
        A->>L: request_id, features, version, proba, latence
        A-->>C: 200 PredictionResponse
    end
```

### 2.3 Spécification Technique par Module

#### Module 1 — Ingestion, Validation et Feature Store (Lot 1)
* **Orchestration :** **Prefect 3** — flows Python avec reprises (*retries*), timeouts, planification et journaux d'exécution. Exécution par le service `prefect-worker`.
* **Validation des données :** schémas **Pandera** versionnés dans `contracts/schemas/` (types, plages, nullabilité, unicité de `client_id` par date). Lignes invalides → `data/quarantine/` avec le motif du rejet.
* **Feature Store :** **Feast** en *Feature-as-Code* (`feature_store.yaml`, entités et *Feature Views* en Python) :
  * **Offline Store (Parquet) :** historique complet horodaté, *point-in-time joins* sans fuite de données pour le Lot 2.
  * **Online Store (Redis) :** dernières valeurs matérialisées (`feast materialize-incremental`) pour l'accès basse latence du Lot 3.
  * **Registre Feast :** fichier `registry.db` sur un volume partagé en lecture seule par l'API.

#### Module 2 — Entraînement, Suivi et Registre (Lot 2)
* **Modélisation :** extraction du jeu d'entraînement via `get_historical_features`, puis un **`sklearn.Pipeline` unique** (imputation, encodage, scaling et modèle) loggé comme un seul artefact MLflow. Le préprocessing voyage donc avec le modèle : c'est ce qui empêche le skew côté transformation.
* **Modèles :** baseline (Régression Logistique) puis modèle avancé (**XGBoost**). Découpage **temporel** train / validation / test ; jeu de test gelé et hashé.
* **Métriques :** `PR-AUC` (métrique principale, adaptée au déséquilibre des classes), `AUC-ROC`, `F1`, `Précision`, `Rappel`, **`Brier score`** (qualité de la probabilité consommée par le CRM). Le seuil de décision est choisi selon un coût métier (faux négatif vs faux positif) et loggé avec le modèle.
* **Tracking & Model Registry (MLflow 3) :**
  * Chaque run journalise l'empreinte SHA-256 du dataset, le commit Git, les hyperparamètres, les métriques, le seuil et la signature d'entrée/sortie.
  * Gouvernance par **aliases** (les *stages* sont dépréciés depuis MLflow 2.9) :
    * `@challenger` : dernier modèle candidat enregistré ;
    * `@champion` : modèle servi en production ;
    * tag `validation_status` : `pending` → `approved` / `rejected`.
  * **Règle de promotion (`RF-04`) :** le challenger devient champion si sa `PR-AUC` dépasse celle du champion d'au moins 0,01 **et** celle de la baseline, sans dégrader le `Brier score` de plus de 5 %, **et** après approbation (tag `approved`). Sinon : `rejected` et le champion reste en place.

#### Module 3 — Serving, Supervision de la Dérive et Plateforme (Lot 3)
* **API REST d'inférence (FastAPI + Pydantic v2) :**
  * Modèle chargé **une seule fois** au démarrage (`lifespan`) ; tâche de fond vérifiant toutes les 60 s si l'alias `@champion` pointe vers une nouvelle version et rechargement à chaud le cas échéant.
  * `GET /health` : *liveness* (processus vivant).
  * `GET /ready` : *readiness* (Redis joignable, modèle chargé, version servie).
  * `POST /predict` : score unitaire, `404` si client inconnu, `422` si requête invalide, `503` si dépendance indisponible.
  * `GET /metrics` : métriques Prometheus (nombre de requêtes, latence, erreurs) via `prometheus-fastapi-instrumentator`.
  * Authentification par en-tête `X-API-Key` ; documentation OpenAPI (Swagger) autogénérée.
* **Journalisation d'inférence :** une ligne JSONL par appel (append-only, sûr en concurrence) contenant `request_id`, `timestamp`, `client_id`, **vecteur de features réellement utilisé**, `feature_timestamp`, `model_version`, `probability`, `prediction`, `latency_ms`. Consolidation quotidienne en Parquet par le flow de monitoring.
* **Supervision de la dérive (Evidently ≥ 0.7, nouvelle API, version figée) :** trois niveaux, explicitement distingués :

| Niveau | Ce qui est comparé | Disponible | Méthode |
| :--- | :--- | :--- | :--- |
| **Data drift** | Distribution des features en production vs référence d'entraînement | Immédiatement | KS (numériques, petits échantillons), Wasserstein (numériques, grands échantillons), PSI / chi² (catégorielles) |
| **Prediction drift** | Distribution des probabilités prédites | Immédiatement | PSI sur les probabilités |
| **Performance drift** | PR-AUC / Brier sur les prédictions dont le label réel est connu | Avec retard (labels à J+30) | Jointure logs ↔ labels différés |

  * **Règles d'alerte :** alerte si **≥ 30 % des features** dérivent (p-value < 0,05 ou PSI > 0,2), si le PSI des prédictions dépasse 0,2, ou si la PR-AUC réelle baisse de plus de 10 % par rapport à la référence.
  * **Action :** une alerte déclenche un flow Prefect de réentraînement qui produit un **challenger** ; la promotion suit la règle `RF-04` (validation humaine incluse). Pas de promotion automatique sur la seule base du drift.
  * Rapports HTML/JSON horodatés servis sur le port 8050.
* **Conteneurisation & Intégration Continue (`RNF-01`, `RNF-02`) :**
  * `docker-compose.yml` multi-services sur images `python:3.11-slim`, avec `healthcheck` et `depends_on: condition: service_healthy`.
  * **GitHub Actions** sur chaque Pull Request : `ruff` (lint + format), tests unitaires `pytest`, build des images, puis test d'intégration de bout en bout (`docker compose up -d` → attente de `/ready` → appel `/predict` → vérification du schéma de réponse).
  * `pre-commit` local (ruff) et dépendances figées par lot (`requirements.txt` avec versions exactes).

---

## 3. Topologie Docker Compose et Réseau

Démarrage : `docker compose up --build` sur un réseau bridge isolé `mlops-network`.

| Service Docker | Image de base | Port | Rôle & Volumes |
| :--- | :--- | :--- | :--- |
| `prefect-server` | `prefecthq/prefect:3-python3.11` | `4200` | Orchestration, planification, interface (backend SQLite). |
| `prefect-worker` | `python:3.11-slim` (+ code des Lots 1 et 2) | — | Exécute ETL, validation, matérialisation, entraînement, monitoring. Volumes : `./data`, `./feature_repo`, `./logs`. |
| `redis` | `redis:7-alpine` | `6379` | Online Store Feast (avec limite mémoire `maxmemory 256mb`). |
| `mlflow-server` | `python:3.11-slim` | `5000` | Tracking + Registry, backend SQLite, artefacts servis par le serveur (`--serve-artifacts`, volume `./mlartifacts`). |
| `serving-api` | `python:3.11-slim` | `8000` | FastAPI (`/health`, `/ready`, `/predict`, `/metrics`). Volumes : `./feature_repo` (lecture seule), `./logs`. |
| `monitoring-reports` | `python:3.11-slim` | `8050` | Serveur statique des rapports Evidently HTML/JSON (`./reports`). |
| `prometheus` *(optionnel)* | `prom/prometheus` | `9090` | Collecte de `/metrics` ; désactivable via un *profile* Compose. |

> L'API récupère les artefacts via le serveur MLflow (artefacts proxifiés) : elle n'a pas besoin d'accéder directement au dossier d'artefacts.

---

## 4. Contrats d'Interface Inter-Lots

Versionnés dans `contracts/` et figés à la **Séance 3**. Toute modification passe par une Pull Request relue par les deux lots concernés.

| Interface | Producteur | Consommateur | Format & Validation |
| :--- | :--- | :--- | :--- |
| **Données validées** | Lot 1 (Prefect) | Lot 1 (Feast) | Parquet conforme au schéma Pandera `contracts/schemas/raw_v1.py`. |
| **Données d'entraînement** | Lot 1 (Feast Offline) | Lot 2 | DataFrame via *point-in-time join*, liste de features fixée dans `contracts/feature_list_v1.yaml`. |
| **Features temps réel** | Lot 1 (Feast Online) | Lot 3 (API) | Mêmes noms de features que ci-dessus, validées par le modèle Pydantic `FeatureVector`. |
| **Modèle de production** | Lot 2 (MLflow) | Lot 3 (API) | `models:/churn_model@champion`, signature MLflow obligatoire, seuil de décision en tag `decision_threshold`. |
| **Logs d'inférence** | Lot 3 (API) | Lot 3 (Monitoring) | JSONL `contracts/inference_log_v1.json` (JSON Schema). |
| **Alerte de dérive** | Lot 3 (Monitoring) | Lots 1 & 2 | JSON horodaté (type de dérive, features concernées, scores) + déclenchement du flow de réentraînement. |

### Exemple de Contrat d'API (Pydantic v2 — Lot 3)

```python
from datetime import datetime
from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    client_id: str = Field(..., min_length=1, description="Identifiant client dans l'Online Store Feast")


class PredictionResponse(BaseModel):
    request_id: str = Field(..., description="UUID de traçabilité, repris dans les logs")
    client_id: str
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    prediction: int = Field(..., ge=0, le=1, description="0 = Rétention, 1 = Risque de churn/défaut")
    threshold_used: float = Field(..., ge=0.0, le=1.0)
    model_name: str
    model_version: str
    model_alias: str = "champion"
    feature_timestamp: datetime = Field(..., description="Date de dernière matérialisation des features")
```

---

## 5. Exigences Non Fonctionnelles Chiffrées

| Exigence | Cible mesurable | Vérification |
| :--- | :--- | :--- |
| **RNF-01 Reproductibilité** | Stack complète démarrée en < 3 min sur un poste vierge avec `docker compose up --build` | Test CI + chronométrage en démo |
| **RNF-02 Qualité logicielle** | 0 erreur `ruff` ; couverture de tests ≥ 60 % sur `serving/` et `training/` | GitHub Actions |
| **RNF-03 Latence** | `/predict` p95 < 200 ms en local | Test de charge `locust` (50 utilisateurs) |
| **RNF-04 Sobriété** | Consommation RAM totale de la stack < 6 Go | `docker stats` |
| **RNF-05 Traçabilité** | 100 % des prédictions reliées à une version de modèle et à un hash de dataset | Contrôle sur les logs |
| **RNF-06 Sécurité minimale** | Endpoints de scoring protégés par clé API ; aucun secret dans le dépôt (`.env` ignoré) | Revue + `gitleaks` en CI |

---

## 6. Structure Cible du Dépôt Git

```text
mlops-t03-platform/
├── .github/workflows/ci.yml      # Lint, tests unitaires, build, test E2E
├── .pre-commit-config.yaml
├── .env.example                  # Variables d'environnement (sans secrets)
├── contracts/                    # Schémas Pandera, feature list, JSON Schemas, modèles Pydantic
├── data/                         # raw/ processed/ quarantine/ (ignoré par Git sauf échantillon)
├── feature_repo/                 # Lot 1 : feature_store.yaml, entities.py, features.py
├── pipelines/                    # Lot 1 : flows Prefect (ingestion, validation, matérialisation)
├── training/                     # Lot 2 : entraînement, évaluation, promotion champion/challenger
├── serving/                      # Lot 3 : application FastAPI
├── monitoring/                   # Lot 3 : flows Evidently, règles d'alerte, rapports
├── tests/                        # unit/ integration/ e2e/ load/
├── docs/                         # Architecture, benchmark, ADR (décisions d'architecture)
├── docker-compose.yml
├── Makefile                      # make up / make train / make demo / make drift-demo
└── README.md
```

---

## 7. Matrice de Traçabilité des Exigences

| Exigence | Domaine | Implémentation | Preuve de validation | Lot |
| :--- | :--- | :--- | :--- | :--- |
| **RF-01** | Ingestion & Qualité | Flow Prefect + schémas Pandera + quarantaine | Test : un CSV corrompu est mis en quarantaine | Lot 1 |
| **RF-02** | Feature Store | Feast Feature-as-Code (Parquet + Redis) | Test : features offline et online identiques pour un même client et une même date | Lot 1 |
| **RF-03** | Expérimentation | MLflow : hash dataset, commit, hyperparamètres, métriques, pipeline complet | Run MLflow consultable et rejouable | Lot 2 |
| **RF-04** | Registre | Aliases `@challenger` / `@champion` + règle de promotion + validation | Test : un modèle moins bon est rejeté | Lot 2 |
| **RF-05** | Serving | FastAPI `/health`, `/ready`, `/predict`, `/metrics` | Test E2E en CI + Swagger | Lot 3 |
| **RF-06** | Supervision | Evidently : data, prediction et performance drift + alertes | Démo : injection d'une dérive simulée → alerte → challenger | Lot 3 |
| **RNF-01 à 06** | Transverse | Voir §5 | Voir §5 | Tous (pilotage Lot 3) |

---

## 8. Risques et Mitigations

| Risque | Impact | Mitigation |
| :--- | :--- | :--- |
| Jeu de données sans timestamps exploitables | Point-in-time joins impossibles | Jeu UCI retenu (§1.3) ; repli documenté |
| Incompatibilité de versions (Evidently, MLflow, Feast) | Code cassé, tutoriels obsolètes | Versions figées dès la Séance 3, dépendances par service |
| RAM insuffisante sur les postes | Stack instable | Redis limité, Prometheus optionnel, objectif RNF-04 |
| Retard d'intégration entre lots | MVP incomplet à la Séance 6 | Contrats figés en Séance 3, *mocks* (faux modèle, fausses features) pour développer chaque lot en parallèle |
| Absence de dérive réelle pour la démo | RF-06 non démontrable | Script `make drift-demo` qui injecte une dérive contrôlée dans les données de production simulées |

---

## 9. Planning Aligné sur les Séances

| Sprint | Séances | Objectif du sprint | Livrable fiche T03 |
| :--- | :--- | :--- | :--- |
| **Sprint 1** | 1–2 | Cadrage, état de l'art, benchmark, architecture v2, backlog | Note de cadrage ; cahier des charges + architecture |
| **Sprint 2** | 3–4 | Squelette du dépôt, Compose, contrats figés, ETL + Feast, baseline MLflow, API branchée sur des *mocks* | Environnement opérationnel ; baseline mesurable |
| **Sprint 3** | 5–6 | XGBoost + promotion, API branchée sur Feast et MLflow réels, logs, premier rapport Evidently | Intégration ; **MVP de bout en bout** |
| **Sprint 4** | 7–8 | Boucle dérive → challenger, CI E2E, tests de charge, README, rapport, démo | Gel des fonctionnalités ; pré-soutenance |
