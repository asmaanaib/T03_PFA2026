import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="MLOps T03 - Suivi d'avancement", layout="wide")

STATE_FILE = Path("data/processed/project_progress.json")
STATE_FILE.parent.mkdir(parents=True, exist_ok=True)

DEFAULT_STEPS = [
    {"step": "1. Donnees et features", "status": "Termine", "notes": "1.53M dossiers, 150 features"},
    {"step": "2. Feature Store Feast", "status": "Termine", "notes": "Entrainement et inference"},
    {
        "step": "3. Modele et registre MLflow",
        "status": "Termine",
        "notes": "Promotion avec validation humaine",
    },
    {"step": "4. API /predict", "status": "Termine", "notes": "Predictions journalisees"},
    {"step": "5. Notebook evaluation", "status": "Termine", "notes": "Evalue le champion"},
    {"step": "6. Derive, alerte, reentrainement", "status": "Termine", "notes": "Planifie dans Prefect"},
    {"step": "7. Docker Compose, CI, tests", "status": "Termine", "notes": ""},
    {"step": "8. Rapport, slides, demonstration", "status": "A faire", "notes": ""},
]

# Decoupage temporel (20 % les plus recents en test).
DEFAULT_RUNS = [
    {
        "Run": "Regression logistique (131 features)",
        "ROC-AUC": 0.7622,
        "PR-AUC": 0.0920,
        "Recall@0.50": 0.7180,
        "Precision@0.50": 0.0597,
        "F1@0.50": 0.1103,
    },
    {
        "Run": "XGBoost 400 arbres (131 features)",
        "ROC-AUC": 0.8017,
        "PR-AUC": 0.1400,
        "Recall@0.50": 0.7628,
        "Precision@0.50": 0.0654,
        "F1@0.50": 0.1205,
    },
    {
        "Run": "XGBoost final (150 features, seuil 0.122)",
        "ROC-AUC": 0.8541,
        "PR-AUC": 0.1893,
        "Recall@0.50": None,
        "Precision@0.50": None,
        "F1@0.50": None,
    },
]
DEFAULT_NOTE = "Preparer le rapport et la demonstration."

if STATE_FILE.exists():
    saved = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    steps_data = saved.get("steps", DEFAULT_STEPS)
    runs_data = saved.get("runs", DEFAULT_RUNS)
    pause_note = saved.get("pause_note", DEFAULT_NOTE)
else:
    steps_data = DEFAULT_STEPS
    runs_data = DEFAULT_RUNS
    pause_note = DEFAULT_NOTE

st.title("mlops-t03-platform — Suivi d'avancement")
st.info(f"**Point de reprise noté :** {pause_note}")

df_steps = pd.DataFrame(steps_data)
done_count = int((df_steps["status"] == "Termine").sum())
st.progress(done_count / max(len(df_steps), 1), text=f"Etapes terminees : {done_count} / {len(df_steps)}")

col1, col2 = st.columns([1.3, 1])

with col1:
    st.subheader("Etapes du projet")
    edited_steps = st.data_editor(
        df_steps,
        column_config={
            "status": st.column_config.SelectboxColumn(
                "Etat",
                options=["A faire", "En cours", "En pause", "Termine"],
                required=True,
            )
        },
        use_container_width=True,
        num_rows="dynamic",
        key="steps_editor",
    )

with col2:
    st.subheader("Historique des runs")
    df_runs = pd.DataFrame(runs_data)
    edited_runs = st.data_editor(
        df_runs,
        use_container_width=True,
        num_rows="dynamic",
        key="runs_editor",
    )

pause_note_input = st.text_input("Note de pause / reprise", value=pause_note)

if st.button("Sauvegarder l'avancement"):
    payload = {
        "steps": edited_steps.to_dict(orient="records"),
        "runs": edited_runs.to_dict(orient="records"),
        "pause_note": pause_note_input,
    }
    STATE_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    st.success(f"Avancement sauvegarde dans {STATE_FILE}")
