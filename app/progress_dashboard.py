import json
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="MLOps T03 - Suivi d'avancement", layout="wide")

STATE_FILE = Path("data/processed/project_progress.json")
STATE_FILE.parent.mkdir(parents=True, exist_ok=True)

DEFAULT_STEPS = [
    {"step": "1. Pipeline donnees & features (1.52M lignes, 272 cols)", "status": "Termine", "notes": "home_credit_features.parquet pret"},
    {"step": "2. Feature Store Feast", "status": "Termine", "notes": "Mis a jour pour 272 features"},
    {"step": "3. Baseline & XGBoost (200 -> 400 arbres)", "status": "Termine", "notes": "AUC ~0.7861, Recall@0.50 ~0.6677"},
    {"step": "4. Notebook evaluation (ROC, PR, seuils)", "status": "En pause", "notes": "Pause demandee pour creer l'interface de suivi"},
    {"step": "5. Features v2 (ratios metier & gestion des NaN)", "status": "A faire", "notes": "A reprendre apres l'interface"},
    {"step": "6. Ajustement modele & seuil final", "status": "A faire", "notes": "Apres v2 des features"},
]

DEFAULT_RUNS = [
    {"Run": "XGBoost 200 arbres", "ROC-AUC": 0.7780, "PR-AUC": 0.1267, "Recall@0.50": 0.6574, "Precision@0.50": None, "F1@0.50": None},
    {"Run": "XGBoost 400 arbres", "ROC-AUC": 0.7861, "PR-AUC": 0.1330, "Recall@0.50": 0.6677, "Precision@0.50": 0.0797, "F1@0.50": 0.1424},
]

if STATE_FILE.exists():
    saved = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    steps_data = saved.get("steps", DEFAULT_STEPS)
    runs_data = saved.get("runs", DEFAULT_RUNS)
    pause_note = saved.get("pause_note", "Pause sur l'evaluation / Recall apres le test 200 vs 400 arbres.")
else:
    steps_data = DEFAULT_STEPS
    runs_data = DEFAULT_RUNS
    pause_note = "Pause sur l'evaluation / Recall apres le test 200 vs 400 arbres."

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