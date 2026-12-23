from pathlib import Path
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "home_credit_features.parquet"
OUT_DIR = PROJECT_ROOT / "monitoring" / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(DATA_PATH)
sample_cols = [c for c in df.columns if c not in ("target", "case_id")][:25]
df_sample = df[sample_cols].sample(n=min(5000, len(df)), random_state=42)

mid = len(df_sample) // 2
reference = df_sample.iloc[:mid]
current = df_sample.iloc[mid:]

report = Report(metrics=[DataDriftPreset()])
my_eval = report.run(reference_data=reference, current_data=current)

html_path = OUT_DIR / "data_drift_report.html"
json_path = OUT_DIR / "data_drift_report.json"
my_eval.save_html(str(html_path))

if hasattr(my_eval, "save_json"):
    my_eval.save_json(str(json_path))
else:
    json_path.write_text(my_eval.json(), encoding="utf-8")

print(f"Rapports generes : {html_path} et {json_path}")
