"""Télécharge le jeu UCI et écrit un CSV normalisé dans data/raw/.

Usage (depuis la racine du dépôt) :  python -m pipelines.download_uci

Si le téléchargement automatique échoue, télécharger le fichier à la main depuis
https://archive.ics.uci.edu/dataset/350 et le déposer dans data/raw/ (.xls ou .xlsx),
puis relancer la commande.
"""

import io
import urllib.request
import zipfile

import pandas as pd

from pipelines.uci import RAW_CSV, normalize

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"


def find_excel() -> list:
    return sorted(RAW_CSV.parent.glob("*.xls*"))


def download() -> None:
    print(f"Téléchargement : {URL}")
    with urllib.request.urlopen(URL, timeout=60) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(RAW_CSV.parent)


def main() -> None:
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    if RAW_CSV.exists():
        print(f"{RAW_CSV} existe déjà : rien à faire.")
        return

    files = find_excel()
    if not files:
        download()
        files = find_excel()
    if not files:
        raise SystemExit("Aucun fichier .xls/.xlsx trouvé dans data/raw/ : voir l'en-tête du script.")

    # La 1re ligne du fichier UCI contient X1..X23, la 2e les vrais noms de colonnes
    raw = pd.read_excel(files[0], header=1)
    df = normalize(raw)
    df.to_csv(RAW_CSV, index=False)
    print(f"{len(df)} lignes écrites dans {RAW_CSV}")


if __name__ == "__main__":
    main()
