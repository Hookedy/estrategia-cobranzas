"""Descarga el dataset "Default of Credit Card Clients" desde el repositorio UCI.

Fuente: Yeh, I. C. & Lien, C. H. (2009). UCI Machine Learning Repository.
https://archive.ics.uci.edu/dataset/350  (licencia CC BY 4.0)

Alternativa manual: descargar `UCI_Credit_Card.csv` desde Kaggle
(uciml/default-of-credit-card-clients-dataset) y guardarlo como
data/raw/default_credit_card_clients.csv.

Uso:  python scripts/descargar_datos.py
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cobranzas.constantes import ARCHIVO_CRUDO, DIR_CRUDOS  # noqa: E402

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"


def main() -> None:
    DIR_CRUDOS.mkdir(parents=True, exist_ok=True)
    print(f"Descargando {URL} ...")
    with urllib.request.urlopen(URL, timeout=120) as resp:
        contenido = resp.read()
    with zipfile.ZipFile(io.BytesIO(contenido)) as zf:
        nombre_xls = next(n for n in zf.namelist() if n.lower().endswith(".xls"))
        with zf.open(nombre_xls) as f:
            df = pd.read_excel(io.BytesIO(f.read()), header=1)
    df.to_csv(ARCHIVO_CRUDO, index=False)
    print(f"Guardado {ARCHIVO_CRUDO} ({len(df):,} filas)")


if __name__ == "__main__":
    main()
