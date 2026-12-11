"""Constantes compartidas: buckets de mora, bandas de score y rutas del proyecto."""
from pathlib import Path

BUCKETS = ["Al día", "1-30", "31-60", "61-90", "90+"]
BANDAS = ["A", "B", "C", "D", "E"]  # A = menor riesgo

RUTA_RAIZ = Path(__file__).resolve().parents[2]
DIR_CRUDOS = RUTA_RAIZ / "data" / "raw"
DIR_PROCESADOS = RUTA_RAIZ / "data" / "processed"
ARCHIVO_CRUDO = DIR_CRUDOS / "default_credit_card_clients.csv"
