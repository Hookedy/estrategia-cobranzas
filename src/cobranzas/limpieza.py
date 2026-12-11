"""Carga y limpieza de la cartera cruda (formato UCI / Kaggle)."""
from pathlib import Path

import pandas as pd

OBJETIVO_UCI = "default payment next month"
_VARIANTES_OBJETIVO = {"default.payment.next.month": OBJETIVO_UCI}


def cargar_crudo(ruta: Path) -> pd.DataFrame:
    """Lee el CSV crudo y unifica el nombre de la columna objetivo."""
    return pd.read_csv(ruta).rename(columns=_VARIANTES_OBJETIVO)
