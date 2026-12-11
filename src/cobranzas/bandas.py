"""Bandas de score A-E (sin dependencias de entrenamiento, para que la app las use)."""
import pandas as pd

from cobranzas.constantes import BANDAS


def asignar_banda(prob: pd.Series) -> pd.Series:
    """Quintiles de probabilidad: A = 20 % de menor riesgo, E = 20 % de mayor riesgo."""
    return pd.qcut(prob.rank(method="first"), 5, labels=BANDAS).astype(str)
