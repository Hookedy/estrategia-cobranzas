"""Carga y limpieza de la cartera cruda (formato UCI / Kaggle)."""
from pathlib import Path

import pandas as pd

OBJETIVO_UCI = "default payment next month"
_VARIANTES_OBJETIVO = {"default.payment.next.month": OBJETIVO_UCI}


def cargar_crudo(ruta: Path) -> pd.DataFrame:
    """Lee el CSV crudo y unifica el nombre de la columna objetivo."""
    return pd.read_csv(ruta).rename(columns=_VARIANTES_OBJETIVO)


_RENOMBRE = {
    "ID": "id_cliente",
    "LIMIT_BAL": "limite_credito",
    "SEX": "sexo",
    "EDUCATION": "educacion",
    "MARRIAGE": "estado_civil",
    "AGE": "edad",
    "PAY_0": "estado_m1",
    **{f"PAY_{i}": f"estado_m{i}" for i in range(2, 7)},
    **{f"BILL_AMT{i}": f"saldo_m{i}" for i in range(1, 7)},
    **{f"PAY_AMT{i}": f"pago_m{i}" for i in range(1, 7)},
    OBJETIVO_UCI: "mora_siguiente_mes",
}
_SEXO = {1: "hombre", 2: "mujer"}
_EDUCACION = {1: "posgrado", 2: "universidad", 3: "secundaria"}
_ESTADO_CIVIL = {1: "casado", 2: "soltero"}
COLS_SALDO = [f"saldo_m{i}" for i in range(1, 7)]


def limpiar(crudo: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aplica las reglas de limpieza en orden y devuelve (cartera, reporte).

    Cada regla queda registrada en el reporte con las filas que afectó,
    para que el proceso sea auditable.
    """
    df = crudo.rename(columns=_RENOMBRE)[list(_RENOMBRE.values())].copy()
    reporte = []

    def registrar(regla: str, filas: int, accion: str) -> None:
        reporte.append({"regla": regla, "filas_afectadas": int(filas), "accion": accion})

    duplicados = df["id_cliente"].duplicated()
    registrar("duplicados", duplicados.sum(), "eliminar")
    df = df[~duplicados]

    invalidos = ~df["edad"].between(18, 100) | (df["limite_credito"] <= 0)
    registrar("rango_invalido", invalidos.sum(), "eliminar (edad fuera de 18-100 o límite <= 0)")
    df = df[~invalidos].copy()

    edu_otros = ~df["educacion"].isin(_EDUCACION.keys())
    registrar("educacion_no_documentada", (edu_otros & (df["educacion"] != 4)).sum(),
              "recodificar 0/4/5/6 -> 'otros'")
    df["educacion"] = df["educacion"].map(_EDUCACION).fillna("otros")

    civil_otros = ~df["estado_civil"].isin(_ESTADO_CIVIL.keys())
    registrar("estado_civil_no_documentado", (civil_otros & (df["estado_civil"] != 3)).sum(),
              "recodificar 0/3 -> 'otros'")
    df["estado_civil"] = df["estado_civil"].map(_ESTADO_CIVIL).fillna("otros")

    df["sexo"] = df["sexo"].map(_SEXO)

    df["tiene_saldo_a_favor"] = (df[COLS_SALDO] < 0).any(axis=1)
    registrar("saldo_a_favor", df["tiene_saldo_a_favor"].sum(),
              "marcar (saldo negativo = saldo a favor del cliente), no eliminar")

    df["mora_siguiente_mes"] = df["mora_siguiente_mes"].astype("int64")
    return df.reset_index(drop=True), pd.DataFrame(reporte)
