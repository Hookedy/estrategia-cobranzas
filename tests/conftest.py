"""Fixtures compartidas: carteras crudas en formato UCI."""
import numpy as np
import pandas as pd
import pytest

OBJETIVO_UCI = "default payment next month"
COLS_PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
COLS_BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
COLS_PAGO = [f"PAY_AMT{i}" for i in range(1, 7)]
COLUMNAS_CRUDAS = (
    ["ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
    + COLS_PAY + COLS_BILL + COLS_PAGO + [OBJETIVO_UCI]
)


def _fila(id_, educacion=2, estado_civil=1, edad=35, bill1=1000, objetivo=0):
    return (
        [id_, 50000, 2, educacion, estado_civil, edad]
        + [0, 0, 0, 0, 0, 0]
        + [bill1, 900, 800, 700, 600, 500]
        + [100, 100, 100, 100, 100, 100]
        + [objetivo]
    )


@pytest.fixture
def crudo_mini() -> pd.DataFrame:
    """6 filas con un problema de calidad conocido cada una."""
    filas = [
        _fila(1, educacion=0, estado_civil=0),  # códigos no documentados
        _fila(2, educacion=5),                  # educación no documentada
        _fila(3, bill1=-500),                   # saldo a favor
        _fila(1, educacion=0, estado_civil=0),  # duplicado del ID 1
        _fila(5, edad=150),                     # edad imposible
        _fila(6, objetivo=1),                   # normal
    ]
    return pd.DataFrame(filas, columns=COLUMNAS_CRUDAS)


def generar_crudo_sintetico(n: int = 2000, semilla: int = 0) -> pd.DataFrame:
    """Clientes sintéticos en formato UCI; la mora crece con PAY_0."""
    rng = np.random.default_rng(semilla)
    df = pd.DataFrame({
        "ID": np.arange(1, n + 1),
        "LIMIT_BAL": rng.choice([20000, 50000, 100000, 200000], n),
        "SEX": rng.integers(1, 3, n),
        "EDUCATION": rng.integers(1, 5, n),
        "MARRIAGE": rng.integers(1, 4, n),
        "AGE": rng.integers(21, 70, n),
    })
    for c in COLS_PAY:
        df[c] = rng.choice([-2, -1, 0, 1, 2, 3], n, p=[0.1, 0.2, 0.4, 0.15, 0.1, 0.05])
    for c in COLS_BILL:
        df[c] = rng.integers(-1000, 80000, n)
    for c in COLS_PAGO:
        df[c] = rng.integers(0, 10000, n)
    p = 1 / (1 + np.exp(-(-1.5 + 1.2 * df["PAY_0"])))
    df[OBJETIVO_UCI] = (rng.random(n) < p).astype(int)
    return df[COLUMNAS_CRUDAS]


@pytest.fixture
def crudo_sintetico() -> pd.DataFrame:
    return generar_crudo_sintetico()
