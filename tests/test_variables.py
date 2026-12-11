import numpy as np
import pandas as pd
import pytest

from cobranzas.limpieza import limpiar
from cobranzas.variables import agregar_variables, bucket_mora, matriz_roll_rates


@pytest.mark.parametrize(
    "estado,esperado",
    [(-2, "Al día"), (-1, "Al día"), (0, "Al día"), (1, "1-30"),
     (2, "31-60"), (3, "61-90"), (4, "90+"), (8, "90+")],
)
def test_bucket_mora(estado, esperado):
    assert bucket_mora(estado) == esperado


def _cartera_base(n: int, crudo_mini) -> pd.DataFrame:
    cartera, _ = limpiar(crudo_mini)
    return pd.concat([cartera.iloc[[0]]] * n, ignore_index=True)


def test_cobertura_saldo_cero_o_negativo(crudo_mini):
    df = _cartera_base(3, crudo_mini)
    df["saldo_m2"] = [0, -100, 1000]
    df["pago_m1"] = [50, 0, 2500]
    res = agregar_variables(df)
    assert res["cobertura_pago"].tolist() == [1.0, 1.0, 1.0]
    assert np.isfinite(res["cobertura_pago"]).all()


def test_cobertura_parcial(crudo_mini):
    df = _cartera_base(1, crudo_mini)
    df["saldo_m2"], df["pago_m1"] = [1000], [250]
    assert agregar_variables(df)["cobertura_pago"].iloc[0] == pytest.approx(0.25)


def test_meses_atraso(crudo_mini):
    df = _cartera_base(1, crudo_mini)
    for i, v in enumerate([2, 1, 0, -1, 1, -2], start=1):
        df[f"estado_m{i}"] = v
    res = agregar_variables(df).iloc[0]
    assert res["meses_atraso_6m"] == 3
    assert res["max_atraso_6m"] == 2
    assert res["bucket_actual"] == "31-60"


def test_agregar_variables_no_modifica_entrada(crudo_mini):
    df = _cartera_base(1, crudo_mini)
    columnas = list(df.columns)
    agregar_variables(df)
    assert list(df.columns) == columnas


def test_roll_rates_suman_uno(crudo_sintetico):
    cartera, _ = limpiar(crudo_sintetico)
    rr = matriz_roll_rates(cartera)
    assert list(rr.columns) == ["bucket_origen", "bucket_destino", "clientes", "tasa"]
    assert np.allclose(rr.groupby("bucket_origen")["tasa"].sum(), 1.0)


def test_roll_rates_un_cliente(crudo_mini):
    df = _cartera_base(1, crudo_mini)
    # m6..m1 = 0,1,2,3,4,4
    for mes, v in zip(range(6, 0, -1), [0, 1, 2, 3, 4, 4]):
        df[f"estado_m{mes}"] = v
    rr = matriz_roll_rates(df).set_index(["bucket_origen", "bucket_destino"])
    assert rr.loc[("1-30", "31-60"), "clientes"] == 1
    assert rr.loc[("90+", "90+"), "clientes"] == 1
    assert rr["clientes"].sum() == 5
