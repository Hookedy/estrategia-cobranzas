import numpy as np
import pandas as pd
import pytest

from cobranzas.limpieza import limpiar
from conftest import generar_crudo_sintetico
from cobranzas.modelo import (
    VARIABLES_MODELO, asignar_banda, entrenar_y_evaluar, gini, ks_estadistico,
)
from cobranzas.variables import agregar_variables


def test_ks_separacion_perfecta():
    assert ks_estadistico(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)


def test_ks_sin_separacion():
    assert ks_estadistico(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.0)


def test_gini():
    assert gini(0.75) == pytest.approx(0.5)


def test_bandas_quintiles():
    prob = pd.Series(np.random.default_rng(1).random(1000))
    bandas = asignar_banda(prob)
    assert bandas.value_counts().to_dict() == {b: 200 for b in "ABCDE"}
    assert prob[bandas == "A"].mean() < prob[bandas == "E"].mean()


def test_variables_excluyen_atributos_protegidos():
    assert "sexo" not in VARIABLES_MODELO
    assert "estado_civil" not in VARIABLES_MODELO
    assert "mora_siguiente_mes" not in VARIABLES_MODELO


@pytest.fixture(scope="module")
def cartera_y_resultado():
    cartera = agregar_variables(limpiar(generar_crudo_sintetico())[0])
    return cartera, entrenar_y_evaluar(cartera)


def test_entrenar_sintetico(cartera_y_resultado):
    cartera, res = cartera_y_resultado
    assert res.metricas["lightgbm"]["auc"] > 0.7
    assert set(res.metricas) == {"logistica", "lightgbm"}
    assert set(res.metricas["logistica"]) == {"auc", "gini", "ks"}
    assert res.modelo_elegido in res.metricas
    assert res.prob_oof.index.equals(cartera.index)
    assert res.prob_oof.between(0, 1).all()
    assert len(res.deciles) == 10
    assert res.deciles.iloc[0]["tasa_mora"] > res.deciles.iloc[-1]["tasa_mora"]
    assert "sexo" not in res.importancias["variable"].tolist()
    assert res.importancias["importancia"].is_monotonic_decreasing
