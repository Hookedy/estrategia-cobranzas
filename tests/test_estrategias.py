import pandas as pd
import pytest

from cobranzas.estrategias import PLAYBOOK, SUPUESTOS_DEFAULT, simular_impacto
from cobranzas.segmentacion import SEGMENTOS

CLAVES_PLAYBOOK = {"canal", "momento", "tono", "oferta", "prioridad"}
CLAVES_SUPUESTOS = {"tasa_contacto", "tasa_recupero", "recupero_base", "costo_por_cliente"}


def test_playbook_completo():
    assert list(PLAYBOOK) == SEGMENTOS
    assert list(SUPUESTOS_DEFAULT) == SEGMENTOS
    for seg in SEGMENTOS:
        assert set(PLAYBOOK[seg]) == CLAVES_PLAYBOOK
        assert set(SUPUESTOS_DEFAULT[seg]) == CLAVES_SUPUESTOS
        s = SUPUESTOS_DEFAULT[seg]
        assert 0 <= s["tasa_contacto"] <= 1 and 0 <= s["tasa_recupero"] <= 1
        assert 0 <= s["recupero_base"] <= 1 and s["costo_por_cliente"] >= 0


def test_simulador_a_mano():
    cartera = pd.DataFrame({
        "segmento": ["Tardía", "Tardía"],
        "saldo_m1": [1000, -200],
        "prob_mora": [0.5, 0.9],
    })
    supuestos = {"Tardía": {"tasa_contacto": 0.5, "tasa_recupero": 0.4,
                            "recupero_base": 0.1, "costo_por_cliente": 10}}
    fila = simular_impacto(cartera, supuestos).set_index("segmento").loc["Tardía"]
    assert fila["clientes"] == 2
    assert fila["saldo_expuesto"] == pytest.approx(1000)
    assert fila["saldo_en_riesgo"] == pytest.approx(500)
    assert fila["recupero_estrategia"] == pytest.approx(100)
    assert fila["recupero_base"] == pytest.approx(50)
    assert fila["costo"] == pytest.approx(20)
    assert fila["beneficio_neto"] == pytest.approx(30)


def test_simulador_columnas_y_orden():
    cartera = pd.DataFrame({
        "segmento": ["Tardía", "Al día - bajo riesgo"],
        "saldo_m1": [1000, 500],
        "prob_mora": [0.5, 0.1],
    })
    res = simular_impacto(cartera)
    assert list(res.columns) == ["segmento", "clientes", "saldo_expuesto", "saldo_en_riesgo",
                                 "recupero_base", "recupero_estrategia", "costo", "beneficio_neto"]
    assert res["segmento"].tolist() == ["Al día - bajo riesgo", "Tardía"]
