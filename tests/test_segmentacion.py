import pandas as pd
import pytest

from cobranzas.limpieza import limpiar
from cobranzas.modelo import asignar_banda
from cobranzas.segmentacion import SEGMENTOS, asignar_segmento, segmentar, umbral_saldo
from cobranzas.variables import agregar_variables

UMBRAL = 10_000


@pytest.mark.parametrize(
    "bucket,banda,saldo,esperado",
    [
        ("Al día", "A", 50_000, "Al día - bajo riesgo"),
        ("Al día", "C", 500, "Al día - bajo riesgo"),
        ("Al día", "D", 500, "Al día - riesgo alto"),
        ("Al día", "E", 50_000, "Al día - riesgo alto"),
        ("1-30", "A", 5_000, "Temprana - saldo bajo"),
        ("1-30", "E", 20_000, "Temprana - saldo alto"),
        ("1-30", "C", UMBRAL, "Temprana - saldo alto"),
        ("31-60", "B", 5_000, "Media - recuperable"),
        ("61-90", "C", 90_000, "Media - recuperable"),
        ("31-60", "D", 5_000, "Media - riesgo alto"),
        ("61-90", "E", 90_000, "Media - riesgo alto"),
        ("90+", "A", 100, "Tardía"),
        ("90+", "E", 90_000, "Tardía"),
    ],
)
def test_casos_segmento(bucket, banda, saldo, esperado):
    assert asignar_segmento(bucket, banda, saldo, UMBRAL) == esperado


def test_umbral_saldo_ignora_saldos_no_positivos():
    cartera = pd.DataFrame({"saldo_m1": [-500, 0, 100, 200, 300]})
    assert umbral_saldo(cartera) == 200


def test_segmentar_sin_nulos(crudo_sintetico):
    cartera = agregar_variables(limpiar(crudo_sintetico)[0])
    cartera["prob_mora"] = cartera["estado_m1"].rank(pct=True)
    cartera["banda_score"] = asignar_banda(cartera["prob_mora"])
    seg = segmentar(cartera)
    assert seg.notna().all()
    assert set(seg.unique()) <= set(SEGMENTOS)
    assert seg.index.equals(cartera.index)


def test_bucket_desconocido_falla_explicito():
    with pytest.raises(ValueError, match="Bucket"):
        asignar_segmento("120+", "A", 100, UMBRAL)


def test_mora_media_se_separa_con_score_relativo_a_la_etapa():
    # En la escala global casi todos los clientes en 31-90 días son banda E;
    # la segmentación debe reescalar el riesgo dentro de la etapa.
    n = 100
    cartera = pd.DataFrame({
        "bucket_actual": ["31-60"] * n,
        "banda_score": ["E"] * n,
        "prob_mora": [i / n for i in range(n)],
        "saldo_m1": [1000] * n,
    })
    seg = segmentar(cartera)
    assert (seg == "Media - riesgo alto").sum() == 40  # quintiles D-E de la etapa
    assert (seg == "Media - recuperable").sum() == 60
    assert seg[cartera["prob_mora"].idxmax()] == "Media - riesgo alto"
