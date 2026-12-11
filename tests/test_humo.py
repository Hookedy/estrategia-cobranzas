from cobranzas.constantes import BANDAS, BUCKETS, DIR_PROCESADOS


def test_constantes():
    assert BUCKETS[0] == "Al día"
    assert len(BANDAS) == 5
    assert DIR_PROCESADOS.name == "processed"
