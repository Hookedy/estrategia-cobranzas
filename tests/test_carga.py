import pytest

from cobranzas.limpieza import cargar_crudo

OBJETIVO_UCI = "default payment next month"


@pytest.mark.parametrize("nombre_objetivo", [OBJETIVO_UCI, "default.payment.next.month"])
def test_cargar_variantes_uci_y_kaggle(crudo_mini, tmp_path, nombre_objetivo):
    ruta = tmp_path / "crudo.csv"
    crudo_mini.rename(columns={OBJETIVO_UCI: nombre_objetivo}).to_csv(ruta, index=False)

    df = cargar_crudo(ruta)

    assert OBJETIVO_UCI in df.columns
    assert "default.payment.next.month" not in df.columns
    assert len(df) == 6
