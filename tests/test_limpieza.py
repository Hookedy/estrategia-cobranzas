from cobranzas.limpieza import limpiar

COLUMNAS_LIMPIAS = (
    ["id_cliente", "limite_credito", "sexo", "educacion", "estado_civil", "edad"]
    + [f"estado_m{i}" for i in range(1, 7)]
    + [f"saldo_m{i}" for i in range(1, 7)]
    + [f"pago_m{i}" for i in range(1, 7)]
    + ["mora_siguiente_mes", "tiene_saldo_a_favor"]
)


def test_limpiar_elimina_duplicados_y_rangos(crudo_mini):
    cartera, _ = limpiar(crudo_mini)
    assert len(cartera) == 4
    assert cartera["id_cliente"].is_unique


def test_reporte_conteos(crudo_mini):
    _, reporte = limpiar(crudo_mini)
    conteos = reporte.set_index("regla")["filas_afectadas"].to_dict()
    assert conteos == {
        "duplicados": 1,
        "rango_invalido": 1,
        "educacion_no_documentada": 2,
        "estado_civil_no_documentado": 1,
        "saldo_a_favor": 1,
    }
    assert list(reporte.columns) == ["regla", "filas_afectadas", "accion"]


def test_columnas_contrato(crudo_mini):
    cartera, _ = limpiar(crudo_mini)
    assert list(cartera.columns) == COLUMNAS_LIMPIAS
    assert set(cartera["mora_siguiente_mes"].unique()) <= {0, 1}
    assert cartera["mora_siguiente_mes"].dtype.kind == "i"


def test_codigos_decodificados(crudo_mini):
    cartera, _ = limpiar(crudo_mini)
    cliente_1 = cartera.set_index("id_cliente").loc[1]
    assert cliente_1["educacion"] == "otros"
    assert cliente_1["estado_civil"] == "otros"
    assert cliente_1["sexo"] == "mujer"
    assert cartera.set_index("id_cliente").loc[3, "tiene_saldo_a_favor"]
    assert not cartera.set_index("id_cliente").loc[6, "tiene_saldo_a_favor"]
