import duckdb
import pandas as pd
import pytest

from cobranzas.base_datos import asegurar_base, conectar
from cobranzas.pipeline import TABLAS, ejecutar
from conftest import generar_crudo_sintetico


@pytest.fixture(scope="module")
def dir_procesados(tmp_path_factory):
    base = tmp_path_factory.mktemp("datos")
    ruta_crudo = base / "crudo.csv"
    generar_crudo_sintetico().to_csv(ruta_crudo, index=False)
    salida = base / "processed"
    ejecutar(ruta_crudo, salida)
    return salida


def test_pipeline_escribe_tablas(dir_procesados):
    assert set(TABLAS) == {"cartera", "roll_rates", "deciles_score", "importancia_variables",
                           "metricas_modelo", "reporte_limpieza", "playbook"}
    for t in TABLAS:
        assert (dir_procesados / f"{t}.parquet").exists()
    cartera = pd.read_parquet(dir_procesados / "cartera.parquet")
    for col in ["bucket_actual", "prob_mora", "banda_score", "segmento"]:
        assert cartera[col].notna().all()


def test_metricas_incluye_elegido(dir_procesados):
    m = pd.read_parquet(dir_procesados / "metricas_modelo.parquet")
    assert list(m.columns) == ["modelo", "metrica", "valor"]
    assert (m["metrica"] == "elegido").sum() == 1


def test_asegurar_base_desde_parquet(dir_procesados):
    ruta_db = dir_procesados / "cobranzas.duckdb"
    assert not ruta_db.exists()
    assert asegurar_base(dir_procesados) == ruta_db
    con = duckdb.connect(str(ruta_db), read_only=True)
    n = con.execute("SELECT count(*) FROM cartera").fetchone()[0]
    assert n == len(pd.read_parquet(dir_procesados / "cartera.parquet"))
    resumen = con.execute("SELECT * FROM v_resumen_segmentos").df()
    assert list(resumen.columns) == ["segmento", "clientes", "saldo_total",
                                     "tasa_mora_real", "prob_mora_media"]
    con.close()


def test_conexion_solo_lectura(dir_procesados):
    con = conectar(dir_procesados)
    with pytest.raises(duckdb.Error):
        con.execute("CREATE TABLE x (a INTEGER)")
    con.close()
