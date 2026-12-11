"""Base analítica DuckDB construida a partir de las tablas Parquet del pipeline."""
from pathlib import Path

import duckdb

from cobranzas.constantes import DIR_PROCESADOS

NOMBRE_BASE = "cobranzas.duckdb"

_VISTA_SEGMENTOS = """
CREATE VIEW v_resumen_segmentos AS
SELECT segmento,
       count(*)                          AS clientes,
       sum(greatest(saldo_m1, 0))        AS saldo_total,
       avg(mora_siguiente_mes)           AS tasa_mora_real,
       avg(prob_mora)                    AS prob_mora_media
FROM cartera
GROUP BY segmento
"""


def asegurar_base(dir_procesados: Path = DIR_PROCESADOS) -> Path:
    """Crea cobranzas.duckdb desde los Parquet si todavía no existe y devuelve su ruta."""
    dir_procesados = Path(dir_procesados)
    ruta = dir_procesados / NOMBRE_BASE
    if ruta.exists():
        return ruta
    temporal = dir_procesados / f"{NOMBRE_BASE}.tmp"
    temporal.unlink(missing_ok=True)
    con = duckdb.connect(str(temporal))
    try:
        for parquet in sorted(dir_procesados.glob("*.parquet")):
            ruta_sql = parquet.as_posix().replace("'", "''")
            con.execute(f'CREATE TABLE "{parquet.stem}" AS SELECT * FROM read_parquet(\'{ruta_sql}\')')
        con.execute(_VISTA_SEGMENTOS)
    finally:
        con.close()
    temporal.replace(ruta)  # renombre atómico: nunca queda una base a medio construir
    return ruta


def conectar(dir_procesados: Path = DIR_PROCESADOS, solo_lectura: bool = True) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(asegurar_base(dir_procesados)), read_only=solo_lectura)

