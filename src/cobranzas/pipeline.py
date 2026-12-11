"""Pipeline completo: crudo -> limpieza -> variables -> modelo -> segmentos -> Parquet.

Uso:  python -m cobranzas.pipeline   (con PYTHONPATH=src)
"""
from pathlib import Path

import pandas as pd

from cobranzas.constantes import ARCHIVO_CRUDO, DIR_PROCESADOS
from cobranzas.estrategias import PLAYBOOK, SUPUESTOS_DEFAULT
from cobranzas.limpieza import cargar_crudo, limpiar
from cobranzas.modelo import asignar_banda, entrenar_y_evaluar
from cobranzas.segmentacion import segmentar
from cobranzas.variables import agregar_variables, matriz_roll_rates

TABLAS = ["cartera", "roll_rates", "deciles_score", "importancia_variables",
          "metricas_modelo", "reporte_limpieza", "playbook"]


def _metricas_largo(metricas: dict, elegido: str) -> pd.DataFrame:
    filas = [{"modelo": m, "metrica": k, "valor": v}
             for m, valores in metricas.items() for k, v in valores.items()]
    filas.append({"modelo": elegido, "metrica": "elegido", "valor": 1.0})
    return pd.DataFrame(filas)


def _tabla_playbook() -> pd.DataFrame:
    return pd.DataFrame(
        [{"segmento": s, **PLAYBOOK[s], **SUPUESTOS_DEFAULT[s]} for s in PLAYBOOK]
    )


def ejecutar(ruta_crudo: Path = ARCHIVO_CRUDO, dir_salida: Path = DIR_PROCESADOS) -> None:
    dir_salida = Path(dir_salida)
    dir_salida.mkdir(parents=True, exist_ok=True)

    cartera, reporte = limpiar(cargar_crudo(ruta_crudo))
    cartera = agregar_variables(cartera)
    resultado = entrenar_y_evaluar(cartera)
    cartera["prob_mora"] = resultado.prob_oof
    cartera["banda_score"] = asignar_banda(cartera["prob_mora"])
    cartera["segmento"] = segmentar(cartera)

    tablas = {
        "cartera": cartera,
        "roll_rates": matriz_roll_rates(cartera),
        "deciles_score": resultado.deciles,
        "importancia_variables": resultado.importancias,
        "metricas_modelo": _metricas_largo(resultado.metricas, resultado.modelo_elegido),
        "reporte_limpieza": reporte,
        "playbook": _tabla_playbook(),
    }
    for nombre, df in tablas.items():
        df.to_parquet(dir_salida / f"{nombre}.parquet", index=False)
    (dir_salida / "cobranzas.duckdb").unlink(missing_ok=True)  # se reconstruye con datos nuevos

    print(f"Clientes: {len(cartera):,} | modelo elegido: {resultado.modelo_elegido}")
    for m, v in resultado.metricas.items():
        print(f"  {m:10s} AUC={v['auc']:.3f}  Gini={v['gini']:.3f}  KS={v['ks']:.3f}")


if __name__ == "__main__":
    ejecutar()
