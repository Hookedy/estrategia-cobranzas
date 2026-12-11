"""Segmentación operativa: bucket de mora × banda de score × saldo."""
import pandas as pd

SEGMENTOS = [
    "Al día - bajo riesgo",
    "Al día - riesgo alto",
    "Temprana - saldo bajo",
    "Temprana - saldo alto",
    "Media - recuperable",
    "Media - riesgo alto",
    "Tardía",
]
BANDAS_RIESGO_ALTO = {"D", "E"}


def umbral_saldo(cartera: pd.DataFrame) -> float:
    """Mediana del saldo actual entre los clientes que tienen deuda."""
    return float(cartera.loc[cartera["saldo_m1"] > 0, "saldo_m1"].median())


def asignar_segmento(bucket: str, banda: str, saldo: float, umbral: float) -> str:
    """Asigna un cliente a uno de SEGMENTOS.

    bucket: "Al día", "1-30", "31-60", "61-90" o "90+".
    banda:  "A" (menor riesgo) ... "E" (mayor riesgo).
    saldo:  saldo actual (saldo_m1) en NT$.
    umbral: corte de saldo alto/bajo (ver umbral_saldo).
    """
    # Criterio por etapa de mora (práctica habitual en banca, fintech y seguros):
    # - Al día: decide el riesgo. Solo se invierte en prevención si el score anticipa mora.
    # - Temprana (1-30): muchos clientes se "autocuran"; decide cuánto está en juego.
    # - Media (31-90): decide la probabilidad de recuperar (negociación vs. presión).
    # - Tardía (90+): pasa a recupero/prejudicial; el score ya no cambia el tratamiento.
    riesgo_alto = banda in BANDAS_RIESGO_ALTO
    if bucket == "Al día":
        return "Al día - riesgo alto" if riesgo_alto else "Al día - bajo riesgo"
    if bucket == "1-30":
        return "Temprana - saldo alto" if saldo >= umbral else "Temprana - saldo bajo"
    if bucket in ("31-60", "61-90"):
        return "Media - riesgo alto" if riesgo_alto else "Media - recuperable"
    if bucket == "90+":
        return "Tardía"
    raise ValueError(f"Bucket de mora desconocido: {bucket!r}")


def segmentar(cartera: pd.DataFrame) -> pd.Series:
    """Aplica asignar_segmento a toda la cartera."""
    umbral = umbral_saldo(cartera)
    return pd.Series(
        [
            asignar_segmento(b, s, x, umbral)
            for b, s, x in zip(cartera["bucket_actual"], cartera["banda_score"], cartera["saldo_m1"])
        ],
        index=cartera.index,
        name="segmento",
    )
