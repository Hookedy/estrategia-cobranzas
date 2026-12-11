"""Segmentación operativa: bucket de mora × banda de score × saldo."""
import pandas as pd

from cobranzas.bandas import asignar_banda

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
    """Aplica asignar_segmento a toda la cartera.

    En mora media (31-90) casi todos los clientes caen en la banda E de la escala
    global, así que el riesgo se reescala dentro de la etapa: quintiles de
    prob_mora solo entre esos clientes (equivale a un score de cobranza por etapa).
    """
    umbral = umbral_saldo(cartera)
    banda = cartera["banda_score"].copy()
    media = cartera["bucket_actual"].isin(["31-60", "61-90"])
    if media.sum() >= 5:
        banda[media] = asignar_banda(cartera.loc[media, "prob_mora"])
    return pd.Series(
        [
            asignar_segmento(b, s, x, umbral)
            for b, s, x in zip(cartera["bucket_actual"], banda, cartera["saldo_m1"])
        ],
        index=cartera.index,
        name="segmento",
    )
