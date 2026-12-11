"""Playbook de cobranza por segmento y simulador de impacto.

Las tasas de SUPUESTOS_DEFAULT son SUPUESTOS ilustrativos (no provienen del
dataset): deben calibrarse con pruebas A/B o históricos de gestión reales.
"""
import pandas as pd

from cobranzas.segmentacion import SEGMENTOS

PLAYBOOK: dict[str, dict[str, str]] = {
    "Al día - bajo riesgo": {
        "canal": "Email / notificación app",
        "momento": "Recordatorio 3 días antes del vencimiento",
        "tono": "Relacional, de fidelización",
        "oferta": "Ninguna; incentivos de pago automático",
        "prioridad": "Baja",
    },
    "Al día - riesgo alto": {
        "canal": "SMS + llamada preventiva (IVR)",
        "momento": "5 días antes del vencimiento",
        "tono": "Preventivo, cercano",
        "oferta": "Cambio de fecha de pago o pago diferido",
        "prioridad": "Media",
    },
    "Temprana - saldo bajo": {
        "canal": "SMS / WhatsApp automatizado",
        "momento": "Días 1-5 de atraso",
        "tono": "Recordatorio amable, autogestión",
        "oferta": "Link de pago inmediato",
        "prioridad": "Media",
    },
    "Temprana - saldo alto": {
        "canal": "Llamada de agente",
        "momento": "Días 1-10 de atraso",
        "tono": "Firme y empático, promesa de pago",
        "oferta": "Convenio de pago corto (2-3 cuotas)",
        "prioridad": "Alta",
    },
    "Media - recuperable": {
        "canal": "Llamada de agente senior",
        "momento": "Días 31-90, contacto semanal",
        "tono": "Negociador, orientado a acuerdo",
        "oferta": "Refinanciamiento con condonación de intereses moratorios",
        "prioridad": "Alta",
    },
    "Media - riesgo alto": {
        "canal": "Llamada + carta formal",
        "momento": "Días 31-90, contacto intensivo",
        "tono": "Firme, consecuencias claras",
        "oferta": "Quita parcial por pago único",
        "prioridad": "Muy alta",
    },
    "Tardía": {
        "canal": "Agencia externa / gestión prejudicial",
        "momento": "90+ días",
        "tono": "Formal, prejudicial",
        "oferta": "Liquidación con quita; evaluar castigo/venta de cartera",
        "prioridad": "Según saldo (costo-beneficio)",
    },
}

SUPUESTOS_DEFAULT: dict[str, dict[str, float]] = {
    "Al día - bajo riesgo":  {"tasa_contacto": 0.90, "tasa_recupero": 0.80, "recupero_base": 0.75, "costo_por_cliente": 1},
    "Al día - riesgo alto":  {"tasa_contacto": 0.70, "tasa_recupero": 0.55, "recupero_base": 0.35, "costo_por_cliente": 15},
    "Temprana - saldo bajo": {"tasa_contacto": 0.75, "tasa_recupero": 0.60, "recupero_base": 0.40, "costo_por_cliente": 3},
    "Temprana - saldo alto": {"tasa_contacto": 0.65, "tasa_recupero": 0.55, "recupero_base": 0.30, "costo_por_cliente": 40},
    "Media - recuperable":   {"tasa_contacto": 0.55, "tasa_recupero": 0.45, "recupero_base": 0.15, "costo_por_cliente": 60},
    "Media - riesgo alto":   {"tasa_contacto": 0.45, "tasa_recupero": 0.30, "recupero_base": 0.08, "costo_por_cliente": 80},
    "Tardía":                {"tasa_contacto": 0.30, "tasa_recupero": 0.20, "recupero_base": 0.03, "costo_por_cliente": 150},
}


def simular_impacto(cartera: pd.DataFrame, supuestos: dict = SUPUESTOS_DEFAULT) -> pd.DataFrame:
    """Recupero esperado por segmento con estrategia vs. sin estrategia (recupero base)."""
    df = cartera.assign(saldo_pos=cartera["saldo_m1"].clip(lower=0))
    df["riesgo"] = df["saldo_pos"] * df["prob_mora"]
    res = (
        df.groupby("segmento")
        .agg(clientes=("saldo_pos", "size"), saldo_expuesto=("saldo_pos", "sum"),
             saldo_en_riesgo=("riesgo", "sum"))
        .reset_index()
    )
    s = res["segmento"].map(supuestos).apply(pd.Series)
    res["recupero_base"] = res["saldo_en_riesgo"] * s["recupero_base"]
    res["recupero_estrategia"] = res["saldo_en_riesgo"] * s["tasa_contacto"] * s["tasa_recupero"]
    res["costo"] = res["clientes"] * s["costo_por_cliente"]
    res["beneficio_neto"] = res["recupero_estrategia"] - res["recupero_base"] - res["costo"]
    orden = {seg: i for i, seg in enumerate(SEGMENTOS)}
    return res.sort_values("segmento", key=lambda c: c.map(orden)).reset_index(drop=True)
