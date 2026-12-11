"""Variables de cobranzas: bucket de mora, comportamiento de pago y roll rates."""
import pandas as pd

from cobranzas.constantes import BUCKETS

COLS_ESTADO = [f"estado_m{i}" for i in range(1, 7)]
COLS_SALDO = [f"saldo_m{i}" for i in range(1, 7)]
COLS_PAGO = [f"pago_m{i}" for i in range(1, 7)]


def bucket_mora(estado: int) -> str:
    """Traduce el código de estado de pago (meses de atraso) a bucket de mora."""
    if estado <= 0:
        return "Al día"
    return BUCKETS[min(int(estado), 4)]


def agregar_variables(cartera: pd.DataFrame) -> pd.DataFrame:
    """Devuelve una copia con las variables de comportamiento de pago."""
    df = cartera.copy()
    estados = df[COLS_ESTADO]
    df["bucket_actual"] = df["estado_m1"].map(bucket_mora)
    df["meses_atraso_6m"] = (estados > 0).sum(axis=1)
    df["max_atraso_6m"] = estados.max(axis=1).clip(lower=0)
    df["utilizacion"] = df["saldo_m1"] / df["limite_credito"]
    # El pago de septiembre (pago_m1) cubre el estado de cuenta de agosto (saldo_m2).
    saldo_previo = df["saldo_m2"].where(df["saldo_m2"] > 0)
    df["cobertura_pago"] = (df["pago_m1"] / saldo_previo).clip(0, 1).fillna(1.0)
    df["saldo_promedio_6m"] = df[COLS_SALDO].mean(axis=1)
    df["pago_promedio_6m"] = df[COLS_PAGO].mean(axis=1)
    return df


def matriz_roll_rates(cartera: pd.DataFrame) -> pd.DataFrame:
    """Transiciones mensuales entre buckets (formato largo), sumando los 5 pares de meses."""
    pares = []
    for k in range(1, 6):
        origen = cartera[f"estado_m{k + 1}"].map(bucket_mora)
        destino = cartera[f"estado_m{k}"].map(bucket_mora)
        pares.append(pd.DataFrame({"bucket_origen": origen, "bucket_destino": destino}))
    trans = pd.concat(pares, ignore_index=True)
    rr = trans.value_counts().rename("clientes").reset_index()
    rr["tasa"] = rr["clientes"] / rr.groupby("bucket_origen")["clientes"].transform("sum")
    orden = {b: i for i, b in enumerate(BUCKETS)}
    rr = rr.sort_values(
        ["bucket_origen", "bucket_destino"], key=lambda s: s.map(orden)
    ).reset_index(drop=True)
    return rr
