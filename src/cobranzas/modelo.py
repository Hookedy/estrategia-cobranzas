"""Modelo de probabilidad de mora: logística (scorecard) vs. LightGBM."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cobranzas.constantes import BANDAS

OBJETIVO = "mora_siguiente_mes"
CATEGORIAS_EDUCACION = ["posgrado", "universidad", "secundaria", "otros"]
# sexo y estado_civil quedan fuera a propósito: son atributos protegidos en crédito.
VARIABLES_MODELO = (
    ["limite_credito", "edad", "educacion"]
    + [f"estado_m{i}" for i in range(1, 7)]
    + [f"saldo_m{i}" for i in range(1, 7)]
    + [f"pago_m{i}" for i in range(1, 7)]
    + ["meses_atraso_6m", "max_atraso_6m", "utilizacion", "cobertura_pago",
       "saldo_promedio_6m", "pago_promedio_6m", "tiene_saldo_a_favor"]
)


@dataclass
class ResultadoModelo:
    metricas: dict[str, dict[str, float]]
    modelo_elegido: str
    prob_oof: pd.Series
    deciles: pd.DataFrame
    importancias: pd.DataFrame


def ks_estadistico(y, p) -> float:
    """Máxima distancia entre las distribuciones acumuladas de buenos y malos."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def gini(auc: float) -> float:
    return 2 * auc - 1


def asignar_banda(prob: pd.Series) -> pd.Series:
    """Quintiles de probabilidad: A = 20 % de menor riesgo, E = 20 % de mayor riesgo."""
    return pd.qcut(prob.rank(method="first"), 5, labels=BANDAS).astype(str)


def _matriz(cartera: pd.DataFrame) -> pd.DataFrame:
    X = cartera[VARIABLES_MODELO].copy()
    X["educacion"] = pd.Categorical(X["educacion"], categories=CATEGORIAS_EDUCACION)
    X = pd.get_dummies(X, columns=["educacion"], dtype=float)
    X["tiene_saldo_a_favor"] = X["tiene_saldo_a_favor"].astype(float)
    return X


def _modelos(semilla: int) -> dict:
    return {
        "logistica": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "lightgbm": LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=semilla, verbose=-1,
        ),
    }


def _tabla_deciles(y: pd.Series, prob: pd.Series) -> pd.DataFrame:
    decil = pd.qcut((-prob).rank(method="first"), 10, labels=range(1, 11)).astype(int)
    tabla = (
        pd.DataFrame({"decil": decil, "y": y, "p": prob})
        .groupby("decil")
        .agg(clientes=("y", "size"), tasa_mora=("y", "mean"), prob_media=("p", "mean"))
        .reset_index()
    )
    return tabla


def _importancias(nombre: str, modelo, X: pd.DataFrame) -> pd.DataFrame:
    if nombre == "lightgbm":
        contrib = modelo.predict(X, pred_contrib=True)[:, :-1]  # última columna = sesgo
        valores = np.abs(contrib).mean(axis=0)
    else:
        valores = np.abs(modelo[-1].coef_[0])
    return (
        pd.DataFrame({"variable": X.columns, "importancia": valores})
        .sort_values("importancia", ascending=False)
        .reset_index(drop=True)
    )


def entrenar_y_evaluar(cartera: pd.DataFrame, semilla: int = 42) -> ResultadoModelo:
    """Compara modelos en un test 80/20 y puntúa toda la cartera con predicciones OOF."""
    X, y = _matriz(cartera), cartera[OBJETIVO]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=semilla
    )
    metricas = {}
    for nombre, modelo in _modelos(semilla).items():
        p = clone(modelo).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        auc = roc_auc_score(y_te, p)
        metricas[nombre] = {"auc": float(auc), "gini": gini(float(auc)), "ks": ks_estadistico(y_te, p)}

    elegido = max(metricas, key=lambda m: metricas[m]["auc"])
    modelo = _modelos(semilla)[elegido]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=semilla)
    prob_oof = pd.Series(
        cross_val_predict(modelo, X, y, cv=cv, method="predict_proba")[:, 1],
        index=cartera.index, name="prob_mora",
    )
    modelo_final = clone(modelo).fit(X, y)
    return ResultadoModelo(
        metricas=metricas,
        modelo_elegido=elegido,
        prob_oof=prob_oof,
        deciles=_tabla_deciles(y, prob_oof),
        importancias=_importancias(elegido, modelo_final, X),
    )
