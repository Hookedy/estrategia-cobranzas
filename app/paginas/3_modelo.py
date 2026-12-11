"""Desempeño y explicabilidad del modelo de probabilidad de mora."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from datos import AZUL, NARANJA, TINTA_2, cargar_tablas, estilo, pie_de_pagina  # noqa: E402

st.title("Modelo de probabilidad de mora")
st.markdown(
    "Regresión logística (scorecard) vs. LightGBM, comparados en un test estratificado del 20 %. "
    "El score de cada cliente viene de predicciones **out-of-fold** (validación cruzada de 5 particiones). "
    "`sexo` y `estado_civil` se excluyen por ser atributos protegidos."
)

t = cargar_tablas()
metricas, deciles, imp = t["metricas_modelo"], t["deciles_score"], t["importancia_variables"]
elegido = metricas.loc[metricas["metrica"] == "elegido", "modelo"].item()
tabla = metricas[metricas["metrica"] != "elegido"].pivot(index="modelo", columns="metrica", values="valor")

c1, c2, c3, c4 = st.columns(4)
NOMBRES = {"lightgbm": "LightGBM", "logistica": "Logística"}
c1.metric("Modelo elegido", NOMBRES.get(elegido, elegido))
c2.metric("AUC", f"{tabla.loc[elegido, 'auc']:.3f}")
c3.metric("Gini", f"{tabla.loc[elegido, 'gini']:.3f}")
c4.metric("KS", f"{tabla.loc[elegido, 'ks']:.3f}")
st.dataframe(tabla[["auc", "gini", "ks"]].rename(index=NOMBRES, columns=str.upper).round(3), width="stretch")

izq, der = st.columns(2)
with izq:
    fig = go.Figure()
    fig.add_bar(x=deciles["decil"], y=deciles["tasa_mora"], name="Mora observada", marker_color=AZUL,
                hovertemplate="Decil %{x}: %{y:.1%} observada<extra></extra>")
    fig.add_scatter(x=deciles["decil"], y=deciles["prob_media"], name="Probabilidad estimada",
                    mode="lines+markers", line=dict(color=NARANJA, width=2), marker=dict(size=8),
                    hovertemplate="Decil %{x}: %{y:.1%} estimada<extra></extra>")
    fig = estilo(fig, titulo="Mora por decil de score (1 = mayor riesgo)")
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.02, x=0, font_color=TINTA_2))
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(dtick=1, title="Decil")
    st.plotly_chart(fig, width="stretch")
    captura = (deciles.head(2)["clientes"] * deciles.head(2)["tasa_mora"]).sum() / (
        deciles["clientes"] * deciles["tasa_mora"]).sum()
    st.caption(f"El 20 % más riesgoso (deciles 1-2) concentra el **{captura:.0%}** de los futuros morosos.")
with der:
    top = imp.head(12)
    fig = px.bar(top, y="variable", x="importancia", orientation="h", color_discrete_sequence=[AZUL],
                 labels={"variable": "", "importancia": "Importancia (media |SHAP|)"})
    fig.update_yaxes(categoryorder="total ascending")
    st.plotly_chart(estilo(fig, titulo="Variables que más explican el riesgo"), width="stretch")
pie_de_pagina()
