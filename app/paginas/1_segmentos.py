"""Segmentación operativa de la cartera."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from datos import AZUL, cargar_tablas, estilo, ntd, pie_de_pagina  # noqa: E402
from cobranzas.segmentacion import SEGMENTOS  # noqa: E402

st.title("Segmentos de cobranza")
st.markdown(
    "Etapa de mora × banda de score × saldo. En **Al día** decide el riesgo; en **Temprana** el saldo; "
    "en **Media** el riesgo *dentro de la etapa*; en **Tardía** la gestión pasa a recupero."
)

cartera = cargar_tablas()["cartera"]
resumen = (cartera.assign(saldo=cartera["saldo_m1"].clip(lower=0))
           .groupby("segmento")
           .agg(clientes=("id_cliente", "size"), saldo=("saldo", "sum"),
                tasa_mora=("mora_siguiente_mes", "mean"), prob_media=("prob_mora", "mean"))
           .reindex(SEGMENTOS).reset_index())

izq, der = st.columns(2)
with izq:
    fig = px.bar(resumen, y="segmento", x="clientes", orientation="h", color_discrete_sequence=[AZUL],
                 labels={"segmento": "", "clientes": "Clientes"}, text="clientes")
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_yaxes(categoryorder="array", categoryarray=SEGMENTOS[::-1])
    st.plotly_chart(estilo(fig, alto=360, titulo="Clientes por segmento"), width="stretch")
with der:
    fig = px.bar(resumen, y="segmento", x="tasa_mora", orientation="h", color_discrete_sequence=[AZUL],
                 labels={"segmento": "", "tasa_mora": "Mora mes siguiente"}, text="tasa_mora")
    fig.update_traces(texttemplate="%{text:.0%}", textposition="outside", hovertemplate="%{y}: %{x:.1%}")
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(categoryorder="array", categoryarray=SEGMENTOS[::-1])
    st.plotly_chart(estilo(fig, alto=360, titulo="Mora observada por segmento"), width="stretch")

st.dataframe(
    resumen, hide_index=True, width="stretch",
    column_config={
        "segmento": "Segmento", "clientes": st.column_config.NumberColumn("Clientes", format="%d"),
        "saldo": st.column_config.NumberColumn("Saldo (NT$)", format="localized"),
        "tasa_mora": st.column_config.NumberColumn("Mora real", format="percent"),
        "prob_media": st.column_config.NumberColumn("Prob. media (modelo)", format="percent"),
    },
)

st.subheader("Perfil de un segmento")
elegido = st.selectbox("Segmento", SEGMENTOS, index=1)
s = cartera[cartera["segmento"] == elegido]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Edad media", f"{s['edad'].mean():.0f} años")
c2.metric("Límite medio", ntd(s["limite_credito"].mean()))
c3.metric("Utilización media", f"{s['utilizacion'].clip(-1, 2).mean():.0%}")
c4.metric("Meses con atraso (6m)", f"{s['meses_atraso_6m'].mean():.1f}")
pie_de_pagina()
