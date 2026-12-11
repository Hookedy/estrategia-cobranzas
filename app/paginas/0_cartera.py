"""Página principal: diagnóstico de la cartera."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from datos import AZUL, SECUENCIAL, cargar_tablas, estilo, mm, pie_de_pagina  # noqa: E402
from cobranzas.constantes import BUCKETS  # noqa: E402

st.title("Estrategia de Cobranzas · Diagnóstico de cartera")
st.markdown(
    "Cartera de **30 000 tarjetas de crédito** al corte de septiembre 2005: dónde está la mora, "
    "cuánto saldo compromete y cómo se mueven los clientes entre buckets."
)

t = cargar_tablas()
cartera, rr = t["cartera"], t["roll_rates"]
saldo = cartera["saldo_m1"].clip(lower=0)
en_mora = cartera["bucket_actual"] != "Al día"

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Clientes", f"{len(cartera):,}")
c2.metric("Saldo total (NT$ MM)", mm(saldo.sum()))
c3.metric("% saldo en mora", f"{saldo[en_mora].sum() / saldo.sum():.1%}")
c4.metric("Mora mes siguiente", f"{cartera['mora_siguiente_mes'].mean():.1%}")
c5.metric("Saldo en riesgo (NT$ MM)", mm((saldo * cartera["prob_mora"]).sum()),
          help="Σ saldo × probabilidad de mora estimada por el modelo")

por_bucket = (cartera.assign(saldo=saldo).groupby("bucket_actual")
              .agg(clientes=("id_cliente", "size"), saldo=("saldo", "sum"),
                   mora=("mora_siguiente_mes", "mean"))
              .reindex(BUCKETS).reset_index())

izq, der = st.columns(2)
with izq:
    fig = px.bar(por_bucket, x="bucket_actual", y="clientes", color_discrete_sequence=[AZUL],
                 labels={"bucket_actual": "Bucket de mora", "clientes": "Clientes"},
                 hover_data={"saldo": ":,.0f"})
    st.plotly_chart(estilo(fig, titulo="Clientes por bucket de mora"), width="stretch")
with der:
    fig = px.bar(por_bucket, x="bucket_actual", y="mora", color_discrete_sequence=[AZUL],
                 labels={"bucket_actual": "Bucket de mora", "mora": "Mora mes siguiente"}, text="mora")
    fig.update_traces(texttemplate="%{text:.0%}", textposition="outside", hovertemplate="%{x}: %{y:.1%}")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(estilo(fig, titulo="% que cae en mora el mes siguiente"), width="stretch")

st.subheader("Roll rates mensuales")
matriz = (rr.pivot(index="bucket_origen", columns="bucket_destino", values="tasa")
          .reindex(index=BUCKETS, columns=BUCKETS).fillna(0))
fig = px.imshow(matriz, text_auto=".0%", color_continuous_scale=SECUENCIAL, zmin=0, zmax=1,
                labels={"x": "Bucket mes siguiente", "y": "Bucket mes actual", "color": "Tasa"}, aspect="auto")
fig.update_traces(hovertemplate="%{y} → %{x}: %{z:.1%}<extra></extra>")
fig.update_coloraxes(showscale=False)
st.plotly_chart(estilo(fig, alto=380), width="stretch")
st.caption(
    "⚠️ Calidad de datos: el código de 1-30 días casi no aparece antes de septiembre en el dataset "
    "original, por lo que la fila **1-30** no es confiable. Las demás filas sí lo son."
)

st.subheader("Hallazgos")
st.markdown(
    "- **El 77 % de los clientes está al día, pero el 13,8 % de ellos cae en mora el mes siguiente**: "
    "ahí está el mayor alcance de la cobranza preventiva.\n"
    "- **La mora no se cura sola:** el 58 % de los clientes en 31-60 días sigue ahí al mes siguiente "
    "y el 65 % de los de 90+ no sale de 90+.\n"
    "- **Utilización y límite anticipan el riesgo:** con utilización >100 % la mora llega a 30 %, y los "
    "límites ≤ NT$50 mil tienen 2,4 veces la mora de los límites altos."
)
pie_de_pagina()
