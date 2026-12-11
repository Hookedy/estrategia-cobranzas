"""Playbook por segmento y simulador de impacto con supuestos editables."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from datos import AZUL, NARANJA, cargar_tablas, estilo, mm, pie_de_pagina  # noqa: E402
from cobranzas.estrategias import PLAYBOOK, SUPUESTOS_DEFAULT, simular_impacto  # noqa: E402
from cobranzas.segmentacion import SEGMENTOS  # noqa: E402

st.title("Estrategias de cobranza")

cartera = cargar_tablas()["cartera"]

st.subheader("Playbook por segmento")
st.dataframe(
    pd.DataFrame(PLAYBOOK).T.rename_axis("segmento").reset_index(),
    hide_index=True, width="stretch",
    column_config={"segmento": "Segmento", "canal": "Canal", "momento": "Momento", "tono": "Tono",
                   "oferta": "Oferta", "prioridad": "Prioridad"},
)

st.subheader("Simulador de impacto")
st.markdown(
    "⚠️ **Todas las tasas son supuestos ilustrativos**, no datos del dataset. Edítalos en la tabla: "
    "en una operación real se calibran con históricos y pruebas champion/challenger."
)
supuestos_df = st.data_editor(
    pd.DataFrame(SUPUESTOS_DEFAULT).T.rename_axis("segmento").reset_index(),
    hide_index=True, width="stretch", disabled=["segmento"], key="supuestos",
    column_config={
        "segmento": "Segmento",
        "tasa_contacto": st.column_config.NumberColumn("Supuesto: tasa de contacto", min_value=0.0, max_value=1.0, step=0.05, format="percent"),
        "tasa_recupero": st.column_config.NumberColumn("Supuesto: recupero si se contacta", min_value=0.0, max_value=1.0, step=0.05, format="percent"),
        "recupero_base": st.column_config.NumberColumn("Supuesto: recupero sin estrategia", min_value=0.0, max_value=1.0, step=0.05, format="percent"),
        "costo_por_cliente": st.column_config.NumberColumn("Supuesto: costo por cliente (NT$)", min_value=0.0, step=5.0),
    },
)
supuestos = supuestos_df.set_index("segmento").to_dict(orient="index")
impacto = simular_impacto(cartera, supuestos)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Saldo en riesgo (NT$ MM)", mm(impacto["saldo_en_riesgo"].sum()))
c2.metric("Recupero con estrategia (NT$ MM)", mm(impacto["recupero_estrategia"].sum()))
c3.metric("Costo de gestión (NT$ MM)", mm(impacto["costo"].sum()))
c4.metric("Beneficio neto incremental (NT$ MM)", mm(impacto["beneficio_neto"].sum()),
          help="Recupero con estrategia − recupero sin estrategia − costo")

grafico = impacto.assign(
    beneficio_MM=impacto["beneficio_neto"] / 1e6,
    signo=impacto["beneficio_neto"].map(lambda v: "Positivo" if v >= 0 else "Negativo"),
)
fig = px.bar(grafico, y="segmento", x="beneficio_MM", orientation="h", color="signo",
             color_discrete_map={"Positivo": AZUL, "Negativo": NARANJA}, text="beneficio_MM",
             labels={"segmento": "", "beneficio_MM": "Beneficio neto (NT$ MM)", "signo": ""})
fig.update_traces(texttemplate="%{text:+,.1f}", textposition="outside", hovertemplate="%{y}: NT$ %{x:,.2f} MM")
fig.update_yaxes(categoryorder="array", categoryarray=SEGMENTOS[::-1])
st.plotly_chart(estilo(fig, alto=380, titulo="¿Dónde rinde gestionar? (valores negativos = destruye valor)"),
                width="stretch")

with st.expander("Ver detalle del cálculo"):
    st.dataframe(impacto, hide_index=True, width="stretch")
st.caption("Saldo en riesgo = saldo × prob. de mora · Recupero con estrategia = saldo en riesgo × contacto × recupero.")
pie_de_pagina()
