"""Carga de datos y estilo compartidos por todas las páginas."""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from cobranzas.constantes import DIR_PROCESADOS  # noqa: E402

# Paleta de referencia (slots 1-2 validados como par adyacente) y tinta de texto.
AZUL = "#257de0"
NARANJA = "#f47230"
SECUENCIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TINTA, TINTA_2, GRILLA = "#191919", "#666666", "#e7e7e7"


@st.cache_data(show_spinner=False)
def cargar_tablas() -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_parquet(p) for p in sorted(DIR_PROCESADOS.glob("*.parquet"))}


def ntd(valor: float, millones: bool = False) -> str:
    if millones:
        return f"NT$ {valor / 1e6:,.1f} MM"
    return f"NT$ {valor:,.0f}"


def estilo(fig: go.Figure, alto: int = 340, titulo: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=alto, title=titulo,
        margin=dict(l=10, r=10, t=50 if titulo else 10, b=10),
        font=dict(color=TINTA, size=13), title_font=dict(size=15),
        bargap=0.35, barcornerradius=4, showlegend=False,
        hoverlabel=dict(bgcolor="white", font_color=TINTA),
    )
    fig.update_xaxes(gridcolor=GRILLA, linecolor="#c2c2c2", tickfont_color=TINTA_2, title_font_color=TINTA_2)
    fig.update_yaxes(gridcolor=GRILLA, linecolor="#c2c2c2", tickfont_color=TINTA_2, title_font_color=TINTA_2)
    return fig


def mm(valor: float) -> str:
    """Monto en millones de NT$, sin unidad (la unidad va en la etiqueta del KPI)."""
    return f"{valor / 1e6:,.1f}"


def pie_de_pagina() -> None:
    st.caption(
        "Datos: Default of Credit Card Clients — Yeh & Lien (2009), UCI ML Repository (CC BY 4.0). "
        "30 000 clientes de tarjeta de crédito en Taiwán, abr–sep 2005. Montos en NT$."
    )
