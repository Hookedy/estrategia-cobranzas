"""Punto de entrada: navegación entre las páginas del tablero de cobranzas."""
from pathlib import Path

import streamlit as st

AQUI = Path(__file__).resolve().parent / "paginas"

st.set_page_config(page_title="Estrategia de Cobranzas", page_icon="📊", layout="wide")
st.navigation([
    st.Page(AQUI / "0_cartera.py", title="Cartera", icon="📊", default=True),
    st.Page(AQUI / "1_segmentos.py", title="Segmentos", icon="🧩"),
    st.Page(AQUI / "2_estrategias.py", title="Estrategias", icon="🎯"),
    st.Page(AQUI / "3_modelo.py", title="Modelo", icon="📈"),
]).run()
