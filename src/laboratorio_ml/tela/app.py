"""Monta o menu com as páginas."""

import streamlit as st

from laboratorio_ml.tela import navegacao

st.set_page_config(page_title="Laboratório de ML", page_icon="🌳", layout="wide")
st.navigation([navegacao.PAGINA_TREINAR, navegacao.PAGINA_HISTORICO]).run()
