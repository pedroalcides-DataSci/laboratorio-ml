"""Monta o menu com as páginas."""

import streamlit as st

from laboratorio_ml.tela import navegacao

st.set_page_config(page_title="Laboratório de ML", page_icon="🌳", layout="wide")
st.sidebar.caption("Tema claro ou escuro: menu ⋮ no canto de cima, à direita.")
st.navigation(navegacao.criar_paginas()).run()
