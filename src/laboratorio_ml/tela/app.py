"""Monta o menu com as páginas."""

import streamlit as st

from laboratorio_ml.tela import logo, navegacao

st.set_page_config(
    page_title="Laboratório de ML", page_icon=logo.criar_icone_da_aba(), layout="wide"
)
logo.mostrar_logo()
# Trocar de página volta as escolhas ao padrão: em outra aba, o treino fica como está.
st.sidebar.link_button(
    "Documentação em nova aba", "documentacao", icon=":material/open_in_new:"
)
st.sidebar.caption("Tema claro ou escuro: menu ⋮ no canto de cima, à direita.")
st.navigation(navegacao.criar_paginas()).run()
