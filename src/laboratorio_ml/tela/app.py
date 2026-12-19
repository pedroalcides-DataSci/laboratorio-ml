"""Monta o menu com as duas páginas."""

import streamlit as st

from laboratorio_ml.tela import pagina_historico, pagina_treinar

st.set_page_config(page_title="Laboratório de ML", page_icon="🌳", layout="wide")
st.navigation(
    [
        st.Page(pagina_treinar.mostrar, title="Treinar", url_path="treinar"),
        st.Page(pagina_historico.mostrar, title="Histórico", url_path="historico"),
    ]
).run()
