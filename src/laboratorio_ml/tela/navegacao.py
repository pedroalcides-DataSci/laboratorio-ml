"""As páginas do menu. Ficam aqui para qualquer página poder levar a outra."""

import streamlit as st


def _desenhar_treinar() -> None:
    # A importação fica aqui dentro para as páginas poderem importar este arquivo.
    from laboratorio_ml.tela import pagina_treinar

    pagina_treinar.mostrar()


def _desenhar_historico() -> None:
    from laboratorio_ml.tela import pagina_historico

    pagina_historico.mostrar()


PAGINA_TREINAR = st.Page(_desenhar_treinar, title="Treinar", url_path="treinar")
PAGINA_HISTORICO = st.Page(_desenhar_historico, title="Histórico", url_path="historico")
