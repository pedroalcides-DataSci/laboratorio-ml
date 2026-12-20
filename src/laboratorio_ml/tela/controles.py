"""Controles da tela usados em mais de uma página."""

import streamlit as st

MODO_UM_TREINO = "Um treino"
MODO_BUSCA = "Busca de parâmetros"
FONTE_EXEMPLO = "Dados de exemplo"
FONTE_CSV = "Meu CSV"


def controle_do_parametro(modelo: str, nome: str, regra: dict):
    """Desenha o controle de um parâmetro (lista ou barra) e devolve o valor."""
    chave = f"{modelo}_{nome}"
    if "opcoes" in regra:
        return st.selectbox(
            regra["rotulo"],
            regra["opcoes"],
            index=regra["opcoes"].index(regra["padrao"]),
            key=chave,
        )
    return st.slider(
        regra["rotulo"],
        regra["minimo"],
        regra["maximo"],
        regra["padrao"],
        regra["passo"],
        key=chave,
    )
