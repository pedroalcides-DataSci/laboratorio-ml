"""Controles da tela usados em mais de uma página."""

import streamlit as st

MODO_UM_TREINO = "Um treino"
MODO_BUSCA = "Busca de parâmetros"
# De onde vêm os dados do treino. Cada fonte tem a sua página no menu.
FONTE_EXEMPLO = "exemplo"
FONTE_CSV = "csv"
# Como separar treino e teste (as chaves são os modos de motor.treino).
ROTULOS_DA_SEPARACAO = {
    "sorteio": "Sortear as linhas",
    "tempo": "Pelo tempo (o passado treina, o futuro testa)",
}
ORDEM_DAS_LINHAS = "A ordem das linhas do arquivo"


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
