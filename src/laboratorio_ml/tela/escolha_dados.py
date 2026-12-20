"""Escolha de um arquivo CSV na tela, usada pelas páginas Treinar e Prever."""

import pandas as pd
import streamlit as st

from laboratorio_ml.motor import dados

SEPARADORES = {"Ponto e vírgula (;)": ";", "Vírgula (,)": ",", "Tabulação": "\t"}
DECIMAIS = {"Vírgula (1,5)": ",", "Ponto (1.5)": "."}

# Guarda a leitura na memória, para não ler o CSV de novo a cada clique.
ler_csv_guardado = st.cache_data(dados.ler_csv, show_spinner="Lendo o CSV...")


def escolher_csv(
    prefixo: str, mensagem_sem_arquivo: str
) -> tuple[str, str, pd.DataFrame] | None:
    """Pede separador, símbolo decimal e arquivo. Devolve (id, nome, tabela) ou None.

    O prefixo separa as chaves dos controles de cada página.
    """
    coluna_separador, coluna_decimal = st.columns(2)
    separador = coluna_separador.selectbox(
        "Separador", SEPARADORES, key=f"{prefixo}separador"
    )
    decimal = coluna_decimal.selectbox(
        "Símbolo decimal", DECIMAIS, key=f"{prefixo}decimal"
    )
    arquivo = st.file_uploader("Arquivo CSV", type="csv", key=f"{prefixo}arquivo")
    if arquivo is None:
        st.info(mensagem_sem_arquivo)
        return None
    tabela = ler_csv_guardado(
        arquivo.getvalue(), SEPARADORES[separador], DECIMAIS[decimal]
    )
    return arquivo.file_id, arquivo.name, tabela
