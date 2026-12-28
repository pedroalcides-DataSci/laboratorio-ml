"""Escolha de um arquivo CSV na tela, usada pelas páginas Treinar e Prever."""

import pandas as pd
import streamlit as st

from laboratorio_ml.motor import dados
from laboratorio_ml.tela import formato

AUTOMATICO = "Automático"
# Cada nome mostrado na caixa leva ao símbolo do arquivo (None = descobrir sozinho).
SEPARADORES = {
    AUTOMATICO: None,
    "Ponto e vírgula (;)": ";",
    "Vírgula (,)": ",",
    "Tabulação": "\t",
}
DECIMAIS = {AUTOMATICO: None, "Vírgula (1,5)": ",", "Ponto (1.5)": "."}

# Guarda a leitura na memória, para não ler o CSV de novo a cada clique.
ler_csv_guardado = st.cache_data(dados.ler_csv, show_spinner="Lendo o CSV...")
listar_mudancas_guardado = st.cache_data(dados.listar_mudancas_da_leitura)


def _nome_do_simbolo(opcoes: dict, simbolo: str) -> str:
    """Volta do símbolo (";") para o nome mostrado ("Ponto e vírgula (;)")."""
    return next(nome for nome, valor in opcoes.items() if valor == simbolo)


def descobrir_formato(
    conteudo: bytes, separador: str | None, decimal: str | None
) -> tuple[str, str]:
    """Usa o que a pessoa escolheu e descobre sozinho o que ficou em "Automático"."""
    separador = separador or dados.detectar_separador_csv(conteudo)
    # O decimal é descoberto depois, olhando o separador (vírgula não pode ser os dois).
    decimal = decimal or dados.detectar_decimal_csv(conteudo, separador)
    return separador, decimal


def escolher_csv(
    prefixo: str,
    mensagem_sem_arquivo: str,
    colunas_de_texto: tuple[str, ...] = (),
) -> tuple[str, str, pd.DataFrame] | None:
    """Pede separador, símbolo decimal e arquivo. Devolve (id, nome, tabela) ou None.

    O prefixo separa as chaves dos controles de cada página. O id muda com o arquivo e
    com o formato usado, porque os dois mudam a tabela.
    """
    coluna_separador, coluna_decimal = st.columns(2)
    nome_separador = coluna_separador.selectbox(
        "Separador", SEPARADORES, key=f"{prefixo}separador"
    )
    nome_decimal = coluna_decimal.selectbox(
        "Símbolo decimal", DECIMAIS, key=f"{prefixo}decimal"
    )
    arquivo = st.file_uploader("Arquivo CSV", type="csv", key=f"{prefixo}arquivo")
    if arquivo is None:
        st.info(formato.proteger_markdown(mensagem_sem_arquivo))
        return None
    conteudo = arquivo.getvalue()
    separador, decimal = descobrir_formato(
        conteudo, SEPARADORES[nome_separador], DECIMAIS[nome_decimal]
    )
    if AUTOMATICO in (nome_separador, nome_decimal):
        st.caption(
            "Formato usado: separador "
            f"{_nome_do_simbolo(SEPARADORES, separador)}, símbolo decimal "
            f"{_nome_do_simbolo(DECIMAIS, decimal)}. Se a tabela sair errada, escolha "
            "o formato certo nas caixas acima."
        )
    leitura = (conteudo, separador, decimal, colunas_de_texto)
    tabela = ler_csv_guardado(*leitura)
    mudancas = listar_mudancas_guardado(*leitura)
    if mudancas:
        # Item por item: as frases citam nomes do arquivo, e a lista continua lista.
        lista = "\n".join(f"- {formato.proteger_markdown(m)}" for m in mudancas)
        st.info("Na leitura do CSV:\n\n" + lista)
    return f"{arquivo.file_id}{separador}{decimal}", arquivo.name, tabela
