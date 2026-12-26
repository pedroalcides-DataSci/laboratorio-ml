"""Prepara tabelas para baixar em CSV."""

import pandas as pd

# Textos que começam assim o Excel pode ler como fórmula (tabulação e retorno de linha
# e o byte nulo também: ele os ignora no começo e lê o resto como fórmula).
INICIOS_DE_FORMULA = ("=", "+", "-", "@", "\t", "\r", "\0")


def _proteger_nome(nome):
    if isinstance(nome, str) and nome.startswith(INICIOS_DE_FORMULA):
        return "'" + nome
    return nome


def neutralizar_formulas(tabela: pd.DataFrame) -> pd.DataFrame:
    """Põe um apóstrofo antes de textos que o Excel leria como fórmula.

    Vale para os valores e para os nomes das colunas. Só as colunas de texto são
    olhadas (números não viram fórmula), o que deixa tabelas grandes bem mais rápidas.
    """
    protegida = tabela.copy()
    protegida.columns = [_proteger_nome(nome) for nome in tabela.columns]
    for posicao in range(protegida.shape[1]):
        coluna = protegida.iloc[:, posicao]
        if not (
            pd.api.types.is_object_dtype(coluna) or pd.api.types.is_string_dtype(coluna)
        ):
            continue
        perigosos = coluna.str.startswith(INICIOS_DE_FORMULA, na=False).to_numpy()
        if perigosos.any():
            nova = coluna.copy()
            nova[perigosos] = "'" + coluna[perigosos]
            protegida.isetitem(posicao, nova)
    return protegida


def montar_csv_para_excel(tabela: pd.DataFrame) -> bytes:
    """CSV com ";" e vírgula decimal, que o Excel em português abre direto."""
    texto = neutralizar_formulas(tabela).to_csv(index=False, sep=";", decimal=",")
    return texto.encode("utf-8-sig")
