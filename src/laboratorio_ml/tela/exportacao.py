"""Prepara tabelas para baixar em CSV."""

import pandas as pd


def neutralizar_formulas(tabela: pd.DataFrame) -> pd.DataFrame:
    """Põe um apóstrofo antes de textos que o Excel leria como fórmula."""

    def proteger(valor):
        if isinstance(valor, str) and valor.startswith(("=", "+", "-", "@")):
            return "'" + valor
        return valor

    return tabela.map(proteger)


def montar_csv_para_excel(tabela: pd.DataFrame) -> bytes:
    """CSV com ";" e vírgula decimal, que o Excel em português abre direto."""
    texto = neutralizar_formulas(tabela).to_csv(index=False, sep=";", decimal=",")
    return texto.encode("utf-8-sig")
