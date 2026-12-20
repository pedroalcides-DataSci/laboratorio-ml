"""Ajudas para os testes."""

import pandas as pd

from laboratorio_ml.motor import dados


def exemplo_com_alvo(nome: str) -> pd.DataFrame:
    """Carrega um exemplo e chama a coluna a prever de "alvo" (nome fácil nos testes)."""
    tabela = dados.carregar_exemplo(nome)
    return tabela.rename(columns={tabela.columns[-1]: "alvo"})
