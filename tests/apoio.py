"""Ajudas para os testes."""

import pandas as pd
from sklearn import datasets

from laboratorio_ml.motor import exemplos

IRIS = "Iris (espécies de flores)"
VINHOS = "Wine (tipos de vinho)"
INVENTADOS = "Inventados (make_friedman1)"


def _classificacao_do_sklearn(dados_sklearn, nome_do_alvo: str) -> pd.DataFrame:
    """Junta as colunas e troca os códigos do alvo pelos nomes das classes."""
    tabela = dados_sklearn.data.copy()
    nomes = [str(nome) for nome in dados_sklearn.target_names]
    tabela[nome_do_alvo] = [nomes[codigo] for codigo in dados_sklearn.target]
    return tabela


def _inventados() -> pd.DataFrame:
    valores, alvo = datasets.make_friedman1(n_samples=1000, noise=1.0, random_state=42)
    tabela = pd.DataFrame(
        valores, columns=[f"coluna_{i}" for i in range(1, valores.shape[1] + 1)]
    )
    tabela["resposta"] = alvo
    return tabela


# Tabelas clássicas que já foram exemplos do app. Os testes dos modelos continuam
# usando-as, porque são pequenas, conhecidas e têm um resultado fácil de conferir.
TABELAS_CLASSICAS = {
    IRIS: lambda: _classificacao_do_sklearn(
        datasets.load_iris(as_frame=True), "especie"
    ),
    VINHOS: lambda: _classificacao_do_sklearn(
        datasets.load_wine(as_frame=True), "tipo_de_vinho"
    ),
    INVENTADOS: _inventados,
}


def carregar_tabela(nome: str) -> pd.DataFrame:
    """Carrega um exemplo do app ou uma das tabelas clássicas dos testes."""
    if nome in TABELAS_CLASSICAS:
        return TABELAS_CLASSICAS[nome]()
    return exemplos.carregar_exemplo(nome)


def exemplo_com_alvo(nome: str) -> pd.DataFrame:
    """Carrega uma tabela e chama a coluna a prever de "alvo" (nome fácil nos testes)."""
    tabela = carregar_tabela(nome)
    return tabela.rename(columns={tabela.columns[-1]: "alvo"})
