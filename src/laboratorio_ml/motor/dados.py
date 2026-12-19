"""Carrega os dados de exemplo e os CSVs, e sugere como usá-los."""

import hashlib
from io import StringIO

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn import datasets

CLASSIFICACAO = "Classificação"
REGRESSAO = "Regressão"
TIPOS_PROBLEMA = [CLASSIFICACAO, REGRESSAO]

COLUNA_ALVO_EXEMPLOS = "alvo"
MAXIMO_VALORES_CLASSIFICACAO = 10
MAXIMO_VALORES_COLUNA_TEXTO = 20


class ErroLaboratorio(Exception):
    """Problema esperado, com uma mensagem que pode ser mostrada na tela."""


def _montar_exemplo_classificacao(dados_sklearn) -> pd.DataFrame:
    """Junta as colunas e troca os códigos do alvo pelos nomes das classes."""
    tabela = dados_sklearn.data.copy()
    nomes = [str(nome) for nome in dados_sklearn.target_names]
    tabela[COLUNA_ALVO_EXEMPLOS] = [nomes[codigo] for codigo in dados_sklearn.target]
    return tabela


def _carregar_iris() -> pd.DataFrame:
    return _montar_exemplo_classificacao(datasets.load_iris(as_frame=True))


def _carregar_vinhos() -> pd.DataFrame:
    return _montar_exemplo_classificacao(datasets.load_wine(as_frame=True))


def _carregar_cancer_mama() -> pd.DataFrame:
    return _montar_exemplo_classificacao(datasets.load_breast_cancer(as_frame=True))


def _carregar_diabetes() -> pd.DataFrame:
    return datasets.load_diabetes(as_frame=True).frame.rename(
        columns={"target": COLUNA_ALVO_EXEMPLOS}
    )


def _carregar_inventados() -> pd.DataFrame:
    """Dados inventados: só as 5 primeiras das 10 colunas influenciam o alvo."""
    valores, alvo = datasets.make_friedman1(n_samples=1000, noise=1.0, random_state=42)
    tabela = pd.DataFrame(
        valores, columns=[f"coluna_{i}" for i in range(1, valores.shape[1] + 1)]
    )
    tabela[COLUNA_ALVO_EXEMPLOS] = alvo
    return tabela


EXEMPLOS = {
    "Iris (espécies de flores)": _carregar_iris,
    "Wine (tipos de vinho)": _carregar_vinhos,
    "Breast cancer (tumor maligno ou benigno)": _carregar_cancer_mama,
    "Diabetes (avanço da doença)": _carregar_diabetes,
    "Inventados (make_friedman1)": _carregar_inventados,
}


def carregar_exemplo(nome: str) -> pd.DataFrame:
    """Devolve a tabela de exemplo. A coluna a prever se chama "alvo"."""
    return EXEMPLOS[nome]()


def _decodificar_texto(conteudo: bytes) -> str:
    """Tenta UTF-8 e depois o padrão do Excel no Windows em português."""
    try:
        return conteudo.decode("utf-8-sig")
    except UnicodeDecodeError:
        return conteudo.decode("cp1252", errors="replace")


def ler_csv(conteudo: bytes, separador: str, decimal: str) -> pd.DataFrame:
    """Transforma o conteúdo de um CSV em tabela. Gera ErroLaboratorio se não der."""
    if separador == decimal:
        raise ErroLaboratorio(
            "O separador e o símbolo decimal precisam ser diferentes."
        )
    try:
        tabela = pd.read_csv(
            StringIO(_decodificar_texto(conteudo)), sep=separador, decimal=decimal
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as erro:
        raise ErroLaboratorio(
            "Não consegui ler o CSV. Confira se o arquivo não está vazio e se o "
            "separador está certo."
        ) from erro
    if tabela.empty:
        raise ErroLaboratorio("O CSV não tem nenhuma linha de dados.")
    if tabela.shape[1] < 2:
        raise ErroLaboratorio(
            "Só encontrei uma coluna no CSV. O separador provavelmente é outro."
        )
    return tabela


def sugerir_tipo_problema(valores_alvo: pd.Series) -> str:
    """Sugere classificação para texto ou poucos números inteiros diferentes."""
    valores = valores_alvo.dropna()
    if is_bool_dtype(valores) or not is_numeric_dtype(valores):
        return CLASSIFICACAO
    sao_inteiros = (valores % 1 == 0).all()
    if sao_inteiros and valores.nunique() <= MAXIMO_VALORES_CLASSIFICACAO:
        return CLASSIFICACAO
    return REGRESSAO


def sugerir_colunas(tabela: pd.DataFrame, alvo: str) -> list[str]:
    """Devolve as colunas úteis, sem o alvo e sem textos quase únicos (nomes, códigos)."""
    return [
        coluna
        for coluna in tabela.columns
        if coluna != alvo
        and (
            is_numeric_dtype(tabela[coluna])
            or tabela[coluna].nunique() <= MAXIMO_VALORES_COLUNA_TEXTO
        )
    ]


def calcular_impressao_digital(tabela: pd.DataFrame) -> str:
    """Devolve um código curto que muda se os nomes das colunas ou os valores mudarem."""
    resumo = hashlib.sha256("|".join(map(str, tabela.columns)).encode())
    # Mesmos valores dão o mesmo código, venha o CSV com ";" ou ",".
    resumo.update(pd.util.hash_pandas_object(tabela, index=False).to_numpy().tobytes())
    return resumo.hexdigest()[:8]
