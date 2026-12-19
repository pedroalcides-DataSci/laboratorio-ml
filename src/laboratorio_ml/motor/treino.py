"""Separa treino e teste, treina o modelo e calcula as notas."""

import math

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from laboratorio_ml.motor.dados import CLASSIFICACAO, REGRESSAO, ErroLaboratorio
from laboratorio_ml.motor.modelos import REFERENCIA, criar_modelo

MEDIA_MACRO = {"average": "macro", "zero_division": 0}

# Para cada nota: a função que calcula, as opções dela e se "maior é melhor".
METRICAS = {
    CLASSIFICACAO: {
        "Acurácia": (accuracy_score, {}, True),
        "Precisão": (precision_score, MEDIA_MACRO, True),
        "Recall": (recall_score, MEDIA_MACRO, True),
        "F1": (f1_score, MEDIA_MACRO, True),
    },
    REGRESSAO: {
        "MAE": (mean_absolute_error, {}, False),
        "RMSE": (root_mean_squared_error, {}, False),
        "R²": (r2_score, {}, True),
    },
}

MINIMO_LINHAS = 10
MAXIMO_CATEGORIAS_POR_COLUNA = 30
TEXTO_VAZIO = "(vazio)"


def _eh_numerica(valores: pd.Series) -> bool:
    return is_numeric_dtype(valores) and not is_bool_dtype(valores)


def _preparar_colunas(tabela: pd.DataFrame) -> pd.DataFrame:
    """Deixa números como estão e transforma o resto em texto, sem vazios."""
    preparada = tabela.copy()
    for coluna in preparada.columns:
        if not _eh_numerica(preparada[coluna]):
            textos = preparada[coluna].astype(object)
            preparada[coluna] = textos.astype(str).where(textos.notna(), TEXTO_VAZIO)
    return preparada


def validar_classes(
    codigos: np.ndarray, classes: list[str], tamanho_teste: float | None = None
):
    """Gera ErroLaboratorio se não der para dividir as classes.

    Com tamanho_teste, confere também se o teste terá espaço para todas as classes.
    """
    if len(classes) < 2:
        raise ErroLaboratorio("O alvo só tem uma classe. São necessárias pelo menos 2.")
    contagem = np.bincount(codigos)
    if contagem.min() < 2:
        rara = classes[int(contagem.argmin())]
        raise ErroLaboratorio(
            f'A classe "{rara}" só aparece 1 vez. Cada classe precisa de pelo menos 2 '
            "exemplos. Se o alvo é um número, talvez o problema seja de regressão."
        )
    if tamanho_teste and math.ceil(len(codigos) * tamanho_teste) < len(classes):
        raise ErroLaboratorio(
            "O teste ficou pequeno demais para ter todas as classes. Aumente o "
            "tamanho do teste ou use mais dados."
        )


def _preparar_alvo(valores: pd.Series, tipo_problema: str):
    """Devolve o alvo em números e a lista de classes (vazia na regressão)."""
    if tipo_problema == CLASSIFICACAO:
        # O XGBoost só aceita classes numeradas a partir do zero.
        if not _eh_numerica(valores):
            valores = valores.astype(str)
        codigos, classes = pd.factorize(valores, sort=True)
        return codigos, [str(classe) for classe in classes]
    if not _eh_numerica(valores):
        raise ErroLaboratorio("Na regressão, o alvo precisa ser uma coluna de números.")
    return valores.to_numpy(dtype=float), []


def _nome_da_coluna_original(coluna: str, categoria: object) -> str:
    """Faz as colunas de 0 e 1 guardarem o nome da coluna de onde vieram."""
    return str(coluna)


def _criar_preparacao(entradas: pd.DataFrame) -> ColumnTransformer:
    """Preenche números vazios com a mediana e transforma textos em colunas de 0 e 1."""
    numericas = [c for c in entradas.columns if _eh_numerica(entradas[c])]
    textos = [c for c in entradas.columns if c not in numericas]
    codificador = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        max_categories=MAXIMO_CATEGORIAS_POR_COLUNA,
        sparse_output=False,
        feature_name_combiner=_nome_da_coluna_original,
    )
    return ColumnTransformer(
        [
            (
                "numero",
                SimpleImputer(strategy="median", keep_empty_features=True),
                numericas,
            ),
            ("texto", codificador, textos),
        ]
    )


def calcular_notas(tipo_problema: str, real, previsto) -> dict[str, float]:
    """Devolve as notas do modelo, com nomes prontos para mostrar."""
    return {
        nome: float(funcao(real, previsto, **opcoes))
        for nome, (funcao, opcoes, _) in METRICAS[tipo_problema].items()
    }


def _calcular_importancia(fluxo: Pipeline) -> pd.Series:
    """Soma a importância por coluna original, da maior para a menor.

    Devolve uma série vazia se o modelo não calcula importância (a referência).
    """
    if not hasattr(fluxo["modelo"], "feature_importances_"):
        return pd.Series(dtype=float)
    nomes = [
        nome.split("__", 1)[1] for nome in fluxo["preparacao"].get_feature_names_out()
    ]
    importancia = pd.Series(fluxo["modelo"].feature_importances_, index=nomes)
    return importancia.groupby(level=0).sum().sort_values(ascending=False)


def preparar_dados(
    tabela: pd.DataFrame, alvo: str, colunas: list[str], tipo_problema: str
) -> tuple[pd.DataFrame, np.ndarray, list[str], int]:
    """Limpa a tabela e devolve as entradas, o alvo, as classes e as linhas removidas."""
    if not colunas:
        raise ErroLaboratorio("Escolha pelo menos uma coluna para o modelo usar.")
    if alvo in colunas:
        raise ErroLaboratorio("O alvo não pode estar entre as colunas usadas.")

    tabela = tabela.replace([np.inf, -np.inf], np.nan)
    com_alvo = tabela.dropna(subset=[alvo])
    if len(com_alvo) < MINIMO_LINHAS:
        raise ErroLaboratorio(
            f"São necessárias pelo menos {MINIMO_LINHAS} linhas com o alvo preenchido."
        )
    entradas = _preparar_colunas(com_alvo[colunas])
    saidas, classes = _preparar_alvo(com_alvo[alvo], tipo_problema)
    return entradas, saidas, classes, len(tabela) - len(com_alvo)


def criar_fluxo(
    entradas: pd.DataFrame,
    modelo: str,
    tipo_problema: str,
    parametros: dict,
    semente: int,
) -> Pipeline:
    """Cria o fluxo (preparação + modelo) ainda sem treino."""
    # A preparação fica dentro do fluxo para aprender só com os dados de treino.
    return Pipeline(
        [
            ("preparacao", _criar_preparacao(entradas)),
            ("modelo", criar_modelo(modelo, tipo_problema, parametros, semente)),
        ]
    )


def _calcular_notas_referencia(divisao: tuple, tipo_problema: str) -> dict[str, float]:
    """Treina o modelo de chute na mesma divisão e devolve as notas dele no teste."""
    entradas_treino, entradas_teste, real_treino, real_teste = divisao
    chute = criar_fluxo(entradas_treino, REFERENCIA, tipo_problema, {}, 0)
    chute.fit(entradas_treino, real_treino)
    return calcular_notas(tipo_problema, real_teste, chute.predict(entradas_teste))


def treinar_modelo(
    tabela: pd.DataFrame,
    alvo: str,
    colunas: list[str],
    tipo_problema: str,
    modelo: str,
    parametros: dict,
    tamanho_teste: float,
    semente: int,
) -> dict:
    """Treina o modelo e devolve as notas, a importância das colunas e as previsões."""
    entradas, saidas, classes, linhas_removidas = preparar_dados(
        tabela, alvo, colunas, tipo_problema
    )
    if tipo_problema == CLASSIFICACAO:
        validar_classes(saidas, classes, tamanho_teste)

    entradas_treino, entradas_teste, real_treino, real_teste = train_test_split(
        entradas,
        saidas,
        test_size=tamanho_teste,
        random_state=semente,
        stratify=saidas if tipo_problema == CLASSIFICACAO else None,
    )

    fluxo = criar_fluxo(entradas, modelo, tipo_problema, parametros, semente)
    fluxo.fit(entradas_treino, real_treino)
    previsto_teste = fluxo.predict(entradas_teste)
    notas_teste = calcular_notas(tipo_problema, real_teste, previsto_teste)

    resultado = {
        "tipo_problema": tipo_problema,
        "notas_treino": calcular_notas(
            tipo_problema, real_treino, fluxo.predict(entradas_treino)
        ),
        "notas_teste": notas_teste,
        "notas_referencia": notas_teste
        if modelo == REFERENCIA
        else _calcular_notas_referencia(
            (entradas_treino, entradas_teste, real_treino, real_teste), tipo_problema
        ),
        "importancia": _calcular_importancia(fluxo),
        "linhas_usadas": len(entradas),
        "linhas_removidas": linhas_removidas,
    }
    if tipo_problema == CLASSIFICACAO:
        resultado["matriz_confusao"] = pd.DataFrame(
            confusion_matrix(real_teste, previsto_teste, labels=range(len(classes))),
            index=pd.Index(classes, name="Real"),
            columns=pd.Index(classes, name="Previsto"),
        )
    else:
        resultado["previsoes"] = pd.DataFrame(
            {"Real": real_teste, "Previsto": previsto_teste}
        )
    return resultado
