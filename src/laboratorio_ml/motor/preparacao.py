"""Como os dados são preparados antes do modelo: vazios, escala e textos."""

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

MAXIMO_CATEGORIAS_POR_COLUNA = 30

# A tela monta um seletor para cada escolha: "valores" liga o código ao texto mostrado.
OPCOES = {
    "numeros_vazios": {
        "rotulo": "Números vazios",
        "valores": {
            "mediana": "Preencher com a mediana",
            "media": "Preencher com a média",
            "zero": "Preencher com zero",
        },
    },
    "escala": {
        "rotulo": "Escala dos números",
        "valores": {
            "nenhuma": "Nenhuma (como está)",
            "padronizar": "Padronizar (média 0, desvio 1)",
            "zero_a_um": "De 0 a 1",
        },
    },
    "textos": {
        "rotulo": "Textos",
        "valores": {
            "colunas_0_1": "Uma coluna de 0 e 1 por categoria",
            "numeros_em_ordem": "Um número por categoria",
        },
    },
}

# Padrão dos treinos novos. Padronizar ajuda os modelos sensíveis à escala (KNN, linear)
# e quase não muda nada para as árvores.
PADRAO_NOVO = {
    "numeros_vazios": "mediana",
    "escala": "padronizar",
    "textos": "colunas_0_1",
}
# A preparação da árvore pequena: as perguntas dela saem nas unidades do arquivo.
PADRAO_SEM_ESCALA = PADRAO_NOVO | {"escala": "nenhuma"}


def eh_numerica(valores: pd.Series) -> bool:
    """Diz se a coluna é de números (verdadeiro/falso conta como texto)."""
    return is_numeric_dtype(valores) and not is_bool_dtype(valores)


def _nome_da_coluna_original(coluna: str, categoria: object) -> str:
    """Faz as colunas de 0 e 1 guardarem o nome da coluna de onde vieram."""
    return str(coluna)


def _criar_tratamento_numeros(preparacao: dict) -> Pipeline:
    if preparacao["numeros_vazios"] == "zero":
        preenchimento = SimpleImputer(
            strategy="constant", fill_value=0, keep_empty_features=True
        )
    else:
        estrategia = {"mediana": "median", "media": "mean"}[
            preparacao["numeros_vazios"]
        ]
        preenchimento = SimpleImputer(strategy=estrategia, keep_empty_features=True)
    escala = {
        "nenhuma": "passthrough",
        "padronizar": StandardScaler(),
        "zero_a_um": MinMaxScaler(),
    }[preparacao["escala"]]
    return Pipeline([("preencher", preenchimento), ("escala", escala)])


def _criar_tratamento_textos(preparacao: dict):
    if preparacao["textos"] == "numeros_em_ordem":
        # Categoria nova no teste vira -1 em vez de quebrar.
        return OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            max_categories=MAXIMO_CATEGORIAS_POR_COLUNA,
        )
    return OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        max_categories=MAXIMO_CATEGORIAS_POR_COLUNA,
        sparse_output=False,
        feature_name_combiner=_nome_da_coluna_original,
    )


def criar_preparacao(entradas: pd.DataFrame, preparacao: dict) -> ColumnTransformer:
    """Monta a preparação: números de um jeito, textos de outro."""
    numericas = [c for c in entradas.columns if eh_numerica(entradas[c])]
    textos = [c for c in entradas.columns if c not in numericas]
    return ColumnTransformer(
        [
            ("numero", _criar_tratamento_numeros(preparacao), numericas),
            ("texto", _criar_tratamento_textos(preparacao), textos),
        ]
    )
