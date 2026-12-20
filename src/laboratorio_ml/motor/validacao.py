"""Validação cruzada: treina várias vezes com divisões diferentes dos dados."""

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold

from laboratorio_ml.motor.dados import CLASSIFICACAO, ErroLaboratorio
from laboratorio_ml.motor.modelos import REFERENCIA, validar_parametros
from laboratorio_ml.motor.treino import (
    calcular_notas,
    criar_fluxo,
    preparar_dados,
    validar_classes,
)

DOBRAS_PADRAO = 5
MINIMO_DOBRAS = 2


def _escolher_dobras(
    saidas: np.ndarray, tipo_problema: str, maximo: int = DOBRAS_PADRAO
) -> int:
    """Usa o máximo de dobras, ou menos se a classe mais rara não tiver exemplos."""
    if tipo_problema == CLASSIFICACAO:
        menor_classe = int(np.bincount(saidas).min())
    else:
        menor_classe = len(saidas)
    return min(maximo, menor_classe)


def _resumir(notas_por_dobra: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Calcula a média e o desvio de cada nota entre as dobras."""
    tabela = pd.DataFrame(notas_por_dobra)
    return {
        nome: {"media": float(tabela[nome].mean()), "desvio": float(tabela[nome].std())}
        for nome in tabela.columns
    }


def validar_cruzado(
    tabela: pd.DataFrame,
    alvo: str,
    colunas: list[str],
    tipo_problema: str,
    modelo: str,
    parametros: dict,
    semente: int,
    repeticoes: int,
    preparacao: dict | None = None,
) -> dict:
    """Treina o modelo (e o chute) em várias divisões e devolve média e desvio das notas.

    Cada dobra serve de teste uma vez. "repeticoes" refaz o sorteio das dobras.
    """
    entradas, saidas, classes, _ = preparar_dados(tabela, alvo, colunas, tipo_problema)
    if tipo_problema == CLASSIFICACAO:
        validar_classes(saidas, classes)
    return validar_em_dobras(
        entradas,
        saidas,
        tipo_problema,
        modelo,
        parametros,
        semente,
        repeticoes,
        preparacao,
    )


def validar_em_dobras(
    entradas: pd.DataFrame,
    saidas: np.ndarray,
    tipo_problema: str,
    modelo: str,
    parametros: dict,
    semente: int,
    repeticoes: int,
    preparacao: dict | None = None,
    dobras_maximas: int = DOBRAS_PADRAO,
) -> dict:
    """Faz a validação cruzada em dados já preparados (a busca usa só o treino)."""
    dobras = _escolher_dobras(saidas, tipo_problema, dobras_maximas)
    if dobras < MINIMO_DOBRAS:
        raise ErroLaboratorio("Poucos exemplos para a validação cruzada.")

    divisor_classe = (
        RepeatedStratifiedKFold if tipo_problema == CLASSIFICACAO else RepeatedKFold
    )
    divisor = divisor_classe(
        n_splits=dobras, n_repeats=repeticoes, random_state=semente
    )

    notas_modelo, notas_chute = [], []
    for indices_treino, indices_teste in divisor.split(entradas, saidas):
        validar_parametros(modelo, parametros, len(indices_treino))
        notas = {}
        for nome in {modelo, REFERENCIA}:
            fluxo = criar_fluxo(
                entradas,
                nome,
                tipo_problema,
                parametros if nome == modelo else {},
                semente,
                preparacao,
            )
            fluxo.fit(entradas.iloc[indices_treino], saidas[indices_treino])
            notas[nome] = calcular_notas(
                tipo_problema,
                saidas[indices_teste],
                fluxo.predict(entradas.iloc[indices_teste]),
            )
        notas_modelo.append(notas[modelo])
        notas_chute.append(notas[REFERENCIA])

    return {
        "dobras": dobras,
        "repeticoes": repeticoes,
        "avaliacoes": dobras * repeticoes,
        "notas_modelo": _resumir(notas_modelo),
        "notas_referencia": _resumir(notas_chute),
    }
