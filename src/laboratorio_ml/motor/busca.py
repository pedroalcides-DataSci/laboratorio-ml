"""Busca de parâmetros: testa várias combinações e ranqueia pela validação cruzada."""

import math
import warnings
from collections.abc import Callable
from decimal import Decimal
from itertools import product

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from laboratorio_ml.motor.dados import CLASSIFICACAO, ErroLaboratorio
from laboratorio_ml.motor.guardados import matriz_para_dicionario
from laboratorio_ml.motor.modelos import validar_parametros
from laboratorio_ml.motor.treino import (
    METRICAS,
    avisos_do_teste,
    calcular_notas,
    calcular_notas_referencia,
    calcular_reguas,
    conferir_classes_no_passado,
    conferir_teste,
    criar_fluxo,
    dividir_treino_teste,
    divisao_no_tempo,
    explicar_numeros_gigantes,
    medir_o_treino,
    montar_matriz_confusao,
    preparar_dados,
    traduzir_avisos,
    validar_classes,
)
from laboratorio_ml.motor.validacao import validar_em_dobras

LIMITE_COMBINACOES = 30
DOBRAS_BUSCA = 3


def valores_da_faixa(
    regra: dict, minimo: float, maximo: float, quantidade: int
) -> list:
    """Escolhe valores igualmente espaçados entre o mínimo e o máximo do parâmetro.

    Inteiros continuam inteiros, e decimais são arredondados nas casas do passo (passo
    0,01 = duas casas). Os valores não precisam ser múltiplos do passo: de 10 a 500 em
    3 valores saem 10, 255 e 500. Valores repetidos são tirados.
    """
    if quantidade <= 1 or minimo == maximo:
        return [minimo]
    brutos = np.linspace(minimo, maximo, quantidade)
    passo = regra["passo"]
    if isinstance(passo, int):
        valores = [round(valor) for valor in brutos]
    else:
        casas = max(0, -Decimal(str(passo)).as_tuple().exponent)
        valores = [round(float(valor), casas) for valor in brutos]
    return list(dict.fromkeys(valores))


def contar_combinacoes(faixas: dict[str, list]) -> int:
    """Quantas combinações as faixas geram (0 se não houver nenhuma faixa)."""
    if not faixas:
        return 0
    return math.prod(len(valores) for valores in faixas.values())


def gerar_combinacoes(faixas: dict[str, list]) -> list[dict]:
    """Todas as combinações de valores. Gera erro se não houver ou se forem demais."""
    if not faixas or any(not valores for valores in faixas.values()):
        raise ErroLaboratorio("Escolha pelo menos um parâmetro para variar.")
    total = contar_combinacoes(faixas)
    if total > LIMITE_COMBINACOES:
        raise ErroLaboratorio(
            f"Essa busca teria {total} combinações, e o limite é {LIMITE_COMBINACOES}. "
            "Escolha menos valores ou varie menos parâmetros."
        )
    nomes = list(faixas)
    return [dict(zip(nomes, valores)) for valores in product(*faixas.values())]


def _chave_do_ranking(tentativa: dict, nota: str, maior_e_melhor: bool) -> tuple:
    """Ordena pela média da validação; empata pelo menor desvio. Nota vazia vai por último."""
    validado = tentativa["validacao"]["notas_modelo"][nota]
    media, desvio = validado["media"], validado["desvio"]
    if math.isnan(media):
        return (1, 0.0, 0.0)
    return (
        0,
        -media if maior_e_melhor else media,
        0.0 if math.isnan(desvio) else desvio,
    )


def _testar_combinacao(
    parametros: dict,
    dados_treino: tuple,
    dados_teste: tuple,
    escolhas: dict,
    classes: list[str],
) -> dict:
    """Treina uma combinação: validação cruzada no treino e notas no treino e no teste."""
    entradas_treino, real_treino = dados_treino
    entradas_teste, real_teste = dados_teste
    modelo, tipo = escolhas["modelo"], escolhas["tipo_problema"]
    validar_parametros(modelo, parametros, len(entradas_treino))
    validacao = validar_em_dobras(
        entradas_treino,
        real_treino,
        tipo,
        modelo,
        parametros,
        escolhas["semente"],
        1,
        escolhas["preparacao"],
        DOBRAS_BUSCA,
        divisao=escolhas.get("divisao"),
        classes=classes,
        nome_do_total="o treino todo tem",
    )
    fluxo = criar_fluxo(
        entradas_treino,
        modelo,
        tipo,
        parametros,
        escolhas["semente"],
        escolhas["preparacao"],
    )
    segundos = medir_o_treino(fluxo, entradas_treino, real_treino)
    previsto_teste = fluxo.predict(entradas_teste)
    matriz = None
    if tipo == CLASSIFICACAO:
        matriz = montar_matriz_confusao(real_teste, previsto_teste, classes)
    return {
        "parametros": parametros,
        "segundos_treino": segundos,
        "notas_treino": calcular_notas(
            tipo, real_treino, fluxo.predict(entradas_treino)
        ),
        "notas_teste": calcular_notas(tipo, real_teste, previsto_teste),
        "validacao": validacao,
        "matriz_confusao": matriz_para_dicionario(matriz),
    }


@explicar_numeros_gigantes
def executar_busca(
    tabela: pd.DataFrame,
    escolhas: dict,
    parametros_fixos: dict,
    faixas: dict[str, list],
    nota_principal: str,
    progresso: Callable[[int, int], None] | None = None,
) -> dict:
    """Testa cada combinação e ordena as tentativas pela nota da validação cruzada.

    "escolhas" traz alvo, colunas, tipo_problema, modelo, tamanho_teste, semente,
    preparacao e (se houver) divisao, como no treino normal. A validação cruzada usa só
    os dados de treino: o teste fica guardado para conferir o resultado, sem
    influenciar a escolha. No tempo, o teste é o fim dos dados e as janelas andam no tempo.
    """
    combinacoes = gerar_combinacoes(faixas)
    tipo = escolhas["tipo_problema"]
    if nota_principal not in METRICAS[tipo]:
        raise ErroLaboratorio(f"A nota {nota_principal} não existe neste problema.")
    maior_e_melhor = METRICAS[tipo][nota_principal][2]

    divisao_escolhida = escolhas.get("divisao")
    entradas, saidas, classes, removidas = preparar_dados(
        tabela, escolhas["alvo"], escolhas["colunas"], tipo, divisao_escolhida
    )
    if tipo == CLASSIFICACAO:
        validar_classes(saidas, classes, escolhas["tamanho_teste"])
    divisao = dividir_treino_teste(
        entradas,
        saidas,
        tipo,
        escolhas["tamanho_teste"],
        escolhas["semente"],
        divisao_escolhida,
    )
    entradas_treino, entradas_teste, real_treino, real_teste = divisao
    if tipo == CLASSIFICACAO and divisao_no_tempo(divisao_escolhida):
        conferir_classes_no_passado(real_treino, classes)
    conferir_teste(
        real_teste, saidas, tipo, classes, divisao_no_tempo(divisao_escolhida)
    )
    notas_chute = calcular_notas_referencia(divisao, tipo, escolhas["preparacao"])
    reguas = calcular_reguas(
        divisao, classes, tipo, divisao_no_tempo(divisao_escolhida)
    )

    tentativas = []
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always", ConvergenceWarning)
        for posicao, combinacao in enumerate(combinacoes):
            if progresso:
                progresso(posicao, len(combinacoes))
            tentativa = _testar_combinacao(
                parametros_fixos | combinacao,
                (entradas_treino, real_treino),
                (entradas_teste, real_teste),
                escolhas,
                classes,
            )
            tentativa["notas_referencia"] = notas_chute
            tentativa["reguas"] = reguas
            tentativas.append(tentativa)
    if progresso:
        progresso(len(combinacoes), len(combinacoes))

    tentativas.sort(key=lambda t: _chave_do_ranking(t, nota_principal, maior_e_melhor))
    return {
        "tentativas": tentativas,
        "nota_principal": nota_principal,
        "maior_e_melhor": maior_e_melhor,
        "reguas": reguas,
        "dobras": tentativas[0]["validacao"]["dobras"],
        "linhas_usadas": len(entradas),
        "linhas_removidas": removidas,
        "avisos": traduzir_avisos(avisos) + avisos_do_teste(real_teste, tipo, classes),
    }
