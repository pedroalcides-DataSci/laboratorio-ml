"""Réguas: respostas simples para saber se um modelo vale a complicação."""

from decimal import Decimal

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from laboratorio_ml.motor.guardados import eh_numero_finito

# No máximo 3 perguntas ao todo (2 níveis), e cada resposta vem de 5 linhas ou mais.
PARAMETROS_DA_ARVORE_PEQUENA = {"profundidade_maxima": 2, "minimo_por_folha": 5}
# Parte final do treino que o chute recente usa: 1 linha em cada 5, no mínimo 2.
PARTES_DO_TREINO = 5
MINIMO_DE_LINHAS_RECENTES = 2
ALGARISMOS_DO_NUMERO_PEQUENO = 4
# A árvore do scikit-learn lê cada número com uns 7 algarismos (float32), e isso deixa uma
# sobra no limite: 5,1800003 em vez de 5,18. Daqui para cima, a sobra não aparece nas
# casas decimais, e tirá-la estragaria a parte inteira.
MAIOR_LIMITE_COM_SOBRA = 1_000_000
NUMERO_BRASILEIRO = str.maketrans(",.", ".,")


def resposta_do_chute(real_treino: np.ndarray, classes: list[str]) -> str | float:
    """O que o chute responde em qualquer linha: a classe mais comum, ou a média."""
    if classes:
        return classes[int(np.bincount(real_treino).argmax())]
    return float(np.mean(real_treino))


def resposta_recente(real_treino: np.ndarray) -> tuple[float, int]:
    """A média só das linhas de treino mais recentes, e quantas linhas foram."""
    linhas = max(MINIMO_DE_LINHAS_RECENTES, len(real_treino) // PARTES_DO_TREINO)
    return float(np.mean(real_treino[-linhas:])), linhas


def escrever_resposta(resposta: object) -> str:
    """Escreve o que uma régua respondeu: "não" (com aspas) ou um número como 250,3."""
    if not isinstance(resposta, int | float):
        return f'"{resposta}"'
    if not eh_numero_finito(resposta):  # só num backup malformado
        return "número inválido"
    if abs(resposta) >= 100:
        texto = f"{resposta:,.1f}"
    elif abs(resposta) >= 1:
        texto = f"{resposta:.2f}"
    else:
        # Por extenso: 0,00003417, e não 3,417e-05. O "+ 0.0" evita o "-0".
        texto = np.format_float_positional(
            resposta + 0.0,
            precision=ALGARISMOS_DO_NUMERO_PEQUENO,
            fractional=False,
            trim="-",
        )
    return texto.translate(NUMERO_BRASILEIRO)


def _descrever_entradas(fluxo: Pipeline) -> list[tuple[str, str, object]]:
    """O que cada número que a árvore recebe quer dizer: (coluna, tipo, valor).

    Segue a ordem da preparação: primeiro as colunas de números, depois uma entrada
    0 ou 1 para cada categoria das colunas de texto.
    """
    (_, _, numericas), (_, codificador, textos) = fluxo.named_steps[
        "preparacao"
    ].transformers_[:2]
    entradas = [(coluna, "ate", None) for coluna in numericas]
    for posicao, coluna in enumerate(textos):
        raras = codificador.infrequent_categories_[posicao]
        raras = set() if raras is None else set(raras)
        entradas += [
            (coluna, "igual", categoria)
            for categoria in codificador.categories_[posicao]
            if categoria not in raras
        ]
        if raras:
            entradas.append((coluna, "rara", None))
    return entradas


def _so_tem_zero_e_um(valores: pd.Series) -> bool:
    return bool(valores.dropna().isin([0, 1]).all())


def _tem_casas_decimais(valores: pd.Series) -> bool:
    return bool((valores.dropna() % 1 != 0).any())


def extrair_regra(
    fluxo: Pipeline, classes: list[str], entradas_treino: pd.DataFrame
) -> dict:
    """Transforma a árvore treinada em perguntas encadeadas, com a resposta no fim.

    Cada nó é {"resposta": ...} ou {"coluna", "tipo", "valor", "sim", "nao"}. Nas
    perguntas "até", "milhar" diz se o limite ganha ponto de milhar: só nas colunas com
    casas decimais, porque uma de inteiros pode ser um ano ou um código.
    """
    modelo = fluxo.named_steps["modelo"]
    arvore = modelo.tree_
    entradas = _descrever_entradas(fluxo)

    def montar(no: int) -> dict:
        esquerda, direita = arvore.children_left[no], arvore.children_right[no]
        if esquerda == -1:
            if classes:
                codigo = modelo.classes_[int(np.argmax(arvore.value[no][0]))]
                return {"resposta": classes[int(codigo)]}
            return {"resposta": float(arvore.value[no][0][0])}
        coluna, tipo, valor = entradas[arvore.feature[no]]
        milhar = False
        if tipo == "ate":
            valor, sim, nao = float(arvore.threshold[no]), esquerda, direita
            milhar = _tem_casas_decimais(entradas_treino[coluna])
            if not milhar and float(np.float32(valor)) > valor:
                # A árvore arredonda inteiros de 8 algarismos ou mais: o próprio limite
                # (20240215) vira 20240216 e cai no "não".
                valor -= 1
            if _so_tem_zero_e_um(entradas_treino[coluna]):
                tipo, valor = "igual", 0  # "é 0?" é mais claro que "até 0,5?"
        else:  # entrada 0 ou 1: o "sim" é o lado do 1
            sim, nao = direita, esquerda
        lado_sim, lado_nao = montar(sim), montar(nao)
        # Pergunta que leva à mesma resposta dos dois lados não muda nada: sai.
        if "resposta" in lado_sim and lado_sim == lado_nao:
            return lado_sim
        return {
            "coluna": coluna,
            "tipo": tipo,
            "valor": valor,
            "milhar": milhar,
            "sim": lado_sim,
            "nao": lado_nao,
        }

    return montar(0)


def _tirar_a_sobra(limite: float) -> str:
    """O limite com menos algarismos, mas ainda o mesmo número para a árvore.

    Arredondar mais do que isso mandaria linhas para o lado errado da pergunta.
    """
    sobra = 0.0
    if abs(limite) < MAIOR_LIMITE_COM_SOBRA:
        sobra = float(np.spacing(np.float32(abs(limite))))
    for algarismos in range(1, 18):
        texto = np.format_float_positional(
            limite + 0.0, precision=algarismos, fractional=False, trim="-"
        )
        if abs(float(texto) - limite) <= sobra:
            break
    return texto


def _escrever_limite(limite: float, milhar: bool) -> str:
    limite_exato = Decimal(_tirar_a_sobra(limite))
    return f"{limite_exato:{',' if milhar else ''}f}".translate(NUMERO_BRASILEIRO)


def _escrever_pergunta(no: dict) -> str:
    coluna = " ".join(str(no["coluna"]).split())  # sem quebras de linha no nome
    if no["tipo"] == "ate":
        limite = _escrever_limite(no["valor"], no["milhar"])
        return f"{coluna} até {limite}?"
    if no["tipo"] == "rara":
        return f"{coluna} é uma categoria rara?"
    return f"{coluna} é {' '.join(str(no['valor']).split())}?"


def _escrever_no(no: dict) -> list[str]:
    if "resposta" in no:
        return [f"responde {escrever_resposta(no['resposta'])}"]
    linhas = [_escrever_pergunta(no)]
    for rotulo, lado in (("sim", "sim"), ("não", "nao")):
        primeira, *resto = _escrever_no(no[lado])
        linhas.append(f"  {rotulo} → {primeira}")
        linhas += [f"      {linha}" for linha in resto]
    return linhas


def escrever_regra(regra: dict) -> list[str]:
    """Escreve a regra em português, uma linha por pergunta ou resposta."""
    if "resposta" in regra:
        resposta = escrever_resposta(regra["resposta"])
        return [f"Sempre responde {resposta}: nenhuma pergunta ajudou."]
    return _escrever_no(regra)
