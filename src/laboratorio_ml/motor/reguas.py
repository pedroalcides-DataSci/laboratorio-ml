"""Réguas: respostas simples para saber se um modelo vale a complicação."""

import numpy as np
from sklearn.pipeline import Pipeline

# No máximo 3 perguntas ao todo (2 níveis), e cada resposta vem de 5 linhas ou mais.
PARAMETROS_DA_ARVORE_PEQUENA = {"profundidade_maxima": 2, "minimo_por_folha": 5}
# Parte final do treino que o chute recente usa: 1 linha em cada 5, no mínimo 2.
PARTES_DO_TREINO = 5
MINIMO_DE_LINHAS_RECENTES = 2
ALGARISMOS_DO_LIMITE = 6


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
    if abs(resposta) >= 100:
        texto = f"{resposta:,.1f}"
    elif abs(resposta) >= 1:
        texto = f"{resposta:.2f}"
    else:
        texto = f"{resposta:.4g}"
    return texto.translate(str.maketrans(",.", ".,"))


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


def extrair_regra(fluxo: Pipeline, classes: list[str]) -> dict:
    """Transforma a árvore treinada em perguntas encadeadas, com a resposta no fim.

    Cada nó é {"resposta": ...} ou {"coluna", "tipo", "valor", "sim", "nao"}.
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
        if tipo == "ate":
            valor, sim, nao = float(arvore.threshold[no]), esquerda, direita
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
            "sim": lado_sim,
            "nao": lado_nao,
        }

    return montar(0)


def _escrever_pergunta(no: dict) -> str:
    coluna = " ".join(str(no["coluna"]).split())  # sem quebras de linha no nome
    if no["tipo"] == "ate":
        limite = np.format_float_positional(
            no["valor"], precision=ALGARISMOS_DO_LIMITE, fractional=False, trim="-"
        )
        return f"{coluna} até {limite.replace('.', ',')}?"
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
