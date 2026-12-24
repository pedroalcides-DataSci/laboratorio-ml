"""Réguas: respostas simples para saber se um modelo vale a complicação."""

import numpy as np


def resposta_do_chute(real_treino: np.ndarray, classes: list[str]) -> str | float:
    """O que o chute responde em qualquer linha: a classe mais comum, ou a média."""
    if classes:
        return classes[int(np.bincount(real_treino).argmax())]
    return float(np.mean(real_treino))


# Parte final do treino que o chute recente usa: 1 linha em cada 5, no mínimo 2.
PARTES_DO_TREINO = 5
MINIMO_DE_LINHAS_RECENTES = 2


def resposta_recente(real_treino: np.ndarray) -> tuple[float, int]:
    """A média só das linhas de treino mais recentes, e quantas linhas foram."""
    linhas = max(MINIMO_DE_LINHAS_RECENTES, len(real_treino) // PARTES_DO_TREINO)
    return float(np.mean(real_treino[-linhas:])), linhas
