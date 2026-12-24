"""Réguas: respostas simples para saber se um modelo vale a complicação."""

import numpy as np


def resposta_do_chute(real_treino: np.ndarray, classes: list[str]) -> str | float:
    """O que o chute responde em qualquer linha: a classe mais comum, ou a média."""
    if classes:
        return classes[int(np.bincount(real_treino).argmax())]
    return float(np.mean(real_treino))
