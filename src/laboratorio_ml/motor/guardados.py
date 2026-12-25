"""Transforma os gráficos de um treino em dicionários para o histórico, e de volta."""

import math

import numpy as np
import pandas as pd

# Com muitas classes a matriz fica ilegível na tela e faz o banco crescer demais.
MAXIMO_CLASSES_GUARDADAS = 30


def eh_numero_finito(valor: object) -> bool:
    """Diz se dá para mostrar o valor como número.

    Um backup malformado pode trazer texto, infinito ou um inteiro com centenas de
    algarismos, que o Python lê mas não cabe em conta nenhuma.
    """
    if not isinstance(valor, int | float) or isinstance(valor, bool):
        return False
    try:
        return math.isfinite(valor)
    except OverflowError:
        return False


def matriz_para_dicionario(matriz: pd.DataFrame | None) -> dict:
    """Guarda a matriz de confusão. Vazio se não há matriz ou há classes demais."""
    if matriz is None or len(matriz) > MAXIMO_CLASSES_GUARDADAS:
        return {}
    return {
        "classes": [str(classe) for classe in matriz.index],
        "contagens": matriz.to_numpy().tolist(),
    }


def dicionario_para_matriz(guardada: dict) -> pd.DataFrame | None:
    """Monta de volta a matriz de confusão. None se não foi guardada ou está quebrada."""
    try:
        classes = [str(classe) for classe in guardada["classes"]]
        if len(set(classes)) < len(classes):
            return None  # o gráfico não separaria duas classes de mesmo nome
        contagens = np.array(guardada["contagens"], dtype=int)
        return pd.DataFrame(
            contagens,
            index=pd.Index(classes, name="Real"),
            columns=pd.Index(classes, name="Previsto"),
        )
    except KeyError, TypeError, ValueError, OverflowError:
        return None


def importancia_para_dicionario(
    importancia: pd.Series, desvio: pd.Series, medida: str
) -> dict:
    """Guarda a importância das colunas. Vazio se o modelo não tem ranking."""
    if importancia.empty:
        return {}
    return {
        "medida": medida,
        "colunas": [str(coluna) for coluna in importancia.index],
        "valores": [float(valor) for valor in importancia],
        "desvios": [float(valor) for valor in desvio.reindex(importancia.index)],
    }


def dicionario_para_importancia(
    guardada: dict,
) -> tuple[pd.Series, pd.Series, str] | None:
    """Monta de volta a importância, o desvio e o nome da nota. None se não der."""
    try:
        colunas = [str(coluna) for coluna in guardada["colunas"]]
        valores = pd.Series(guardada["valores"], index=colunas, dtype=float)
        desvios = pd.Series(guardada["desvios"], index=colunas, dtype=float)
        return valores, desvios, str(guardada["medida"])
    except KeyError, TypeError, ValueError, OverflowError:
        return None
