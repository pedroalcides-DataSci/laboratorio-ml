"""Versões do app e das bibliotecas: o que está instalado e o que mudou."""

import platform
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd
import sklearn
import xgboost

NOME_DO_APP = "laboratorio-ml"
# Na ordem em que aparecem na tela.
NOMES = [NOME_DO_APP, "scikit-learn", "xgboost", "pandas", "numpy", "python"]


def versoes_das_bibliotecas() -> dict[str, str]:
    """As versões que mudam o comportamento de um modelo salvo."""
    return {
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
    }


def versoes_atuais() -> dict[str, str]:
    """As versões das bibliotecas mais a do próprio app."""
    try:
        do_app = {NOME_DO_APP: version(NOME_DO_APP)}
    except PackageNotFoundError:  # código rodando sem o pacote instalado
        do_app = {}
    return do_app | versoes_das_bibliotecas()


def comparar_versoes(antes: dict, agora: dict[str, str]) -> list[str]:
    """Lista o que mudou, por exemplo "pandas 2.0.0 (agora 3.1.2)".

    No scikit-learn qualquer mudança conta; nas outras, só a versão maior ou menor
    (1.2 para 1.3), senão toda atualização pequena daria aviso. O que não foi guardado
    antes fica de fora.
    """
    diferentes = []
    for nome, atual in agora.items():
        antiga = antes.get(nome)
        if antiga is None:
            continue
        antiga = str(antiga)
        if nome == "scikit-learn":
            mudou = antiga != atual
        else:
            mudou = antiga.split(".")[:2] != atual.split(".")[:2]
        if mudou:
            diferentes.append(f"{nome} {antiga} (agora {atual})")
    return diferentes
