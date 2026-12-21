"""Validação cruzada: treina várias vezes com divisões diferentes dos dados."""

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    learning_curve,
)

from laboratorio_ml.motor.dados import CLASSIFICACAO, REGRESSAO, ErroLaboratorio
from laboratorio_ml.motor.modelos import REFERENCIA, validar_parametros
from laboratorio_ml.motor.treino import (
    MEDIDA_DA_IMPORTANCIA,
    calcular_notas,
    criar_fluxo,
    preparar_dados,
    validar_classes,
)

DOBRAS_PADRAO = 5
MINIMO_DOBRAS = 2
TAMANHOS_DA_CURVA = np.linspace(0.2, 1.0, 5)  # fração dos dados de treino usada
# Abaixo disto a nota de validação é "baixa" (F1 e R² não têm a mesma régua).
NOTA_BAIXA = {CLASSIFICACAO: 0.7, REGRESSAO: 0.5}
# Validação até esta distância acima do chute: o modelo "quase não ganha" dele.
MARGEM_SOBRE_O_CHUTE = 0.05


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
    progresso: Callable[[int, int], None] | None = None,
) -> dict:
    """Treina o modelo (e o chute) em várias divisões e devolve média e desvio das notas.

    Cada dobra serve de teste uma vez. "repeticoes" refaz o sorteio das dobras.
    "progresso" (se houver) recebe quantos treinos já terminaram e o total.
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
        progresso=progresso,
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
    progresso: Callable[[int, int], None] | None = None,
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
    total = dobras * repeticoes
    for posicao, (indices_treino, indices_teste) in enumerate(
        divisor.split(entradas, saidas)
    ):
        if progresso:
            progresso(posicao, total)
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
    if progresso:
        progresso(total, total)

    return {
        "dobras": dobras,
        "repeticoes": repeticoes,
        "avaliacoes": dobras * repeticoes,
        "notas_modelo": _resumir(notas_modelo),
        "notas_referencia": _resumir(notas_chute),
    }


def calcular_curva_aprendizado(
    tabela: pd.DataFrame,
    alvo: str,
    colunas: list[str],
    tipo_problema: str,
    modelo: str,
    parametros: dict,
    semente: int,
    preparacao: dict | None = None,
) -> pd.DataFrame:
    """Mede a nota do modelo com 20%, 40%... 100% das linhas (a tabela inteira).

    Devolve uma linha por tamanho, com a nota no treino e na validação (média e
    desvio entre as dobras). A nota é o F1 (classificação) ou o R² (regressão). A coluna
    "Chute" é a nota de um modelo que não aprende, nas mesmas dobras.
    """
    entradas, saidas, classes, _ = preparar_dados(tabela, alvo, colunas, tipo_problema)
    if tipo_problema == CLASSIFICACAO:
        validar_classes(saidas, classes)
    dobras = _escolher_dobras(saidas, tipo_problema)
    if dobras < MINIMO_DOBRAS:
        raise ErroLaboratorio("Poucos exemplos para calcular a curva de aprendizado.")
    # O menor treino da curva precisa dar para o modelo (ex.: vizinhos do KNN).
    menor_treino = int(TAMANHOS_DA_CURVA[0] * len(saidas) * (dobras - 1) / dobras)
    validar_parametros(modelo, parametros, menor_treino)

    divisor_classe = StratifiedKFold if tipo_problema == CLASSIFICACAO else KFold
    medida = MEDIDA_DA_IMPORTANCIA[tipo_problema][0]

    def calcular_notas_da_curva(fluxo):
        """Mesmas dobras e mesmos tamanhos para o modelo e para o chute."""
        return learning_curve(
            fluxo,
            entradas,
            saidas,
            train_sizes=TAMANHOS_DA_CURVA,
            cv=divisor_classe(n_splits=dobras, shuffle=True, random_state=semente),
            scoring=medida,
            shuffle=True,
            random_state=semente,
            error_score=np.nan,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # fitting com poucos dados avisa à toa
        tamanhos, notas_treino, notas_validacao = calcular_notas_da_curva(
            criar_fluxo(
                entradas, modelo, tipo_problema, parametros, semente, preparacao
            )
        )
        _, _, notas_do_chute = calcular_notas_da_curva(
            criar_fluxo(entradas, REFERENCIA, tipo_problema, {}, 0, preparacao)
        )
    curva = pd.DataFrame(
        {
            "Exemplos de treino": tamanhos,
            "Treino": notas_treino.mean(axis=1),
            "Treino (desvio)": notas_treino.std(axis=1),
            "Validação": notas_validacao.mean(axis=1),
            "Validação (desvio)": notas_validacao.std(axis=1),
            "Chute": notas_do_chute.mean(axis=1),
        }
    )
    # Com poucos exemplos, um tamanho pequeno pode perder uma classe e falhar.
    curva = curva.dropna().reset_index(drop=True)
    if len(curva) < MINIMO_DOBRAS:
        raise ErroLaboratorio(
            "Não deu para calcular a curva: poucos dados para treinar com "
            "tamanhos diferentes."
        )
    return curva


def interpretar_curva(
    curva: pd.DataFrame, tipo_problema: str = CLASSIFICACAO
) -> list[str]:
    """Frases simples sobre o que a curva mostra (chute, distância entre as linhas e tendência)."""
    ultima = curva.iloc[-1]
    distancia = ultima["Treino"] - ultima["Validação"]
    frases = []
    # Curvas sem a coluna "Chute" (de versões antigas) pulam esta checagem.
    if (
        "Chute" in curva
        and ultima["Validação"] <= ultima["Chute"] + MARGEM_SOBRE_O_CHUTE
    ):
        frases.append(
            "A linha de validação quase não passa do chute (a linha tracejada): o modelo "
            "ainda não aprendeu nada útil. Revise as colunas, ou tente outro modelo."
        )
    elif distancia > 0.1:
        frases.append(
            "As linhas estão distantes: o modelo vai muito melhor no treino do que na "
            "validação, sinal de que decorou os exemplos (sobreajuste). Mais dados, ou "
            "um modelo mais simples, costumam ajudar."
        )
    elif ultima["Validação"] < NOTA_BAIXA[tipo_problema]:
        frases.append(
            "As linhas estão juntas, mas baixas: o modelo talvez seja simples demais "
            "para estes dados. Um modelo mais forte ou mais colunas podem ajudar."
        )
    else:
        frases.append("As linhas estão juntas e altas: o modelo generaliza bem.")
    if len(curva) >= 2:
        ganho = ultima["Validação"] - curva.iloc[-2]["Validação"]
        if ganho > 0.01:
            frases.append(
                "A linha de validação ainda sobe no fim: com mais dados, a nota "
                "provavelmente melhoraria."
            )
        else:
            frases.append(
                "A linha de validação já parou de subir: juntar mais dados parecidos "
                "deve ajudar pouco."
            )
    return frases
