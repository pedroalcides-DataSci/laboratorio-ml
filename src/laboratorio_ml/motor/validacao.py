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
    TimeSeriesSplit,
    learning_curve,
)
from sklearn.pipeline import Pipeline

from laboratorio_ml.motor.dados import CLASSIFICACAO, REGRESSAO, ErroLaboratorio
from laboratorio_ml.motor.modelos import REFERENCIA, validar_parametros
from laboratorio_ml.motor.treino import (
    MEDIDA_DA_IMPORTANCIA,
    NOTA_PRINCIPAL,
    calcular_notas,
    conferir_classes_no_passado,
    criar_fluxo,
    divisao_no_tempo,
    explicar_numeros_gigantes,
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
# A validação "caiu" se terminou tanto assim abaixo do melhor ponto da curva.
QUEDA_NA_CURVA = 0.05
# Curva no tempo: o fim dos dados (esta fração) testa, e o resto treina.
FRACAO_DO_TESTE_NA_CURVA = 0.2


def _escolher_dobras(
    saidas: np.ndarray,
    tipo_problema: str,
    maximo: int = DOBRAS_PADRAO,
    no_tempo: bool = False,
) -> int:
    """Usa o máximo de dobras, ou menos se faltarem linhas.

    Na classificação, quem limita é a classe mais rara. Na regressão, cada parte testada
    precisa de 2 linhas (o R² não existe com uma só).
    """
    if tipo_problema == CLASSIFICACAO:
        return min(maximo, int(np.bincount(saidas).min()))
    partes = len(saidas) // 2
    if no_tempo:
        partes -= 1  # a primeira parte só treina, nunca é testada
    return min(maximo, partes)


def _frase_de_poucos_exemplos(
    saidas: np.ndarray, tipo_problema: str, classes: list[str]
) -> str:
    """Explica por que não há dobras. Na classificação, diz qual classe é a rara."""
    if tipo_problema != CLASSIFICACAO:
        return "Poucos exemplos para a validação cruzada."
    contagem = np.bincount(saidas)
    rara = int(contagem.argmin())
    return (
        f'A classe "{classes[rara]}" tem só {contagem[rara]} exemplo no treino, e a '
        "validação cruzada precisa de pelo menos 2 de cada classe. Diminua o tamanho "
        "do teste ou use mais dados."
    )


def _resumir(notas_por_dobra: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Calcula a média e o desvio de cada nota entre as dobras."""
    tabela = pd.DataFrame(notas_por_dobra)
    return {
        nome: {"media": float(tabela[nome].mean()), "desvio": float(tabela[nome].std())}
        for nome in tabela.columns
    }


@explicar_numeros_gigantes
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
    divisao: dict | None = None,
) -> dict:
    """Treina o modelo (e o chute) em várias divisões e devolve média e desvio das notas.

    Cada dobra serve de teste uma vez. "repeticoes" refaz o sorteio das dobras. No
    tempo, as janelas andam do passado para o futuro e não há sorteio para repetir.
    "progresso" (se houver) recebe quantos treinos já terminaram e o total.
    """
    entradas, saidas, classes, _ = preparar_dados(
        tabela, alvo, colunas, tipo_problema, divisao
    )
    if tipo_problema == CLASSIFICACAO:
        validar_classes(saidas, classes)
    escolhas = {
        "tipo_problema": tipo_problema,
        "modelo": modelo,
        "parametros": parametros,
        "semente": semente,
        "preparacao": preparacao,
        "divisao": divisao,
    }
    return validar_em_dobras(
        entradas,
        saidas,
        escolhas,
        classes=classes,
        repeticoes=repeticoes,
        progresso=progresso,
    )


def _criar_divisor(
    tipo_problema: str, dobras: int, repeticoes: int, semente: int, no_tempo: bool
):
    """Escolhe como repartir as linhas: janelas no tempo ou dobras sorteadas."""
    if no_tempo:
        return TimeSeriesSplit(n_splits=dobras)
    divisor_classe = (
        RepeatedStratifiedKFold if tipo_problema == CLASSIFICACAO else RepeatedKFold
    )
    return divisor_classe(n_splits=dobras, n_repeats=repeticoes, random_state=semente)


def _criar_fluxo_das_escolhas(
    entradas: pd.DataFrame, escolhas: dict, modelo: str
) -> Pipeline:
    """Cria o fluxo do modelo escolhido, ou o do chute (que não tem parâmetros)."""
    return criar_fluxo(
        entradas,
        modelo,
        escolhas["tipo_problema"],
        escolhas["parametros"] if modelo == escolhas["modelo"] else {},
        escolhas["semente"],
        escolhas["preparacao"],
    )


def _conferir_treino_da_dobra(
    real_treino: np.ndarray,
    escolhas: dict,
    classes: list[str],
    dobra: tuple[int, int],
    frase_do_total: str,
) -> None:
    """Gera erro se a dobra (número, total) não tem linhas ou classes para treinar."""
    no_tempo = divisao_no_tempo(escolhas.get("divisao"))
    if no_tempo and escolhas["tipo_problema"] == CLASSIFICACAO:
        conferir_classes_no_passado(real_treino, classes, dobra)
    numero, total = dobra
    validar_parametros(
        escolhas["modelo"],
        escolhas["parametros"],
        len(real_treino),
        parte=f"{'a janela' if no_tempo else 'a dobra'} {numero} de {total} da validação",
        total=frase_do_total,
    )


def _medir_dobra(
    entradas: pd.DataFrame,
    saidas: np.ndarray,
    indices_treino: np.ndarray,
    indices_teste: np.ndarray,
    escolhas: dict,
) -> dict[str, dict[str, float]]:
    """Treina o modelo e o chute em uma dobra e devolve as notas de cada um."""
    notas = {}
    for nome in {escolhas["modelo"], REFERENCIA}:
        fluxo = _criar_fluxo_das_escolhas(entradas, escolhas, nome)
        fluxo.fit(entradas.iloc[indices_treino], saidas[indices_treino])
        notas[nome] = calcular_notas(
            escolhas["tipo_problema"],
            saidas[indices_teste],
            fluxo.predict(entradas.iloc[indices_teste]),
        )
    return notas


def validar_em_dobras(
    entradas: pd.DataFrame,
    saidas: np.ndarray,
    escolhas: dict,
    *,
    classes: list[str],
    repeticoes: int = 1,
    dobras_maximas: int = DOBRAS_PADRAO,
    progresso: Callable[[int, int], None] | None = None,
    nome_do_total: str = "os dados todos têm",
) -> dict:
    """Faz a validação cruzada em dados já preparados (a busca usa só o treino).

    "escolhas" traz tipo_problema, modelo, parametros, semente, preparacao e (se houver)
    divisao. No tempo, as linhas já vêm em ordem e cada janela testa o trecho seguinte ao
    treino. "nome_do_total" começa a frase de erro que conta as linhas de "entradas".
    """
    tipo_problema = escolhas["tipo_problema"]
    no_tempo = divisao_no_tempo(escolhas.get("divisao"))
    if no_tempo:
        repeticoes = 1  # sem sorteio, repetir daria o mesmo resultado
    dobras = _escolher_dobras(saidas, tipo_problema, dobras_maximas, no_tempo)
    if dobras < MINIMO_DOBRAS:
        raise ErroLaboratorio(_frase_de_poucos_exemplos(saidas, tipo_problema, classes))
    divisor = _criar_divisor(
        tipo_problema, dobras, repeticoes, escolhas["semente"], no_tempo
    )

    notas_modelo, notas_chute = [], []
    total = dobras * repeticoes
    for posicao, (indices_treino, indices_teste) in enumerate(
        divisor.split(entradas, saidas)
    ):
        if progresso:
            progresso(posicao, total)
        _conferir_treino_da_dobra(
            saidas[indices_treino],
            escolhas,
            classes,
            (posicao + 1, total),
            f"{nome_do_total} {len(saidas)}",
        )
        notas = _medir_dobra(entradas, saidas, indices_treino, indices_teste, escolhas)
        notas_modelo.append(notas[escolhas["modelo"]])
        notas_chute.append(notas[REFERENCIA])
    if progresso:
        progresso(total, total)

    return {
        "dobras": dobras,
        "repeticoes": repeticoes,
        "avaliacoes": dobras * repeticoes,
        "no_tempo": no_tempo,
        "notas_modelo": _resumir(notas_modelo),
        "notas_referencia": _resumir(notas_chute),
    }


def _validar_menor_treino_da_curva(
    escolhas: dict, menor_treino: int, linhas: int
) -> None:
    """Confere os parâmetros contra o menor tamanho da curva, dizendo que é ele."""
    validar_parametros(
        escolhas["modelo"],
        escolhas["parametros"],
        menor_treino,
        parte="o menor tamanho da curva de aprendizado",
        total=f"os dados todos têm {linhas}",
    )


def calcular_curva_aprendizado(
    tabela: pd.DataFrame,
    alvo: str,
    colunas: list[str],
    tipo_problema: str,
    modelo: str,
    parametros: dict,
    semente: int,
    preparacao: dict | None = None,
    divisao: dict | None = None,
) -> pd.DataFrame:
    """Mede a nota do modelo com 20%, 40%... 100% das linhas (a tabela inteira).

    Devolve uma linha por tamanho, com a nota no treino e na validação (média e
    desvio entre as dobras). A nota é o F1 (classificação) ou o R² (regressão). A coluna
    "Chute" é a nota de um modelo que não aprende, nas mesmas dobras. No tempo, há uma
    divisão só (o fim testa) e a curva usa as linhas mais recentes do passado.
    """
    entradas, saidas, classes, _ = preparar_dados(
        tabela, alvo, colunas, tipo_problema, divisao
    )
    if tipo_problema == CLASSIFICACAO:
        validar_classes(saidas, classes)
    escolhas = {
        "tipo_problema": tipo_problema,
        "modelo": modelo,
        "parametros": parametros,
        "semente": semente,
        "preparacao": preparacao,
    }
    if divisao_no_tempo(divisao):
        return _calcular_curva_no_tempo(entradas, saidas, escolhas, classes=classes)
    return _calcular_curva_no_sorteio(entradas, saidas, escolhas)


def _tirar_tamanhos_que_falharam(curva: pd.DataFrame) -> pd.DataFrame:
    """Tira os tamanhos sem nota. Gera erro se sobrarem poucos para uma curva."""
    # Com poucos exemplos, um tamanho pequeno pode perder uma classe e falhar.
    curva = curva.dropna().reset_index(drop=True)
    if len(curva) < MINIMO_DOBRAS:
        raise ErroLaboratorio(
            "Não deu para calcular a curva: poucos dados para treinar com "
            "tamanhos diferentes."
        )
    return curva


def _calcular_curva_no_sorteio(
    entradas: pd.DataFrame, saidas: np.ndarray, escolhas: dict
) -> pd.DataFrame:
    """Curva de aprendizado com dobras sorteadas, as mesmas para o modelo e o chute."""
    tipo_problema = escolhas["tipo_problema"]
    dobras = _escolher_dobras(saidas, tipo_problema)
    if dobras < MINIMO_DOBRAS:
        raise ErroLaboratorio("Poucos exemplos para calcular a curva de aprendizado.")
    # O menor treino da curva precisa dar para o modelo (ex.: vizinhos do KNN).
    menor_treino = int(TAMANHOS_DA_CURVA[0] * len(saidas) * (dobras - 1) / dobras)
    _validar_menor_treino_da_curva(escolhas, menor_treino, len(saidas))

    divisor_classe = StratifiedKFold if tipo_problema == CLASSIFICACAO else KFold
    medida = MEDIDA_DA_IMPORTANCIA[tipo_problema][0]

    def calcular_notas_da_curva(fluxo):
        """Mesmas dobras e mesmos tamanhos para o modelo e para o chute."""
        return learning_curve(
            fluxo,
            entradas,
            saidas,
            train_sizes=TAMANHOS_DA_CURVA,
            cv=divisor_classe(
                n_splits=dobras, shuffle=True, random_state=escolhas["semente"]
            ),
            scoring=medida,
            shuffle=True,
            random_state=escolhas["semente"],
            error_score=np.nan,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # fitting com poucos dados avisa à toa
        tamanhos, notas_treino, notas_validacao = calcular_notas_da_curva(
            _criar_fluxo_das_escolhas(entradas, escolhas, escolhas["modelo"])
        )
        _, _, notas_do_chute = calcular_notas_da_curva(
            _criar_fluxo_das_escolhas(entradas, escolhas, REFERENCIA)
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
    return _tirar_tamanhos_que_falharam(curva)


def _calcular_curva_no_tempo(
    entradas: pd.DataFrame,
    saidas: np.ndarray,
    escolhas: dict,
    *,
    classes: list[str],
) -> pd.DataFrame:
    """Curva de aprendizado no tempo: o fim dos dados testa, o passado treina.

    Cada tamanho usa as linhas mais recentes do passado (as mais perto do teste). Como
    há uma divisão só, não há desvio entre dobras (a coluna vem zerada).
    """
    tipo_problema, modelo = escolhas["tipo_problema"], escolhas["modelo"]
    minimo_teste = max(2, round(len(saidas) * FRACAO_DO_TESTE_NA_CURVA))
    corte = len(saidas) - minimo_teste
    if corte < MINIMO_DOBRAS:
        raise ErroLaboratorio("Poucos exemplos para calcular a curva de aprendizado.")
    if tipo_problema == CLASSIFICACAO:
        conferir_classes_no_passado(saidas[:corte], classes)
    menor_treino = int(TAMANHOS_DA_CURVA[0] * corte)
    _validar_menor_treino_da_curva(escolhas, menor_treino, len(saidas))
    nota = NOTA_PRINCIPAL[tipo_problema]
    entradas_teste, real_teste = entradas.iloc[corte:], saidas[corte:]

    def medir(nome: str, quantas: int) -> tuple[float, float]:
        """Nota (treino, teste) de um modelo treinado com as últimas "quantas" linhas."""
        inicio = corte - quantas
        entradas_treino, real_treino = entradas.iloc[inicio:corte], saidas[inicio:corte]
        fluxo = _criar_fluxo_das_escolhas(entradas, escolhas, nome)
        try:
            fluxo.fit(entradas_treino, real_treino)
        except ValueError:  # um tamanho pequeno pode perder uma classe
            return np.nan, np.nan
        no_treino = calcular_notas(
            tipo_problema, real_treino, fluxo.predict(entradas_treino)
        )
        no_teste = calcular_notas(
            tipo_problema, real_teste, fluxo.predict(entradas_teste)
        )
        return no_treino[nota], no_teste[nota]

    linhas = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fracao in TAMANHOS_DA_CURVA:
            quantas = int(fracao * corte)
            treino, validacao = medir(modelo, quantas)
            chute = medir(REFERENCIA, quantas)[1]
            linhas.append((quantas, treino, 0.0, validacao, 0.0, chute))
    curva = pd.DataFrame(
        linhas,
        columns=[
            "Exemplos de treino",
            "Treino",
            "Treino (desvio)",
            "Validação",
            "Validação (desvio)",
            "Chute",
        ],
    )
    return _tirar_tamanhos_que_falharam(curva)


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
        elif ultima["Validação"] < curva["Validação"].max() - QUEDA_NA_CURVA:
            frases.append(
                "A linha de validação caiu em relação ao melhor ponto: com mais linhas "
                "a nota piorou. Isso costuma acontecer quando os dados antigos são "
                "diferentes dos recentes, ou quando há poucos dados."
            )
        else:
            frases.append(
                "A linha de validação já parou de subir: juntar mais dados parecidos "
                "deve ajudar pouco."
            )
    return frases
