"""Separa treino e teste, treina o modelo e calcula as notas."""

import inspect
import math
import time
import warnings
from collections.abc import Callable
from functools import wraps

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from laboratorio_ml.motor.dados import (
    CLASSIFICACAO,
    REGRESSAO,
    ErroLaboratorio,
    tirar_casas_de_inteiros,
)
from laboratorio_ml.motor.modelos import (
    ARVORE_DECISAO,
    RANDOM_FOREST,
    REFERENCIA,
    criar_modelo,
    validar_parametros,
)
from laboratorio_ml.motor.preparacao import (
    PADRAO_NOVO,
    PADRAO_SEM_ESCALA,
    criar_preparacao,
    eh_numerica,
)
from laboratorio_ml.motor.reguas import (
    PARAMETROS_DA_ARVORE_PEQUENA,
    escrever_regra,
    extrair_regra,
    resposta_do_chute,
    resposta_recente,
)

MEDIA_MACRO = {"average": "macro", "zero_division": 0}

# Para cada nota: a função que calcula, as opções dela e se "maior é melhor".
METRICAS = {
    CLASSIFICACAO: {
        "Acurácia": (accuracy_score, {}, True),
        "Precisão": (precision_score, MEDIA_MACRO, True),
        "Recall": (recall_score, MEDIA_MACRO, True),
        "F1": (f1_score, MEDIA_MACRO, True),
    },
    REGRESSAO: {
        "MAE": (mean_absolute_error, {}, False),
        "RMSE": (root_mean_squared_error, {}, False),
        "R²": (r2_score, {}, True),
    },
}

# Na importância por permutação (e na curva de aprendizado), a nota que "cai" quando a
# coluna é embaralhada. Na classificação é o F1, e não a acurácia: com classes
# desiguais a acurácia quase não se mexe quando a coluna que acha a classe rara some.
MEDIDA_DA_IMPORTANCIA = {
    CLASSIFICACAO: (make_scorer(f1_score, **MEDIA_MACRO), "F1"),
    REGRESSAO: ("r2", "R²"),
}
# Árvores e XGBoost guardam os números com menos algarismos: acima disto, não cabem.
MAIOR_NUMERO_DAS_ARVORES = float(np.finfo(np.float32).max)
MAXIMO_LINHAS_IMPORTANCIA = 2000  # com mais linhas, usa uma amostra para não demorar
REPETICOES_IMPORTANCIA = 5
# Acima de (linhas × colunas) isto, usar todos os núcleos compensa (medido no cálculo).
CELULAS_PARA_USAR_VARIOS_NUCLEOS = 20_000

# A nota que resume o resultado nos avisos (as outras notas contam a mesma história).
NOTA_PRINCIPAL = {CLASSIFICACAO: "F1", REGRESSAO: "R²"}
MARGEM_DE_EMPATE_COM_O_CHUTE = 0.01
DISTANCIA_TREINO_TESTE = 0.15  # treino acima do teste por mais que isto: avisa

MINIMO_LINHAS = 10
MINIMO_LINHAS_NO_TESTE = 2  # com menos, o R² nem existe
LINHAS_NO_TESTE_PARA_AVISAR = 5  # com menos, as notas oscilam muito
TEXTO_VAZIO = "(vazio)"

# Como separar treino e teste: sorteando as linhas ou pelo tempo (o passado treina e o
# futuro testa). "coluna" é a coluna que dá a ordem do tempo; vazia = a ordem do arquivo.
SORTEIO = "sorteio"
TEMPO = "tempo"
ORDEM_DO_ARQUIVO = ""
# Dois números e depois o ano, com o mesmo sinal entre eles: 31/01/2024, 31-01-24.
DATA_COM_ANO_NO_FIM = (
    r"^\s*\d{1,2}(?P<sinal>[/.\-])(?P<segundo>\d{1,2})(?P=sinal)\d{2,4}"
)
DIVISAO_PADRAO = {"modo": SORTEIO}


def divisao_no_tempo(divisao: dict | None) -> bool:
    """Diz se a separação de treino e teste segue o tempo (e não o sorteio)."""
    return bool(divisao) and divisao.get("modo") == TEMPO


def _conferir_que_nao_e_mes_dia(valores: pd.Series) -> None:
    """Gera erro se uma data só faz sentido como mês/dia/ano.

    O pandas trocaria dia e mês sem avisar, e a ordem do tempo sairia errada.
    """
    partes = valores.astype(str).str.extract(DATA_COM_ANO_NO_FIM)
    americanas = valores[pd.to_numeric(partes["segundo"]) > 12]
    if len(americanas):
        raise ErroLaboratorio(
            f'A coluna "{valores.name}" tem datas no jeito americano, mês/dia/ano (por '
            f'exemplo: "{americanas.iloc[0]}"). Escreva como 31/01/2024 ou 2024-01-31, '
            'ou use "A ordem das linhas do arquivo" para separar pelo tempo.'
        )


def ler_ordem_do_tempo(valores: pd.Series) -> pd.Series:
    """Transforma a coluna de tempo em algo que dá para ordenar (números ou datas).

    Números ficam como estão. Textos viram datas: lê AAAA-MM-DD e, se sobrar texto
    sem leitura, tenta o jeito brasileiro DD/MM/AAAA. Gera erro se algo não for lido
    ou se houver data no jeito americano (mês/dia/ano).
    """
    if eh_numerica(valores):
        lidos = valores.astype(float)
    elif is_datetime64_any_dtype(valores):
        lidos = valores
    else:
        # utc=True põe tudo no mesmo fuso: sem isso, fusos misturados dão erro.
        lidos = pd.to_datetime(valores, format="ISO8601", errors="coerce", utc=True)
        faltando = lidos.isna() & valores.notna()
        if faltando.any():
            _conferir_que_nao_e_mes_dia(valores[faltando])
            em_ordem_brasileira = pd.to_datetime(
                valores[faltando],
                dayfirst=True,
                format="mixed",
                errors="coerce",
                utc=True,
            )
            lidos = lidos.where(~faltando, em_ordem_brasileira).dt.tz_convert(None)
        else:
            lidos = lidos.dt.tz_convert(None)
    sem_leitura = lidos.isna()
    if sem_leitura.any():
        exemplo = valores[sem_leitura].iloc[0]
        exemplo = "vazio" if pd.isna(exemplo) else f'"{exemplo}"'
        raise ErroLaboratorio(
            f'A coluna "{valores.name}" tem {int(sem_leitura.sum())} valor(es) que não '
            f"são datas nem números (por exemplo: {exemplo}). Corrija o arquivo ou use "
            '"A ordem das linhas do arquivo" para separar pelo tempo.'
        )
    return lidos


def ordenar_pelo_tempo(tabela: pd.DataFrame, divisao: dict | None) -> pd.DataFrame:
    """Põe as linhas em ordem de tempo (empates ficam na ordem do arquivo).

    No sorteio, ou quando a ordem é a das linhas do arquivo, devolve a tabela igual.
    """
    if not divisao_no_tempo(divisao) or divisao.get("coluna", ORDEM_DO_ARQUIVO) == "":
        return tabela
    coluna = divisao["coluna"]
    if coluna not in tabela.columns:
        raise ErroLaboratorio(f'A coluna de tempo "{coluna}" não existe nestes dados.')
    ordem = ler_ordem_do_tempo(tabela[coluna])
    return tabela.iloc[np.argsort(ordem.to_numpy(), kind="stable")]


def tirar_coluna_do_tempo(colunas: list[str], divisao: dict | None) -> list[str]:
    """Tira das colunas do modelo a que só serve para ordenar o tempo."""
    if not divisao_no_tempo(divisao):
        return colunas
    return [coluna for coluna in colunas if coluna != divisao.get("coluna")]


def conferir_classes_no_passado(
    real_treino: np.ndarray,
    classes: list[str],
    janela: tuple[int, int] | None = None,
) -> None:
    """Gera erro se uma classe só aparece depois do treino (o passado não a conhece).

    Na validação em janelas, `janela` = (número da janela, total de janelas): cada
    janela treina só com o começo dos dados, então a frase fala da janela, e não do
    treino inteiro (que pode ter a classe).
    """
    ausentes = np.flatnonzero(np.bincount(real_treino, minlength=len(classes)) == 0)
    if not len(ausentes):
        return
    classe = classes[int(ausentes[0])]
    if janela is not None:
        numero, total = janela
        raise ErroLaboratorio(
            f'A classe "{classe}" ainda não aparece na janela {numero} de {total} da '
            "validação: cada janela treina só com o começo dos dados (esta tem "
            f"{len(real_treino)} linhas), e o modelo não consegue aprender uma classe "
            "que ele não viu. Comece os dados perto de quando essa classe passou a "
            "existir. Fora da busca de parâmetros, você também pode desmarcar a "
            "validação cruzada. Veja as saídas em Documentação, na aba Limitações."
        )
    raise ErroLaboratorio(
        f'A classe "{classe}" só aparece nas linhas mais recentes, e no passado '
        "(o treino) ela não existe: o modelo não consegue aprendê-la. Diminua a "
        "parte usada no teste, ou comece os dados perto de quando essa classe passou "
        "a existir."
    )


def preparar_colunas(tabela: pd.DataFrame) -> pd.DataFrame:
    """Deixa números como estão e transforma o resto em texto, sem vazios."""
    preparada = tabela.copy()
    for coluna in preparada.columns:
        if not eh_numerica(preparada[coluna]):
            textos = preparada[coluna].astype(object)
            preparada[coluna] = textos.astype(str).where(textos.notna(), TEXTO_VAZIO)
    return preparada


def validar_classes(
    codigos: np.ndarray, classes: list[str], tamanho_teste: float | None = None
):
    """Gera ErroLaboratorio se não der para dividir as classes.

    Com tamanho_teste, confere também se o teste terá espaço para todas as classes.
    """
    if len(classes) < 2:
        raise ErroLaboratorio("O alvo só tem uma classe. São necessárias pelo menos 2.")
    contagem = np.bincount(codigos)
    if contagem.min() < 2:
        rara = classes[int(contagem.argmin())]
        raise ErroLaboratorio(
            f'A classe "{rara}" só aparece 1 vez. Cada classe precisa de pelo menos 2 '
            "exemplos para ser dividida entre treino e teste (e com tão poucos, as "
            "notas dela valem pouco). Se o alvo é um número, talvez o problema seja "
            "de regressão."
        )
    if tamanho_teste and math.ceil(len(codigos) * tamanho_teste) < len(classes):
        raise ErroLaboratorio(
            "O teste ficou pequeno demais para ter todas as classes. Aumente o "
            "tamanho do teste ou use mais dados."
        )


def _preparar_alvo(valores: pd.Series, tipo_problema: str):
    """Devolve o alvo em números e a lista de classes (vazia na regressão)."""
    if tipo_problema == CLASSIFICACAO:
        # O XGBoost só aceita classes numeradas a partir do zero.
        if not eh_numerica(valores):
            valores = valores.astype(str)
        valores = tirar_casas_de_inteiros(valores)
        codigos, classes = pd.factorize(valores, sort=True)
        return codigos, [str(classe) for classe in classes]
    if not eh_numerica(valores):
        raise ErroLaboratorio("Na regressão, o alvo precisa ser uma coluna de números.")
    return valores.to_numpy(dtype=float), []


def calcular_notas(tipo_problema: str, real, previsto) -> dict[str, float]:
    """Devolve as notas do modelo, com nomes prontos para mostrar."""
    return {
        nome: float(funcao(real, previsto, **opcoes))
        for nome, (funcao, opcoes, _) in METRICAS[tipo_problema].items()
    }


def _calcular_importancia(
    fluxo: Pipeline, entradas: pd.DataFrame, real, tipo_problema: str, semente: int
) -> tuple[pd.Series, pd.Series]:
    """Mede quanto a nota cai ao embaralhar cada coluna dos dados de teste.

    Funciona igual para qualquer modelo. Devolve a queda média e o desvio (o quanto ela
    varia entre os embaralhamentos), por coluna original, da maior para a menor queda.
    """
    if len(entradas) > MAXIMO_LINHAS_IMPORTANCIA:
        sorteadas = np.random.default_rng(semente).choice(
            len(entradas), MAXIMO_LINHAS_IMPORTANCIA, replace=False
        )
        entradas, real = entradas.iloc[sorteadas], real[sorteadas]
    medida, _ = MEDIDA_DA_IMPORTANCIA[tipo_problema]
    # Com poucos dados, criar threads a cada previsão custa mais do que ajuda: o modelo
    # usa 1 núcleo só durante este cálculo e volta ao que era depois (ele é salvo).
    nucleos_originais = fluxo.get_params().get("modelo__n_jobs")
    usar_um_nucleo = nucleos_originais is not None and (
        entradas.size < CELULAS_PARA_USAR_VARIOS_NUCLEOS
    )
    if usar_um_nucleo:
        fluxo.set_params(modelo__n_jobs=1)
    try:
        resultado = permutation_importance(
            fluxo,
            entradas,
            real,
            scoring=medida,
            n_repeats=REPETICOES_IMPORTANCIA,
            random_state=semente,
        )
    finally:
        if usar_um_nucleo:
            fluxo.set_params(modelo__n_jobs=nucleos_originais)
    importancia = pd.Series(resultado.importances_mean, index=entradas.columns)
    desvio = pd.Series(resultado.importances_std, index=entradas.columns)
    importancia = importancia.sort_values(ascending=False)
    return importancia, desvio[importancia.index]


def _calcular_curva_roc(
    fluxo: Pipeline, entradas, real, classes: list[str]
) -> pd.DataFrame:
    """Curva ROC: uma curva (classe 2 do alvo) se são 2 classes, senão uma por classe."""
    probabilidades = fluxo.predict_proba(entradas)
    # Com 2 classes as duas curvas seriam espelhadas, então basta a da segunda classe.
    indices = [1] if len(classes) == 2 else range(len(classes))
    partes = []
    for indice in indices:
        e_a_classe = real == indice
        falsos, verdadeiros, _ = roc_curve(e_a_classe, probabilidades[:, indice])
        partes.append(
            pd.DataFrame(
                {
                    "Classe": classes[indice],
                    "AUC": roc_auc_score(e_a_classe, probabilidades[:, indice]),
                    "Falsos positivos": falsos,
                    "Verdadeiros positivos": verdadeiros,
                }
            )
        )
    return pd.concat(partes, ignore_index=True)


def _achar_numeros_gigantes(tabela: pd.DataFrame) -> list[str]:
    """As colunas com números que não cabem nas árvores (o infinito vira vazio antes)."""
    achadas = []
    for coluna in tabela.columns:
        if eh_numerica(tabela[coluna]):
            tamanhos = tabela[coluna].abs()
            gigantes = (tamanhos > MAIOR_NUMERO_DAS_ARVORES) & (tamanhos != np.inf)
            if gigantes.any():
                achadas.append(str(coluna))
    return achadas


def explicar_numeros_gigantes(funcao: Callable) -> Callable:
    """Faz a função dizer qual coluna tem um número gigante, se ele impedir o treino.

    Só depois da falha, porque alguns modelos (como o Linear) aceitam esses números.
    """

    @wraps(funcao)
    def com_explicacao(*args, **opcoes):
        try:
            return funcao(*args, **opcoes)
        except ValueError as erro:
            recebidos = inspect.signature(funcao).bind(*args, **opcoes).arguments
            escolhas = recebidos.get("escolhas", recebidos)
            usadas = [*escolhas["colunas"], escolhas["alvo"]]
            gigantes = _achar_numeros_gigantes(recebidos["tabela"][usadas])
            if not gigantes:
                raise
            raise ErroLaboratorio(
                "Este modelo não aceita números tão grandes (acima de 3,4 × 10^38) "
                f"como os de: {', '.join(gigantes)}. Confira se não é um erro no "
                "arquivo. Se não for, tire a coluna ou use outro modelo."
            ) from erro

    return com_explicacao


def preparar_dados(
    tabela: pd.DataFrame,
    alvo: str,
    colunas: list[str],
    tipo_problema: str,
    divisao: dict | None = None,
) -> tuple[pd.DataFrame, np.ndarray, list[str], int]:
    """Limpa a tabela e devolve as entradas, o alvo, as classes e as linhas removidas.

    Se a separação segue o tempo, as linhas saem em ordem de tempo (mais antiga primeiro).
    """
    if not colunas:
        raise ErroLaboratorio("Escolha pelo menos uma coluna para o modelo usar.")
    if alvo in colunas:
        raise ErroLaboratorio("O alvo não pode estar entre as colunas usadas.")

    tabela = tabela.replace([np.inf, -np.inf], np.nan)
    com_alvo = tabela.dropna(subset=[alvo])
    if len(com_alvo) < MINIMO_LINHAS:
        raise ErroLaboratorio(
            f"São necessárias pelo menos {MINIMO_LINHAS} linhas com o alvo preenchido."
        )
    com_alvo = ordenar_pelo_tempo(com_alvo, divisao)
    entradas = preparar_colunas(com_alvo[colunas])
    saidas, classes = _preparar_alvo(com_alvo[alvo], tipo_problema)
    if tipo_problema == REGRESSAO and np.ptp(saidas) == 0:
        raise ErroLaboratorio(
            "O alvo tem um valor só (todas as linhas são iguais): não há o que prever."
        )
    return entradas, saidas, classes, len(tabela) - len(com_alvo)


def dividir_treino_teste(
    entradas: pd.DataFrame,
    saidas: np.ndarray,
    tipo_problema: str,
    tamanho_teste: float,
    semente: int,
    divisao: dict | None = None,
) -> tuple:
    """Separa treino e teste.

    Sorteio: na classificação, mantém a proporção das classes. No tempo: o teste são as
    últimas linhas (as mais recentes), sem sorteio.
    """
    if divisao_no_tempo(divisao):
        return train_test_split(
            entradas, saidas, test_size=tamanho_teste, shuffle=False
        )
    return train_test_split(
        entradas,
        saidas,
        test_size=tamanho_teste,
        random_state=semente,
        stratify=saidas if tipo_problema == CLASSIFICACAO else None,
    )


def conferir_teste(
    real_teste: np.ndarray,
    saidas: np.ndarray,
    tipo_problema: str,
    classes: list[str],
    no_tempo: bool = False,
) -> None:
    """Gera ErroLaboratorio se o teste não deixa medir o modelo.

    Acontece quando uma classe rara não caiu no teste (as notas ignorariam a classe
    em silêncio) ou quando sobraram linhas de menos (o R² nem existe).
    """
    if tipo_problema == CLASSIFICACAO:
        no_teste = np.bincount(real_teste, minlength=len(classes))
        ausentes = np.flatnonzero(no_teste == 0)
        if len(ausentes):
            posicao = int(ausentes[0])
            if no_tempo:  # não é rara: só parou de aparecer
                raise ErroLaboratorio(
                    f'A classe "{classes[posicao]}" não aparece nas linhas mais '
                    "recentes (o teste), então não dá para medir o modelo nela. "
                    "Aumente a parte usada no teste. Se essa classe deixou de existir, "
                    "tire as linhas dela dos dados."
                )
            no_total = int(np.bincount(saidas, minlength=len(classes))[posicao])
            raise ErroLaboratorio(
                f'A classe "{classes[posicao]}" tem só {no_total} exemplos e nenhum '
                "caiu no teste, então não dá para medir o modelo nela. Junte as "
                "classes raras, use mais dados ou aumente a parte usada no teste."
            )
    elif len(real_teste) < MINIMO_LINHAS_NO_TESTE:
        raise ErroLaboratorio(
            f"O teste ficou com {len(real_teste)} linha, pouco para calcular as notas. "
            "Aumente a parte usada no teste ou use mais dados."
        )


def preparar_e_dividir(
    tabela: pd.DataFrame, escolhas: dict
) -> tuple[tuple, list[str], dict[str, int]]:
    """O começo igual do treino e da busca: limpa a tabela, separa o teste e confere.

    "escolhas" traz alvo, colunas, tipo_problema, tamanho_teste, semente e (se houver)
    divisao. Devolve as partes (entradas de treino e de teste, alvo de treino e de
    teste), as classes e a contagem das linhas usadas e removidas.
    """
    tipo, divisao = escolhas["tipo_problema"], escolhas.get("divisao")
    no_tempo = divisao_no_tempo(divisao)
    entradas, saidas, classes, removidas = preparar_dados(
        tabela, escolhas["alvo"], escolhas["colunas"], tipo, divisao
    )
    if tipo == CLASSIFICACAO:
        validar_classes(saidas, classes, escolhas["tamanho_teste"])
    partes = dividir_treino_teste(
        entradas, saidas, tipo, escolhas["tamanho_teste"], escolhas["semente"], divisao
    )
    _, _, real_treino, real_teste = partes
    if tipo == CLASSIFICACAO and no_tempo:
        conferir_classes_no_passado(real_treino, classes)
    conferir_teste(real_teste, saidas, tipo, classes, no_tempo)
    linhas = {"linhas_usadas": len(entradas), "linhas_removidas": removidas}
    return partes, classes, linhas


def avisos_do_teste(
    real_teste: np.ndarray, tipo_problema: str, classes: list[str]
) -> list[str]:
    """Avisa quando o teste tem poucas linhas (no total, ou de alguma classe)."""
    if tipo_problema == REGRESSAO:
        if len(real_teste) >= LINHAS_NO_TESTE_PARA_AVISAR:
            return []
        aviso = (
            f"O teste tem só {len(real_teste)} linhas: as notas oscilam muito. "
            "Use mais dados para confiar nelas."
        )
        return [aviso]
    contagem = np.bincount(real_teste, minlength=len(classes))
    poucas = [
        f'"{classes[posicao]}" ({int(quantas)})'
        for posicao, quantas in enumerate(contagem)
        if quantas < LINHAS_NO_TESTE_PARA_AVISAR
    ]
    if not poucas:
        return []
    resto = " e outras" if len(poucas) > 3 else ""
    aviso = (
        f"No teste há poucas linhas de {', '.join(poucas[:3])}{resto}. A Precisão e "
        "o Recall dessas classes oscilam muito: não confie neles."
    )
    return [aviso]


def criar_fluxo(
    entradas: pd.DataFrame,
    modelo: str,
    tipo_problema: str,
    parametros: dict,
    semente: int,
    preparacao: dict | None = None,
) -> Pipeline:
    """Cria o fluxo (preparação + modelo) ainda sem treino."""
    # A preparação fica dentro do fluxo para aprender só com os dados de treino.
    return Pipeline(
        [
            ("preparacao", criar_preparacao(entradas, preparacao or PADRAO_NOVO)),
            ("modelo", criar_modelo(modelo, tipo_problema, parametros, semente)),
        ]
    )


def criar_perfil_das_colunas(entradas_treino: pd.DataFrame) -> dict:
    """Guarda o que o modelo viu no treino: as categorias e a faixa de cada coluna.

    Depois, a página Prever usa isto para avisar de categoria nova e de número fora
    da faixa (nesses casos o modelo "chuta" sem dizer).
    """
    perfil = {}
    for coluna in entradas_treino.columns:
        valores = entradas_treino[coluna]
        if eh_numerica(valores):
            validos = valores.dropna()
            perfil[coluna] = (
                {"minimo": float(validos.min()), "maximo": float(validos.max())}
                if len(validos)
                else {}
            )
        else:
            perfil[coluna] = {"categorias": sorted(valores.unique())}
    return perfil


def calcular_notas_referencia(
    divisao: tuple, tipo_problema: str, preparacao: dict | None
) -> dict[str, float]:
    """Treina o modelo de chute na mesma divisão e devolve as notas dele no teste."""
    entradas_treino, entradas_teste, real_treino, real_teste = divisao
    chute = criar_fluxo(entradas_treino, REFERENCIA, tipo_problema, {}, 0, preparacao)
    chute.fit(entradas_treino, real_treino)
    return calcular_notas(tipo_problema, real_teste, chute.predict(entradas_teste))


def _calcular_chute_recente(real_treino, real_teste) -> dict:
    """Nota no teste de quem responde a média das linhas de treino mais recentes."""
    resposta, linhas = resposta_recente(real_treino)
    previsto = np.full(len(real_teste), resposta)
    return {
        "resposta": resposta,
        "linhas": linhas,
        "notas": calcular_notas(REGRESSAO, real_teste, previsto),
    }


def _calcular_arvore_pequena(
    divisao: tuple, classes: list[str], tipo_problema: str
) -> dict:
    """Treina a árvore de até 3 perguntas e devolve a regra e as notas no teste.

    A preparação é sempre a mesma, sem mudar a escala: assim a régua não depende das
    suas escolhas e as perguntas saem nas unidades do arquivo.
    """
    entradas_treino, entradas_teste, real_treino, real_teste = divisao
    fluxo = criar_fluxo(
        entradas_treino,
        ARVORE_DECISAO,
        tipo_problema,
        PARAMETROS_DA_ARVORE_PEQUENA,
        0,
        PADRAO_SEM_ESCALA,
    )
    fluxo.fit(entradas_treino, real_treino)
    return {
        "notas": calcular_notas(
            tipo_problema, real_teste, fluxo.predict(entradas_teste)
        ),
        "regra": escrever_regra(extrair_regra(fluxo, classes, entradas_treino)),
    }


def calcular_reguas(
    divisao: tuple, classes: list[str], tipo_problema: str, no_tempo: bool
) -> dict:
    """O que as réguas responderam e as notas delas no teste (ver motor/reguas.py).

    O chute recente só existe na regressão separada pelo tempo. A árvore pequena fica de
    fora se não aceitar os dados: uma régua a menos não pode impedir o treino.
    """
    _, _, real_treino, real_teste = divisao
    reguas = {"chute": {"resposta": resposta_do_chute(real_treino, classes)}}
    if no_tempo and tipo_problema == REGRESSAO:
        reguas["chute_recente"] = _calcular_chute_recente(real_treino, real_teste)
    try:
        reguas["arvore"] = _calcular_arvore_pequena(divisao, classes, tipo_problema)
    except ValueError:  # números acima de 3,4 × 10^38 não cabem na árvore
        pass
    return reguas


def traduzir_avisos(avisos: list) -> list[str]:
    """Transforma os avisos de "não convergiu" do scikit-learn em uma frase clara."""
    if any(issubclass(aviso.category, ConvergenceWarning) for aviso in avisos):
        mensagem = (
            "O modelo não terminou de se ajustar (não convergiu), então as notas podem "
            "não ser confiáveis. Tente padronizar os números em Preparação dos dados "
            "ou aumentar a força da regularização."
        )
        return [mensagem]
    return []


def _numero_em_texto(valor: float) -> str:
    # O "z" faz -0,001 aparecer como 0,00, e não -0,00.
    return f"{valor:z.2f}".replace(".", ",")


def avisos_do_resultado(
    modelo: str,
    tipo_problema: str,
    notas_treino: dict[str, float],
    notas_teste: dict[str, float],
    notas_referencia: dict[str, float],
) -> list[str]:
    """Avisos sobre o resultado: não ganhou do chute, ou treino muito acima do teste."""
    if modelo == REFERENCIA:
        return []
    nome = NOTA_PRINCIPAL[tipo_problema]
    teste, chute, treino = notas_teste[nome], notas_referencia[nome], notas_treino[nome]
    avisos = []
    if teste <= chute + MARGEM_DE_EMPATE_COM_O_CHUTE:
        comparacao = "é igual ou quase igual à do chute"
        if teste < chute - MARGEM_DE_EMPATE_COM_O_CHUTE:
            comparacao = "é pior que a do chute"
        avisos.append(
            f"O modelo não passou do chute: a nota {nome} dele no teste "
            f"({_numero_em_texto(teste)}) {comparacao} "
            f"({_numero_em_texto(chute)}). Ele ainda não aprendeu nada útil. Revise as "
            "colunas, ou tente outro modelo."
        )
    if treino - teste > DISTANCIA_TREINO_TESTE:
        explicacao = (
            "Na Random Forest isso é comum (cada árvore quase decora o treino): "
            "o que vale é a nota do teste."
            if modelo == RANDOM_FOREST
            else "Confie só na nota do teste. Um modelo mais simples, ou mais "
            "dados, costumam ajudar."
        )
        avisos.append(
            f"A nota {nome} no treino ({_numero_em_texto(treino)}) está bem acima da "
            f"do teste ({_numero_em_texto(teste)}): o modelo pode ter decorado os "
            f"exemplos (sobreajuste). {explicacao}"
        )
    return avisos


def montar_matriz_confusao(real, previsto, classes: list[str]) -> pd.DataFrame:
    """Quantos exemplos de cada classe real foram previstos como cada classe."""
    return pd.DataFrame(
        confusion_matrix(real, previsto, labels=range(len(classes))),
        index=pd.Index(classes, name="Real"),
        columns=pd.Index(classes, name="Previsto"),
    )


def medir_o_treino(fluxo, entradas_treino: pd.DataFrame, real_treino) -> float:
    """Treina o fluxo e devolve quantos segundos o ajuste levou (só o ajuste)."""
    inicio = time.perf_counter()
    fluxo.fit(entradas_treino, real_treino)
    return time.perf_counter() - inicio


def _eh_arvore_tao_pequena(modelo: str, parametros: dict) -> bool:
    """Diz se o modelo treinado é, ele mesmo, uma árvore do tamanho da régua."""
    maxima = PARAMETROS_DA_ARVORE_PEQUENA["profundidade_maxima"]
    profundidade = parametros.get("profundidade_maxima", 0)
    return modelo == ARVORE_DECISAO and 0 < profundidade <= maxima


def avisos_das_reguas(
    modelo: str,
    parametros: dict,
    tipo_problema: str,
    notas_teste: dict[str, float],
    notas_referencia: dict[str, float],
    reguas: dict,
) -> list[str]:
    """Avisa quando o modelo passa do chute, mas não de uma régua mais exigente."""
    nome = NOTA_PRINCIPAL[tipo_problema]
    teste = notas_teste[nome]
    # Quem não passa nem do chute já recebeu o aviso mais forte (avisos_do_resultado).
    if modelo == REFERENCIA or teste <= (
        notas_referencia[nome] + MARGEM_DE_EMPATE_COM_O_CHUTE
    ):
        return []
    avisos = []
    recente = reguas.get("chute_recente")
    if recente and teste <= recente["notas"][nome] + MARGEM_DE_EMPATE_COM_O_CHUTE:
        avisos.append(
            f"O modelo passa do chute, mas não do chute recente: a nota {nome} dele no "
            f"teste ({_numero_em_texto(teste)}) é igual ou pior que a de repetir a "
            f"média das {recente['linhas']} linhas de treino mais recentes "
            f"({_numero_em_texto(recente['notas'][nome])}). Os valores podem estar "
            "mudando com o tempo, e o modelo não está acompanhando."
        )
    arvore = reguas.get("arvore")
    if arvore and not _eh_arvore_tao_pequena(modelo, parametros):
        dela = arvore["notas"][nome]
        if teste <= dela + MARGEM_DE_EMPATE_COM_O_CHUTE:
            comparacao = "é igual ou quase igual à"
            if teste < dela - MARGEM_DE_EMPATE_COM_O_CHUTE:
                comparacao = "é pior que a"
            avisos.append(
                f"Talvez o modelo não valha a complicação: a nota {nome} dele no "
                f"teste ({_numero_em_texto(teste)}) {comparacao} de uma árvore de "
                f"no máximo 3 perguntas ({_numero_em_texto(dela)})."
            )
    return avisos


def _medir_modelo_e_reguas(
    fluxo: Pipeline, partes: tuple, previsto_teste, classes: list[str], escolhas: dict
) -> dict:
    """Notas do modelo no treino e no teste, e as do chute e das réguas no teste."""
    entradas_treino, _, real_treino, real_teste = partes
    tipo = escolhas["tipo_problema"]
    notas_teste = calcular_notas(tipo, real_teste, previsto_teste)
    if escolhas["modelo"] == REFERENCIA:
        notas_referencia = notas_teste
    else:
        notas_referencia = calcular_notas_referencia(
            partes, tipo, escolhas["preparacao"]
        )
    return {
        "notas_treino": calcular_notas(
            tipo, real_treino, fluxo.predict(entradas_treino)
        ),
        "notas_teste": notas_teste,
        "notas_referencia": notas_referencia,
        "reguas": calcular_reguas(
            partes, classes, tipo, divisao_no_tempo(escolhas["divisao"])
        ),
    }


def _juntar_avisos(
    escolhas: dict, medidas: dict, avisos_do_ajuste: list, avisos_das_linhas: list[str]
) -> list[str]:
    """Todos os avisos do treino, na ordem em que aparecem na tela."""
    modelo, tipo = escolhas["modelo"], escolhas["tipo_problema"]
    notas_teste, notas_chute = medidas["notas_teste"], medidas["notas_referencia"]
    return [
        *traduzir_avisos(avisos_do_ajuste),
        *avisos_das_linhas,
        *avisos_do_resultado(
            modelo, tipo, medidas["notas_treino"], notas_teste, notas_chute
        ),
        *avisos_das_reguas(
            modelo,
            escolhas["parametros"],
            tipo,
            notas_teste,
            notas_chute,
            medidas["reguas"],
        ),
    ]


def _detalhar_previsoes(
    fluxo: Pipeline, entradas_teste: pd.DataFrame, real, previsto, classes: list[str]
) -> dict:
    """Os dados dos gráficos do resultado (na regressão, a lista de classes é vazia)."""
    if not classes:
        return {"previsoes": pd.DataFrame({"Real": real, "Previsto": previsto})}
    return {
        "matriz_confusao": montar_matriz_confusao(real, previsto, classes),
        "curva_roc": _calcular_curva_roc(fluxo, entradas_teste, real, classes),
    }


@explicar_numeros_gigantes
def treinar_modelo(
    tabela: pd.DataFrame,
    alvo: str,
    colunas: list[str],
    tipo_problema: str,
    modelo: str,
    parametros: dict,
    tamanho_teste: float,
    semente: int,
    preparacao: dict | None = None,
    divisao: dict | None = None,
) -> dict:
    """Treina o modelo e devolve as notas, a importância das colunas e as previsões."""
    escolhas = {
        "alvo": alvo,
        "colunas": colunas,
        "tipo_problema": tipo_problema,
        "modelo": modelo,
        "parametros": parametros,
        "tamanho_teste": tamanho_teste,
        "semente": semente,
        "preparacao": preparacao,
        "divisao": divisao,
    }
    partes, classes, linhas = preparar_e_dividir(tabela, escolhas)
    entradas_treino, entradas_teste, real_treino, real_teste = partes
    validar_parametros(modelo, parametros, len(entradas_treino))
    fluxo = criar_fluxo(
        entradas_treino, modelo, tipo_problema, parametros, semente, preparacao
    )
    with warnings.catch_warnings(record=True) as avisos_do_ajuste:
        warnings.simplefilter("always", ConvergenceWarning)
        segundos = medir_o_treino(fluxo, entradas_treino, real_treino)
    previsto_teste = fluxo.predict(entradas_teste)
    medidas = _medir_modelo_e_reguas(fluxo, partes, previsto_teste, classes, escolhas)
    if modelo == REFERENCIA:
        importancia, desvio = pd.Series(dtype=float), pd.Series(dtype=float)
    else:
        importancia, desvio = _calcular_importancia(
            fluxo, entradas_teste, real_teste, tipo_problema, semente
        )
    avisos_das_linhas = avisos_do_teste(real_teste, tipo_problema, classes)
    return {
        "modelo": modelo,
        "tipo_problema": tipo_problema,
        **medidas,
        "segundos_treino": segundos,
        "importancia": importancia,
        "importancia_desvio": desvio,
        "medida_importancia": MEDIDA_DA_IMPORTANCIA[tipo_problema][1],
        "fluxo": fluxo,
        "perfil": criar_perfil_das_colunas(entradas_treino),
        "classes": classes,
        **linhas,
        "divisao": divisao or DIVISAO_PADRAO,
        "avisos": _juntar_avisos(
            escolhas, medidas, avisos_do_ajuste, avisos_das_linhas
        ),
        **_detalhar_previsoes(
            fluxo, entradas_teste, real_teste, previsto_teste, classes
        ),
    }
