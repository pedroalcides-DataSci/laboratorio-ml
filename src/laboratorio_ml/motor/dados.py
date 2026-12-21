"""Lê os CSVs, descobre o formato deles e sugere como usar as colunas."""

import csv
import hashlib
import re
from collections import Counter
from io import StringIO

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

CLASSIFICACAO = "Classificação"
REGRESSAO = "Regressão"
TIPOS_PROBLEMA = [CLASSIFICACAO, REGRESSAO]

MAXIMO_VALORES_CLASSIFICACAO = 10
MAXIMO_VALORES_COLUNA_TEXTO = 20
CORRELACAO_COPIA_DO_ALVO = 0.98
MINIMO_LINHAS_PARA_SUSPEITAR = 10
# Para descobrir o formato de um CSV, o app olha só o começo do arquivo.
AMOSTRA_CSV_BYTES = 64_000
LINHAS_PARA_DETECTAR = 30
SEPARADORES_POSSIVEIS = (";", ",", "\t")
SEPARADOR_PADRAO = ";"
DECIMAL_PADRAO = ","


class ErroLaboratorio(Exception):
    """Problema esperado, com uma mensagem que pode ser mostrada na tela."""


def _decodificar_texto(conteudo: bytes) -> str:
    """Tenta UTF-8 e depois o padrão do Excel no Windows em português."""
    try:
        return conteudo.decode("utf-8-sig")
    except UnicodeDecodeError:
        return conteudo.decode("cp1252", errors="replace")


def _linhas_da_amostra(conteudo: bytes) -> list[str]:
    """As primeiras linhas com texto do arquivo, para descobrir o formato dele."""
    texto = conteudo[:AMOSTRA_CSV_BYTES].decode("utf-8-sig", errors="ignore")
    linhas = [linha for linha in texto.splitlines() if linha.strip()]
    if len(conteudo) > AMOSTRA_CSV_BYTES:
        linhas = linhas[:-1]  # a última pode ter sido cortada no meio
    return linhas[:LINHAS_PARA_DETECTAR]


def _separar_campos(linha: str, separador: str) -> list[str]:
    """Divide a linha no separador, respeitando textos entre aspas."""
    try:
        return next(csv.reader([linha], delimiter=separador))
    except csv.Error:
        return linha.split(separador)


def detectar_separador_csv(conteudo: bytes) -> str:
    """Descobre se o CSV usa ";", "," ou tabulação.

    Vale o separador que divide mais linhas no mesmo número de colunas (pelo menos 2).
    Se nenhum serve, devolve ";".
    """
    linhas = _linhas_da_amostra(conteudo)
    melhor, melhor_nota = SEPARADOR_PADRAO, (0.0, 0)
    for separador in SEPARADORES_POSSIVEIS:
        contagem = Counter(len(_separar_campos(linha, separador)) for linha in linhas)
        if not contagem:
            break
        colunas, quantas = contagem.most_common(1)[0]
        nota = (quantas / len(linhas), colunas)
        if colunas >= 2 and nota > melhor_nota:  # no empate, fica o primeiro da lista
            melhor, melhor_nota = separador, nota
    return melhor


def detectar_decimal_csv(conteudo: bytes, separador: str) -> str:
    """Descobre se os números têm vírgula ("1,5") ou ponto ("1.5") como decimal.

    Com separador ",", o decimal só pode ser ponto. Sem pistas, devolve ",".
    """
    if separador == ",":
        return "."
    com_virgula = com_ponto = 0
    for linha in _linhas_da_amostra(conteudo):
        for campo in _separar_campos(linha, separador):
            campo = campo.strip()
            if re.fullmatch(r"[-+]?\d+,\d+", campo):
                com_virgula += 1
            elif re.fullmatch(r"[-+]?\d+\.\d+", campo):
                com_ponto += 1
    return "." if com_ponto > com_virgula else DECIMAL_PADRAO


def ler_csv(conteudo: bytes, separador: str, decimal: str) -> pd.DataFrame:
    """Transforma o conteúdo de um CSV em tabela. Gera ErroLaboratorio se não der."""
    if separador == decimal:
        raise ErroLaboratorio(
            "O separador e o símbolo decimal precisam ser diferentes."
        )
    try:
        tabela = pd.read_csv(
            StringIO(_decodificar_texto(conteudo)), sep=separador, decimal=decimal
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as erro:
        raise ErroLaboratorio(
            "Não consegui ler o CSV. Confira se o arquivo não está vazio e se o "
            "separador está certo."
        ) from erro
    if tabela.empty:
        raise ErroLaboratorio("O CSV não tem nenhuma linha de dados.")
    if tabela.shape[1] < 2:
        raise ErroLaboratorio(
            "Só encontrei uma coluna no CSV. O separador provavelmente é outro."
        )
    return tabela


def sugerir_tipo_problema(valores_alvo: pd.Series) -> str:
    """Sugere classificação para texto ou poucos números inteiros diferentes."""
    valores = valores_alvo.dropna()
    if is_bool_dtype(valores) or not is_numeric_dtype(valores):
        return CLASSIFICACAO
    sao_inteiros = (valores % 1 == 0).all()
    if sao_inteiros and valores.nunique() <= MAXIMO_VALORES_CLASSIFICACAO:
        return CLASSIFICACAO
    return REGRESSAO


def _parece_copia_do_alvo(coluna: pd.Series, alvo: pd.Series) -> bool:
    """Diz se a coluna entrega o alvo de bandeja (quase igual a ele, em outra forma)."""
    par = pd.concat([coluna, alvo], axis=1, keys=["coluna", "alvo"]).dropna()
    if len(par) < MINIMO_LINHAS_PARA_SUSPEITAR or par["alvo"].nunique() < 2:
        return False
    if is_numeric_dtype(par["coluna"]) and is_numeric_dtype(par["alvo"]):
        correlacao = par["coluna"].corr(par["alvo"])
        if abs(correlacao) >= CORRELACAO_COPIA_DO_ALVO:
            return True
    # Cada valor da coluna aponta para um único valor do alvo (ex.: "classe" e
    # "classe_codigo"). Só vale para colunas de poucos valores: uma coluna com um valor
    # diferente por linha (como um número de linha) sempre passaria neste teste.
    if par["coluna"].nunique() > min(
        par["alvo"].nunique(), MAXIMO_VALORES_COLUNA_TEXTO
    ):
        return False
    return bool((par.groupby("coluna")["alvo"].nunique() == 1).all())


def achar_colunas_copia_do_alvo(
    tabela: pd.DataFrame, alvo: str, colunas: list[str]
) -> list[str]:
    """Devolve as colunas que parecem uma cópia do alvo (vazamento de informação)."""
    return [
        coluna
        for coluna in colunas
        if coluna != alvo and _parece_copia_do_alvo(tabela[coluna], tabela[alvo])
    ]


def sugerir_colunas(tabela: pd.DataFrame, alvo: str) -> list[str]:
    """Devolve as colunas úteis, sem o alvo, sem cópias dele e sem textos quase únicos."""
    candidatas = [
        coluna
        for coluna in tabela.columns
        if coluna != alvo
        and (
            is_numeric_dtype(tabela[coluna])
            or tabela[coluna].nunique() <= MAXIMO_VALORES_COLUNA_TEXTO
        )
    ]
    copias = achar_colunas_copia_do_alvo(tabela, alvo, candidatas)
    return [coluna for coluna in candidatas if coluna not in copias]


def calcular_impressao_digital(tabela: pd.DataFrame) -> str:
    """Devolve um código curto que muda se os nomes das colunas ou os valores mudarem."""
    resumo = hashlib.sha256("|".join(map(str, tabela.columns)).encode())
    # Mesmos valores dão o mesmo código, venha o CSV com ";" ou ",".
    resumo.update(pd.util.hash_pandas_object(tabela, index=False).to_numpy().tobytes())
    return resumo.hexdigest()[:8]
